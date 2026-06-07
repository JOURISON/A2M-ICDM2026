"""
A2M Agent: Two-Phase Hierarchical Reinforcement Learning
- Phase 1: Pre-train Analyst Layer with Individual Contribution Reward
- Phase 2: Train Manager Layer with Incremental Synergy Reward (freeze Analyst)
"""

import numpy as np
import torch

from .utils.functions import calculate_metrics


EPS = 1e-8


class DSRTracker:
    """
    Differential Sharpe Ratio (DSR) Tracker.
    Maintains running statistics for computing DSR rewards.
    Vectorized per-batch: A and B match the shape of input returns.
    """
    def __init__(self, eta=0.01):
        self.eta = eta  # Learning rate for exponential moving average
        self.A = None   # First moment (mean return)
        self.B = None   # Second moment (mean squared return)
        self.reset()

    def reset(self):
        # Lazily initialized when first batch arrives
        self.A = None
        self.B = None

    def compute_reward(self, R):
        """
        Compute DSR reward for return R (scalar or np.ndarray).

        Args:
            R: float or np.array - Portfolio return(s)
        Returns:
            r_dsr: DSR reward(s)
        """
        R_np = np.asarray(R, dtype=np.float32)

        # Initialize moment states to match batch shape
        if self.A is None or self.B is None:
            self.A = np.zeros_like(R_np, dtype=np.float32)
            self.B = np.zeros_like(R_np, dtype=np.float32)

        # Use previous moments for reward, then update EMA (DSR definition)
        A_prev = self.A
        B_prev = self.B
        delta_A = R_np - A_prev
        delta_B = R_np ** 2 - B_prev

        # Compute DSR with previous stats (numerically stable)
        denominator = (B_prev - A_prev ** 2) ** 1.5 + EPS
        r_dsr = (B_prev * delta_A - 0.5 * A_prev * delta_B) / denominator

        # Update EMA moments
        self.A = A_prev + self.eta * delta_A
        self.B = B_prev + self.eta * delta_B

        return r_dsr


class A2MAgent:
    """
    A2M: Analyst-to-Manager Hierarchical RL Agent
    """
    def __init__(self, env, analyst, manager, args, logger=None):
        self.env = env
        self.analyst = analyst
        self.manager = manager
        self.args = args
        self.logger = logger

        # Phase flags
        self.phase = 1  # Start with Phase 1
        self.analyst_frozen = False

        # Reward type: 'dsr' or 'return'
        self.reward_type = getattr(args, 'reward_type', 'dsr').lower()
        if self.reward_type not in {'dsr', 'return'}:
            raise ValueError(f"Unsupported reward_type: {self.reward_type}. Use 'dsr' or 'return'.")
        # Reward scaling:
        # - reward_scale_base: applied to both Analyst and Manager raw rewards
        # - reward_scale_diff: applied to the difference r_syn = (r_final - r_ind)
        base_scale = float(getattr(args, 'reward_scale_base', getattr(args, 'reward_scale', 1.0)))
        diff_scale = float(getattr(args, 'reward_scale_diff', 1.0))
        if base_scale <= 0 or diff_scale <= 0:
            raise ValueError("reward_scale_base and reward_scale_diff must be positive.")
        self.reward_scale_base = base_scale
        self.reward_scale_diff = diff_scale

        # Optimizers
        self.optimizer_analyst = torch.optim.Adam(
            self.analyst.parameters(),
            lr=args.lr_analyst,
            weight_decay=getattr(args, 'weight_decay', 0.0)
        )

        self.optimizer_manager = torch.optim.Adam(
            self.manager.parameters(),
            lr=args.lr_manager,
            weight_decay=getattr(args, 'weight_decay', 0.0)
        )

        # DSR trackers
        self.dsr_analyst = DSRTracker(eta=getattr(args, 'dsr_eta', 0.01))
        self.dsr_manager = DSRTracker(eta=getattr(args, 'dsr_eta', 0.01))
        self.dsr_diff = DSRTracker(eta=getattr(args, 'dsr_eta', 0.01))

        self.total_steps = 0

        # EMA baselines for variance reduction
        self.baselines = {
            'analyst': 0.0,
            'manager': 0.0,
        }
        self.baseline_decay = float(getattr(args, 'baseline_decay', 0.9))
    def freeze_analyst(self):
        """Freeze Analyst parameters for Phase 2."""
        self.analyst_frozen = True
        for param in self.analyst.parameters():
            param.requires_grad = False
        self.analyst.eval()
        print("Analyst Layer frozen for Phase 2")

    def unfreeze_analyst(self):
        """Unfreeze Analyst (for debugging)."""
        self.analyst_frozen = False
        for param in self.analyst.parameters():
            param.requires_grad = True
        self.analyst.train()

    def train_analyst_episode(self):
        """
        Phase 1: Train Analyst Layer
        - Generate intent portfolio w_intent
        - Execute w_intent in environment
        - Optimize using Individual Contribution Reward (DSR)
        """
        assert not self.analyst_frozen, "Analyst is frozen, cannot train in Phase 1"

        self.analyst.train()
        self.env.set_train()

        states, masks = self.env.reset()
        X_a = states  # [batch, num_assets, window_len, in_features]

        batch_size = X_a.shape[0]
        steps = 0

        # Trajectory storage
        log_probs = []
        rewards_list = []

        # Reset DSR tracker
        self.dsr_analyst.reset()

        while True:
            steps += 1

            # Convert to tensor
            X_a_tensor = torch.from_numpy(X_a).to(self.args.device)
            masks_tensor = torch.from_numpy(masks).to(self.args.device).bool() if masks is not None else None

            # Analyst forward: stochastic intent portfolio
            H_T, w_intent, log_prob, _ = self.analyst(X_a_tensor, deterministic=False, mask=masks_tensor)

            # Execute w_intent in environment (pass full (N+1) dimensional weights)
            # Environment now supports explicit cash dimension
            w_intent_np = w_intent.detach().cpu().numpy()  # [batch, N+1]
            next_states, env_rewards, future_p, trade_masks, done, info = \
                self.env.step(w_intent_np, p=None)

            # Compute portfolio returns
            returns = env_rewards.total  # [batch]

            # Compute reward signal (DSR or raw return) with base scale
            r_ind = self._compute_reward_signal(returns, self.dsr_analyst, scale=self.reward_scale_base)

            # Store trajectory
            log_probs.append(log_prob)
            rewards_list.append(torch.from_numpy(r_ind.astype(np.float32)).to(self.args.device))

            # Update state
            X_a = next_states
            masks = trade_masks
            if done:
                break

        # Policy gradient update
        loss = self._compute_policy_loss(log_probs, rewards_list, baseline_key='analyst')

        self.optimizer_analyst.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.analyst.parameters(), getattr(self.args, 'grad_clip', 1.0))
        self.optimizer_analyst.step()

        self.total_steps += steps

        return {
            'loss': loss.item(),
            'steps': steps,
            'avg_reward': np.mean([r.mean().item() for r in rewards_list])
        }

    def train_manager_episode(self):
        """
        Phase 2: Train Manager Layer (Analyst frozen)
        - Analyst generates (H_T, w_intent) without gradient
        - Manager generates w_final
        - Maintain dual trajectories:
          1. Analyst trajectory: execute w_intent -> r_ind
          2. Manager trajectory: execute w_final -> r_final
        - Optimize Manager using Incremental Synergy Reward: r_syn = r_final - r_ind
        """
        assert self.analyst_frozen, "Phase 2 requires frozen Analyst"

        self.manager.train()
        self.env.set_train()

        states, masks = self.env.reset()
        X_a = states

        batch_size = X_a.shape[0]
        steps = 0

        # Trajectory storage
        log_probs_manager = []
        rewards_syn_list = []
        analyst_reward_history = []
        manager_reward_history = []
        align_losses = []
        syn_rewards_raw = []
        abs_rewards_raw = []

        critic_values_mgr = []
        critic_values_anl = []
        critic_targets_mgr = []
        critic_targets_anl = []
        delta_list = []

        # Reset DSR trackers
        self.dsr_analyst.reset()
        self.dsr_manager.reset()
        self.dsr_diff.reset()

        # Portfolio value trackers for dual trajectories
        wealth_analyst = np.ones(batch_size)
        wealth_manager = np.ones(batch_size)

        while True:
            steps += 1

            # Convert to tensor
            X_a_tensor = torch.from_numpy(X_a).to(self.args.device)
            masks_tensor = torch.from_numpy(masks).to(self.args.device).bool() if masks is not None else None

            # Analyst forward (no gradient)
            with torch.no_grad():
                H_T, w_intent, _, logits_intent = self.analyst(X_a_tensor, deterministic=True, mask=masks_tensor)

            # Manager forward: generate final portfolio stochastically
            w_final, log_prob_manager = self.manager(
                X_a_tensor, H_T, w_intent, logits_intent, deterministic=False, mask=masks_tensor
            )

            # === Execute Manager & Analyst trajectories synchronously ===
            w_final_np = w_final.detach().cpu().numpy()  # [batch, N+1]
            w_intent_np = w_intent.detach().cpu().numpy()
            next_states, rewards_manager, future_p, trade_masks, done, info_manager = \
                self.env.step(w_final_np, p=None, baseline_action=w_intent_np)
            returns_manager = rewards_manager.total
            manager_reward_history.append(rewards_manager.total)

            baseline_info = info_manager.get('baseline')
            if baseline_info is None:
                raise RuntimeError('Baseline trajectory data missing while training Manager.')
            returns_analyst = baseline_info['reward'].total
            analyst_reward_history.append(baseline_info['reward'].total)
            wealth_analyst *= (1 + returns_analyst)
            wealth_manager *= (1 + returns_manager)

            # Compute rewards: raw Manager/Analyst (logging) and differential synergy reward
            r_final = self._compute_reward_signal(returns_manager, self.dsr_manager, scale=self.reward_scale_base)
            r_ind = self._compute_reward_signal(returns_analyst, self.dsr_analyst, scale=self.reward_scale_base)

            r_final_tensor = torch.from_numpy(r_final.astype(np.float32)).to(self.args.device)
            r_ind_tensor = torch.from_numpy(r_ind.astype(np.float32)).to(self.args.device)
            # Use reward difference (same reward definition) as synergy signal
            r_syn = (r_final_tensor - r_ind_tensor) * self.reward_scale_diff
            syn_rewards_raw.append(r_syn.detach().cpu().numpy())
            rewards_syn_list.append(r_syn)

            log_probs_manager.append(log_prob_manager)

            # Update state
            X_a = next_states
            masks = trade_masks
            if done:
                break

        # Policy gradient update (only Manager, differential reward)
        loss_pg = self._compute_policy_loss(log_probs_manager, rewards_syn_list, baseline_key='manager')
        loss = loss_pg

        self.optimizer_manager.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.manager.parameters(), getattr(self.args, 'grad_clip', 1.0))
        self.optimizer_manager.step()

        self.total_steps += steps

        return {
            'loss': loss.item(),
            'steps': steps,
            'avg_reward_syn': np.mean([r.mean() for r in syn_rewards_raw]) if syn_rewards_raw else 0.0,
            'avg_reward_analyst': np.mean([np.mean(r) for r in analyst_reward_history]) if analyst_reward_history else 0.0,
            'avg_reward_manager': np.mean([np.mean(r) for r in manager_reward_history]) if manager_reward_history else 0.0
        }

    def _compute_policy_loss(self, log_probs, rewards, baseline_key=None):
        """
        Compute REINFORCE policy gradient loss.

        Args:
            log_probs: List of log probabilities
            rewards: List of rewards
            baseline_key: str or None, choose EMA baseline ('analyst'/'manager')
        Returns:
            loss: Policy gradient loss
        """
        # Compute discounted returns
        returns = []
        G = 0
        gamma = getattr(self.args, 'gamma', 0.99)

        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)

        returns = torch.stack(returns)  # [T, batch]

        # EMA value baseline (per-agent) to reduce variance
        if baseline_key is not None and baseline_key in self.baselines:
            # Update baseline with mean return over time and batch
            ret_mean = returns.mean().item()
            prev = self.baselines[baseline_key]
            beta = self.baseline_decay
            self.baselines[baseline_key] = beta * prev + (1 - beta) * ret_mean
            baseline = self.baselines[baseline_key]
            advantages = returns - baseline
        else:
            advantages = returns

        # Advantage normalization
        adv_mean = advantages.mean()
        adv_std = advantages.std()
        advantages = (advantages - adv_mean) / (adv_std + EPS)

        # Policy gradient loss: -E[log pi(a) * G]
        log_probs = torch.stack(log_probs)
        loss = -(log_probs * advantages.detach()).mean()

        return loss

    def evaluate(self, mode='test'):
        """
        Evaluate the A2M agent.

        Args:
            mode: 'test' or 'val'
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        self.analyst.eval()
        self.manager.eval()

        if mode == 'test':
            self.env.set_test()
        else:
            self.env.set_eval()

        states, masks = self.env.reset()
        X_a = states

        batch_size = X_a.shape[0]

        wealth_manager_curve = [np.ones(batch_size, dtype=np.float32)]
        wealth_analyst_curve = [np.ones(batch_size, dtype=np.float32)] if self.phase == 2 else None

        with torch.no_grad():
            while True:
                X_a_tensor = torch.from_numpy(X_a).to(self.args.device)
                masks_tensor = torch.from_numpy(masks).to(self.args.device).bool() if masks is not None else None

                # Analyst generates intent (deterministic for evaluation)
                H_T, w_intent, _, logits_intent = self.analyst(X_a_tensor, deterministic=True, mask=masks_tensor)

                # Manager generates final portfolio
                if self.phase == 2:
                    w_final, _ = self.manager(
                        X_a_tensor, H_T, w_intent, logits_intent, deterministic=True, mask=masks_tensor
                    )
                    baseline_np = w_intent.detach().cpu().numpy()
                else:
                    # Phase 1: only evaluate Analyst
                    w_final = w_intent
                    baseline_np = None

                # Execute final portfolio (pass full (N+1) dimensional weights)
                w_final_np = w_final.detach().cpu().numpy()  # [batch, N+1]
                next_states, rewards, _, trade_masks, done, info = \
                    self.env.step(w_final_np, p=None, baseline_action=baseline_np)

                returns_manager = rewards.total
                total_value = np.asarray(info['total_value'], dtype=np.float32)
                if total_value.ndim == 0:
                    total_value = total_value.reshape(1)
                wealth_manager_curve.append(total_value.copy())

                # Track Analyst baseline (if in Phase 2)
                if self.phase == 2:
                    baseline_info = info.get('baseline')
                    if baseline_info is None:
                        raise RuntimeError('Baseline trajectory missing during evaluation.')
                    baseline_value = np.asarray(baseline_info['total_value'], dtype=np.float32)
                    if baseline_value.ndim == 0:
                        baseline_value = baseline_value.reshape(1)
                    wealth_analyst_curve.append(baseline_value.copy())

                X_a = next_states
                masks = trade_masks
                if done:
                    break

        manager_curve = np.stack(wealth_manager_curve, axis=1).astype(np.float32)  # [batch, time]
        manager_metrics = calculate_metrics(manager_curve, trade_mode='M')
        final_wealth_manager = manager_curve[:, -1]

        metrics = {
            'final_wealth': float(final_wealth_manager.mean()),
            'total_return': float((final_wealth_manager - 1.0).mean()),
            'apr': float(manager_metrics['APR'].mean()),
            'avol': float(manager_metrics['AVOL'].mean()),
            'sharpe_ratio': float(manager_metrics['ASR'].mean()),
            'mdd': float(manager_metrics['MDD'].mean()),
            'cr': float(manager_metrics['CR'].mean()),
            'ddr': float(manager_metrics['DDR'].mean()),
            'wealth_curve': manager_curve
        }

        if self.phase == 2 and wealth_analyst_curve is not None:
            analyst_curve = np.stack(wealth_analyst_curve, axis=1).astype(np.float32)
            analyst_metrics = calculate_metrics(analyst_curve, trade_mode='M')
            final_wealth_analyst = analyst_curve[:, -1]
            metrics['analyst_final_wealth'] = float(final_wealth_analyst.mean())
            metrics['analyst_total_return'] = float((final_wealth_analyst - 1.0).mean())
            metrics['analyst_metrics'] = {
                'apr': float(analyst_metrics['APR'].mean()),
                'avol': float(analyst_metrics['AVOL'].mean()),
                'sharpe_ratio': float(analyst_metrics['ASR'].mean()),
                'mdd': float(analyst_metrics['MDD'].mean()),
                'cr': float(analyst_metrics['CR'].mean()),
                'ddr': float(analyst_metrics['DDR'].mean())
            }
            metrics['incremental_return'] = float((final_wealth_manager - final_wealth_analyst).mean())

        return metrics

    def _compute_reward_signal(self, returns, tracker, scale=1.0):
        """
        Compute reward based on configured type.

        Args:
            returns: np.ndarray of step returns
            tracker: DSRTracker instance (used when reward_type='dsr')
            scale: float - reward scaling factor
        """
        returns_np = np.asarray(returns, dtype=np.float32)
        # Risk penalty for raw-return reward
        risk_lambda = float(getattr(self.args, 'risk_lambda', 0.0))
        if risk_lambda < 0:
            raise ValueError("risk_lambda must be non-negative.")

        if self.reward_type == 'dsr':
            if tracker is None:
                raise ValueError("DSR reward requires a tracker instance.")
            base_reward = np.asarray(tracker.compute_reward(returns_np), dtype=np.float32)
        elif self.reward_type == 'return':
            # Quadratic risk penalty: r = r - lambda * r^2
            base_reward = returns_np - risk_lambda * (returns_np ** 2)
        else:
            raise ValueError(f"Unsupported reward_type: {self.reward_type}")
        return base_reward * float(scale)

    def save(self, path):
        """Save model checkpoint."""
        torch.save({
            'analyst_state_dict': self.analyst.state_dict(),
            'manager_state_dict': self.manager.state_dict(),
            'optimizer_analyst': self.optimizer_analyst.state_dict(),
            'optimizer_manager': self.optimizer_manager.state_dict(),
            'phase': self.phase,
            'total_steps': self.total_steps
        }, path)

    def load(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.args.device)
        self.analyst.load_state_dict(checkpoint['analyst_state_dict'])
        self.manager.load_state_dict(checkpoint['manager_state_dict'])
        self.optimizer_analyst.load_state_dict(checkpoint['optimizer_analyst'])
        self.optimizer_manager.load_state_dict(checkpoint['optimizer_manager'])
        self.phase = checkpoint['phase']
        self.total_steps = checkpoint['total_steps']
