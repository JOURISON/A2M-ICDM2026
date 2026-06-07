"""
A2M Training Script: Two-Phase Hierarchical Reinforcement Learning
- Phase 1: Pre-train Analyst (500 epochs)
- Phase 2: Train Manager with frozen Analyst (1000 epochs)
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

from .model.Analyst import AnalystLayer
from .model.Manager import ManagerLayer
from .environment.portfolio_env import PortfolioEnv
from .agent_a2m import A2MAgent
from .utils.parse_config import parse_config


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "hyper_a2m_test.json"


def _parse_tag_from_argv(argv):
    """Lightweight CLI tag parser (supports --tag VALUE or --tag=VALUE or -t VALUE)."""
    tag_value = None
    i = 0
    while i < len(argv):
        item = argv[i]
        if item.startswith('--tag='):
            tag_value = item.split('=', 1)[1]
            break
        if item.startswith('-t='):
            tag_value = item.split('=', 1)[1]
            break
        if item in ('--tag', '-t'):
            if i + 1 < len(argv):
                tag_value = argv[i + 1]
            break
        i += 1
    return tag_value


def setup_logger(save_dir):
    """Setup logging."""
    logger = logging.getLogger()
    logger.setLevel('INFO')
    logger.handlers.clear()
    BASIC_FORMAT = "%(asctime)s:%(levelname)s:%(message)s"
    DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
    formatter = logging.Formatter(BASIC_FORMAT, DATE_FORMAT)

    # Console handler
    chlr = logging.StreamHandler()
    chlr.setFormatter(formatter)
    chlr.setLevel('INFO')
    logger.addHandler(chlr)

    # File handler
    fhlr = logging.FileHandler(os.path.join(save_dir, 'logger.log'))
    fhlr.setFormatter(formatter)
    logger.addHandler(fhlr)

    return logger


def load_data(args, logger):
    """Load market data."""
    data_root = Path(getattr(args, "data_dir", "") or os.environ.get("A2M_DATA_DIR", "data"))
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root

    market = str(args.market).upper()
    data_dir = data_root / market
    if not data_dir.exists():
        data_dir = data_root / str(args.market)

    matrix_path = data_dir / args.relation_file

    logger.info(f"Loading data from {data_dir}")

    # Load data
    stocks_data = np.load(data_dir / 'stocks_data.npy')
    rate_of_return = np.load(data_dir / 'ror.npy')
    A = torch.from_numpy(np.load(matrix_path)).float().to(args.device)
    args.market = market

    # For long-only, market_data is not needed
    market_history = None

    # Auto-calculate test_idx
    data_length = rate_of_return.shape[1]
    test_idx = int(data_length * 0.8)
    logger.info(f'{args.market}: test_idx={test_idx} (80% of {data_length} timesteps)')

    # Calculate test_start_idx
    test_start_idx = None
    if hasattr(args, 'use_full_data_for_test') and args.use_full_data_for_test:
        train_start = 5 * (args.window_len + 1) - 1
        test_start_idx = getattr(args, 'test_start_idx', train_start) or train_start
        logger.info(f"use_full_data_for_test=True, test_start_idx={test_start_idx}")

    return stocks_data, rate_of_return, market_history, A, test_idx, test_start_idx


def create_environment(stocks_data, rate_of_return, market_history, args, test_idx, test_start_idx, logger):
    """Create portfolio environment."""
    logger.info("Creating portfolio environment (long-only mode)")

    env = PortfolioEnv(
        assets_data=stocks_data,
        market_data=market_history if market_history is not None else np.zeros((rate_of_return.shape[1], 1)),
        rtns_data=rate_of_return,
        in_features=[args.in_features, 0],  # [asset_features, market_features=0 for long-only]
        val_idx=test_idx,
        test_idx=test_idx,
        batch_size=args.batch_size,
        fee=args.fee,
        time_cost=args.time_cost,
        window_len=args.window_len,
        trade_len=args.trade_len,
        max_steps=args.max_steps,
        norm_type=args.norm_type,
        is_norm=True,
        allow_short=False,  # Force long-only for A2M
        test_start_idx=test_start_idx,
        track_baseline=True
    )

    logger.info(f"Environment created: {args.num_assets} assets, window_len={args.window_len}")
    return env


def create_models(args, adjacency_matrix):
    """Create Analyst and Manager models."""
    max_w = getattr(args, 'max_asset_weight', None)

    analyst = AnalystLayer(
        num_assets=args.num_assets,
        in_features=args.in_features,
        hidden_dim=args.analyst_hidden_dim,
        window_len=args.window_len,
        num_blocks=args.analyst_num_blocks,
        kernel_size=args.analyst_kernel_size,
        dropout=args.dropout,
        max_asset_weight=max_w
    ).to(args.device)

    manager = ManagerLayer(
        num_assets=args.num_assets,
        in_features=args.in_features,
        hidden_dim_analyst=args.analyst_hidden_dim,
        hidden_dim_manager=args.manager_hidden_dim,
        window_len=args.window_len,
        dropout=args.dropout,
        gcn_order=args.gcn_order,
        D_a=args.D_a,
        adjacency_matrix=adjacency_matrix,
        use_adaptive=args.use_adaptive,
        max_asset_weight=max_w
    ).to(args.device)

    return analyst, manager


def train_phase1(agent, args, logger, save_dir, analyst_dir):
    """
    Phase 1: Pre-train Analyst Layer
    """
    logger.info("=" * 80)
    logger.info("PHASE 1: Pre-training Analyst Layer")
    logger.info("=" * 80)

    best_sharpe = -np.inf
    best_epoch = 0
    best_model_path = None

    for epoch in range(1, args.phase1_epochs + 1):
        # Train
        train_info = agent.train_analyst_episode()

        # Evaluate every N epochs
        if epoch % args.eval_interval == 0 or epoch == args.phase1_epochs:
            eval_metrics = agent.evaluate(mode='test')

            logger.info(f"[Phase 1] Epoch {epoch}/{args.phase1_epochs}")
            logger.info(f"  Train Loss: {train_info['loss']:.4f}, Avg Reward: {train_info['avg_reward']:.4f}")
            logger.info(
                "  Test  - Final Wealth: {wealth:.4f}, Total Return: {ret:.2%}, APR: {apr:.2%}, "
                "AVOL: {avol:.2%}, Sharpe: {sharpe:.4f}, MDD: {mdd:.2%}, CR: {cr:.3f}, DDR: {ddr:.3f}"
                .format(
                    wealth=eval_metrics['final_wealth'],
                    ret=eval_metrics['total_return'],
                    apr=eval_metrics['apr'],
                    avol=eval_metrics['avol'],
                    sharpe=eval_metrics['sharpe_ratio'],
                    mdd=eval_metrics['mdd'],
                    cr=eval_metrics['cr'],
                    ddr=eval_metrics['ddr']
                )
            )

            # Save best model
            if eval_metrics['sharpe_ratio'] > best_sharpe:
                best_sharpe = eval_metrics['sharpe_ratio']
                best_epoch = epoch
                file_name = f"best_analyst_epoch{epoch:04d}_sharpe{best_sharpe:.4f}.pth"
                best_model_path = os.path.join(analyst_dir, file_name)
                agent.save(best_model_path)
                logger.info(f"  New best Analyst saved to {file_name}. Sharpe: {best_sharpe:.4f}")

    logger.info(f"\nPhase 1 Complete! Best Epoch: {best_epoch}, Best Sharpe: {best_sharpe:.4f}\n")

    # Load best Analyst for Phase 2
    if best_model_path is None:
        raise RuntimeError("No Analyst checkpoint was saved during Phase 1.")
    agent.load(best_model_path)
    logger.info(f"Loaded best Analyst from epoch {best_epoch} ({os.path.basename(best_model_path)})\n")


def train_phase2(agent, args, logger, save_dir, manager_dir):
    """
    Phase 2: Train Manager Layer (Analyst frozen)
    """
    logger.info("=" * 80)
    logger.info("PHASE 2: Training Manager Layer (Analyst Frozen)")
    logger.info("=" * 80)

    # Freeze Analyst
    agent.freeze_analyst()
    agent.phase = 2

    best_sharpe = -np.inf
    best_epoch = 0
    best_incremental_return = -np.inf
    best_manager_path = None

    for epoch in range(1, args.phase2_epochs + 1):
        # Train
        train_info = agent.train_manager_episode()

        # Evaluate every N epochs
        if epoch % args.eval_interval == 0 or epoch == args.phase2_epochs:
            eval_metrics = agent.evaluate(mode='test')

            logger.info(f"[Phase 2] Epoch {epoch}/{args.phase2_epochs}")
            logger.info(f"  Train Loss: {train_info['loss']:.4f}, "
                       f"Syn Reward: {train_info.get('avg_reward_syn', 0.0):.4f}, "
                       f"Manager Reward: {train_info['avg_reward_manager']:.4f}, "
                       f"Analyst Reward: {train_info['avg_reward_analyst']:.4f}")
            logger.info(
                "  Test  - Manager: Wealth={wealth:.4f}, Return={ret:.2%}, APR={apr:.2%}, "
                "AVOL={avol:.2%}, Sharpe={sharpe:.4f}, MDD={mdd:.2%}, CR={cr:.3f}, DDR={ddr:.3f}"
                .format(
                    wealth=eval_metrics['final_wealth'],
                    ret=eval_metrics['total_return'],
                    apr=eval_metrics['apr'],
                    avol=eval_metrics['avol'],
                    sharpe=eval_metrics['sharpe_ratio'],
                    mdd=eval_metrics['mdd'],
                    cr=eval_metrics['cr'],
                    ddr=eval_metrics['ddr']
                )
            )

            if 'analyst_final_wealth' in eval_metrics:
                analyst_metrics = eval_metrics.get('analyst_metrics', {})
                logger.info(
                    "        Analyst: Wealth={wealth:.4f}, Return={ret:.2%}, APR={apr:.2%}, "
                    "AVOL={avol:.2%}, Sharpe={sharpe:.4f}, MDD={mdd:.2%}, CR={cr:.3f}, DDR={ddr:.3f}"
                    .format(
                        wealth=eval_metrics['analyst_final_wealth'],
                        ret=eval_metrics['analyst_total_return'],
                        apr=analyst_metrics.get('apr', 0.0),
                        avol=analyst_metrics.get('avol', 0.0),
                        sharpe=analyst_metrics.get('sharpe_ratio', 0.0),
                        mdd=analyst_metrics.get('mdd', 0.0),
                        cr=analyst_metrics.get('cr', 0.0),
                        ddr=analyst_metrics.get('ddr', 0.0)
                    )
                )
                logger.info(f"        Incremental Return: {eval_metrics['incremental_return']:.2%}")

            # Save best model (based on Sharpe ratio)
            if eval_metrics['sharpe_ratio'] > best_sharpe:
                best_sharpe = eval_metrics['sharpe_ratio']
                best_epoch = epoch
                file_name = f"best_manager_epoch{epoch:04d}_sharpe{best_sharpe:.4f}.pth"
                best_manager_path = os.path.join(manager_dir, file_name)
                agent.save(best_manager_path)
                logger.info(f"  New best Manager saved to {file_name}. Sharpe: {best_sharpe:.4f}")

                if 'incremental_return' in eval_metrics:
                    best_incremental_return = eval_metrics['incremental_return']

    logger.info(f"\nPhase 2 Complete! Best Epoch: {best_epoch}, "
               f"Best Sharpe: {best_sharpe:.4f}, "
               f"Best Incremental Return: {best_incremental_return:.2%}\n")


def main():
    # Parse arguments
    import sys
    if len(sys.argv) > 1 and sys.argv[1].endswith('.json'):
        config_path = sys.argv[1]
    else:
        config_path = DEFAULT_CONFIG
    args = parse_config(config_path)

    # CLI tag override (takes precedence over config)
    cli_tag = _parse_tag_from_argv(sys.argv[1:])
    if cli_tag:
        args.tag = cli_tag

    # Optional user tag to disambiguate experiments
    tag = str(getattr(args, 'tag', '') or '').strip().replace(' ', '_')

    # Create save directory
    date_part = datetime.now().strftime("%m%d")
    time_part = datetime.now().strftime("%H:%M:%S")
    if tag:
        time_part = f"{time_part}_{tag}"
    output_root = Path(getattr(args, "output_dir", "") or os.environ.get("A2M_OUTPUT_DIR", "outputs"))
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    save_dir = output_root / date_part / time_part
    analyst_dir = save_dir / 'analyst'
    manager_dir = save_dir / 'manager'
    os.makedirs(analyst_dir, exist_ok=True)
    os.makedirs(manager_dir, exist_ok=True)

    # Setup logger
    logger = setup_logger(save_dir)
    logger.info("=" * 80)
    logger.info("A2M: Analyst-to-Manager Hierarchical RL for Portfolio Management")
    logger.info("=" * 80)
    logger.info(f"Save directory: {save_dir}")

    # Convert config to JSON-serializable format
    config_dict = vars(args).copy()
    if 'device' in config_dict:
        config_dict['device'] = str(config_dict['device'])
    logger.info(f"Configuration: {json.dumps(config_dict, indent=2)}\n")

    # Load data
    stocks_data, rate_of_return, market_history, A, test_idx, test_start_idx = \
        load_data(args, logger)

    # Create environment
    env = create_environment(stocks_data, rate_of_return, market_history, args,
                            test_idx, test_start_idx, logger)

    # Create models
    analyst, manager = create_models(args, A)
    logger.info(f"Analyst parameters: {sum(p.numel() for p in analyst.parameters()):,}")
    logger.info(f"Manager parameters: {sum(p.numel() for p in manager.parameters()):,}\n")

    # Create agent
    agent = A2MAgent(env, analyst, manager, args, logger)

    # Phase 1: Train Analyst
    train_phase1(agent, args, logger, save_dir, analyst_dir)

    # Phase 2: Train Manager
    train_phase2(agent, args, logger, save_dir, manager_dir)

    # Final evaluation
    logger.info("=" * 80)
    logger.info("FINAL EVALUATION")
    logger.info("=" * 80)
    final_metrics = agent.evaluate(mode='test')
    logger.info("Final Manager Performance:")
    logger.info(
        "  Wealth: {wealth:.4f}, Return: {ret:.2%}, APR: {apr:.2%}, AVOL: {avol:.2%}, "
        "Sharpe: {sharpe:.4f}, MDD: {mdd:.2%}, CR: {cr:.3f}, DDR: {ddr:.3f}"
        .format(
            wealth=final_metrics['final_wealth'],
            ret=final_metrics['total_return'],
            apr=final_metrics['apr'],
            avol=final_metrics['avol'],
            sharpe=final_metrics['sharpe_ratio'],
            mdd=final_metrics['mdd'],
            cr=final_metrics['cr'],
            ddr=final_metrics['ddr']
        )
    )
    if 'analyst_final_wealth' in final_metrics:
        am = final_metrics.get('analyst_metrics', {})
        logger.info("Final Analyst Baseline:")
        logger.info(
            "  Wealth: {wealth:.4f}, Return: {ret:.2%}, APR: {apr:.2%}, AVOL: {avol:.2%}, "
            "Sharpe: {sharpe:.4f}, MDD: {mdd:.2%}, CR: {cr:.3f}, DDR: {ddr:.3f}"
            .format(
                wealth=final_metrics['analyst_final_wealth'],
                ret=final_metrics['analyst_total_return'],
                apr=am.get('apr', 0.0),
                avol=am.get('avol', 0.0),
                sharpe=am.get('sharpe_ratio', 0.0),
                mdd=am.get('mdd', 0.0),
                cr=am.get('cr', 0.0),
                ddr=am.get('ddr', 0.0)
            )
        )
        logger.info(f"Incremental Return (Manager vs Analyst): {final_metrics['incremental_return']:.2%}")

    logger.info("\nTraining complete.")
    logger.info(f"Results saved to: {save_dir}")


if __name__ == "__main__":
    main()
