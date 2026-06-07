"""
Analyst Layer for A2M Framework
Extracts temporal features from individual asset data and generates intent portfolio.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

EPS = 1e-8


class TemporalConvBlock(nn.Module):
    """
    Temporal Convolutional Network (TCN) for extracting temporal features.
    TCN block for asset-level temporal feature extraction.
    """
    def __init__(self, in_features, hidden_dim, num_blocks=4, kernel_size=2, dropout=0.3):
        super(TemporalConvBlock, self).__init__()
        self.num_blocks = num_blocks
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.dilations = []

        # Start convolution: transform input features to hidden dimension
        self.start_conv = nn.Conv2d(in_features, hidden_dim, kernel_size=(1, 1))
        self.bn_start = nn.BatchNorm2d(hidden_dim)

        # TCN layers with exponentially increasing dilation
        self.tcn_layers = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        dilation = 1
        receptive_field = 1
        for i in range(num_blocks):
            # TCN layer with dilation
            tcn_layer = nn.Sequential(
                nn.Conv2d(in_channels=hidden_dim,
                         out_channels=hidden_dim,
                         kernel_size=(1, kernel_size),
                         dilation=dilation),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm2d(hidden_dim)
            )
            self.tcn_layers.append(tcn_layer)
            self.dilations.append(dilation)

            # Residual connection
            self.residual_convs.append(
                nn.Conv2d(in_channels=hidden_dim,
                         out_channels=hidden_dim,
                         kernel_size=(1, 1))
            )

            self.bns.append(nn.BatchNorm2d(hidden_dim))

            dilation *= 2
            receptive_field += (kernel_size - 1) * (2 ** i)

        self.receptive_field = receptive_field

    def forward(self, X):
        """
        Args:
            X: [batch, num_assets, window_len, in_features]
        Returns:
            H_T: [batch, num_assets, window_len, hidden_dim] - Temporal features
        """
        # Permute to [batch, features, num_assets, window_len] for Conv2d
        x = X.permute(0, 3, 1, 2)

        # Padding if needed
        # Per-layer padding handles length preservation; no global pad needed here

        # Start convolution
        x = self.bn_start(self.start_conv(x))

        # TCN layers with residual connections
        for i in range(self.num_blocks):
            # Left pad to preserve causal structure and keep output length
            pad_len = self.dilations[i] * (self.kernel_size - 1)
            x_padded = F.pad(x, (pad_len, 0, 0, 0))

            residual = self.residual_convs[i](x_padded)
            x_out = self.tcn_layers[i](x_padded)
            # Align residual length to conv output if padding enlarged it
            if residual.shape[3] != x_out.shape[3]:
                residual = residual[:, :, :, -x_out.shape[3]:]
            x = self.bns[i](x_out + residual)

        # Permute back to [batch, num_assets, window_len, hidden_dim]
        H_T = x.permute(0, 2, 3, 1)

        return H_T


class TemporalAttentionPool(nn.Module):
    """
    Temporal attention pooling mechanism (Equation 3 in paper).
    Aggregates temporal features across time steps using attention.
    """
    def __init__(self, hidden_dim):
        super(TemporalAttentionPool, self).__init__()
        self.W_a = nn.Linear(hidden_dim, hidden_dim)
        self.b_a = nn.Parameter(torch.zeros(hidden_dim))
        self.v_a = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, H_T):
        """
        Args:
            H_T: [batch, num_assets, window_len, hidden_dim]
        Returns:
            Z: [batch, num_assets, hidden_dim] - Pooled temporal features
        """
        batch, num_assets, window_len, hidden_dim = H_T.shape

        # Reshape for parallel processing
        H_flat = H_T.view(batch * num_assets, window_len, hidden_dim)

        # Calculate attention scores: e_ik = v_a^T * tanh(W_a * H_T_ik + b_a)
        attn_input = torch.tanh(self.W_a(H_flat) + self.b_a)  # [B*N, K, D_h]
        e = self.v_a(attn_input).squeeze(-1)  # [B*N, K]

        # Normalize with softmax: alpha_ik = exp(e_ik) / sum_j(exp(e_ij))
        alpha = F.softmax(e, dim=-1)  # [B*N, K]

        # Weighted sum: z_i = sum_k(alpha_ik * H_T_ik)
        Z_flat = torch.bmm(alpha.unsqueeze(1), H_flat).squeeze(1)  # [B*N, D_h]

        # Reshape back
        Z = Z_flat.view(batch, num_assets, hidden_dim)

        return Z


class AnalystLayer(nn.Module):
    """
    Analyst Layer: Individual Asset Evaluation
    - Extracts temporal features using TCN
    - Generates intent portfolio using temporal attention pooling
    """
    def __init__(self, num_assets, in_features, hidden_dim, window_len,
                 num_blocks=4, kernel_size=2, dropout=0.3, max_asset_weight=None):
        super(AnalystLayer, self).__init__()
        self.num_assets = num_assets
        self.hidden_dim = hidden_dim
        self.max_asset_weight = max_asset_weight

        # TCN for temporal feature extraction
        self.tcn = TemporalConvBlock(in_features, hidden_dim, num_blocks, kernel_size, dropout)

        # Temporal attention pooling
        self.attention_pool = TemporalAttentionPool(hidden_dim)

        # FC layer to generate logits for risky assets
        self.fc_intent = nn.Linear(hidden_dim, 1)

        # Learnable cash bias (A2M paper Page 4: "learnable cash bias b_cash_A")
        self.cash_bias = nn.Parameter(torch.zeros(1))
        # Learnable log standard deviation for stochastic logits (N assets + cash)
        self.action_std_log = nn.Parameter(torch.zeros(num_assets + 1))

    def forward(self, X, deterministic=False, mask=None):
        """
        Args:
            X: [batch, num_assets, window_len, in_features] - Asset features
            mask: [batch, num_assets] bool, True for invalid assets (set prob->0)
        Returns:
            H_T: temporal features for Manager
            w_intent: sampled intent portfolio weights
            log_prob: log probability of sampled logits (None if deterministic)
            logits_full: pre-softmax logits for [assets, cash]
        """
        original_window_len = X.shape[2]

        # Extract temporal features
        H_T_raw = self.tcn(X)  # [batch, num_assets, K', hidden_dim] where K' <= K

        # Pad H_T to match original window_len if needed
        if H_T_raw.shape[2] < original_window_len:
            # Pad on the left (time dimension)
            pad_size = original_window_len - H_T_raw.shape[2]
            # Use zeros for padding
            padding = torch.zeros(H_T_raw.shape[0], H_T_raw.shape[1], pad_size, H_T_raw.shape[3],
                                 device=H_T_raw.device, dtype=H_T_raw.dtype)
            H_T = torch.cat([padding, H_T_raw], dim=2)  # [batch, num_assets, window_len, hidden_dim]
        else:
            H_T = H_T_raw

        # Temporal attention pooling
        Z = self.attention_pool(H_T)  # [batch, num_assets, hidden_dim]

        # Generate logits for risky assets
        logits_assets = self.fc_intent(Z).squeeze(-1)  # [batch, num_assets]
        if mask is not None:
            logits_assets = logits_assets.masked_fill(mask, -1e9)

        # Concatenate logits with cash bias and apply softmax
        # A2M paper Page 4: "w^intent_t = Softmax([L^intent_t; b_cash_A])"
        batch_size = X.shape[0]
        cash_bias_batch = self.cash_bias.expand(batch_size, 1)  # [batch, 1]
        logits_full = torch.cat([logits_assets, cash_bias_batch], dim=1)  # [batch, num_assets+1]

        # Sample stochastic logits and map to portfolio weights
        w_intent, log_prob = self._sample_portfolio(logits_full, deterministic=deterministic)
        w_intent = self._apply_weight_cap(w_intent)

        return H_T, w_intent, log_prob, logits_full

    def _sample_portfolio(self, logits, deterministic=False):
        """
        Sample logits via Gaussian noise and convert to portfolio weights.
        """
        if deterministic:
            sampled_logits = logits
            log_prob = None
        else:
            std = torch.exp(self.action_std_log).unsqueeze(0)
            std = torch.clamp(std, min=1e-3)
            std = std.expand_as(logits)
            dist = Normal(logits, std)
            sampled_logits = dist.sample()
            log_prob = dist.log_prob(sampled_logits).sum(dim=-1)

        w = F.softmax(sampled_logits, dim=-1)
        return w, log_prob

    def _apply_weight_cap(self, w):
        """
        Cap per-asset weight and shift remainder to cash.
        """
        if self.max_asset_weight is None or self.max_asset_weight <= 0:
            return w
        assets = w[:, :self.num_assets]
        cash = w[:, self.num_assets:]
        assets_capped = torch.clamp(assets, max=self.max_asset_weight)
        sum_after = assets_capped.sum(dim=1, keepdim=True) + cash.sum(dim=1, keepdim=True)
        deficit = 1.0 - sum_after
        cash_adjusted = cash + deficit
        w_new = torch.cat([assets_capped, cash_adjusted], dim=1)
        # Safeguard against numerical drift
        return w_new / (w_new.sum(dim=1, keepdim=True) + EPS)


if __name__ == "__main__":
    # Test Analyst Layer
    batch_size = 32
    num_assets = 24
    window_len = 13
    in_features = 6
    hidden_dim = 128

    # Create model
    analyst = AnalystLayer(num_assets, in_features, hidden_dim, window_len)

    # Create dummy input
    X = torch.randn(batch_size, num_assets, window_len, in_features)

    # Forward pass
    H_T, w_intent, log_prob, logits_full = analyst(X)

    print(f"Input shape: {X.shape}")
    print(f"H_T shape: {H_T.shape}")
    print(f"w_intent shape: {w_intent.shape}")
    print(f"log_prob shape: {log_prob.shape}")
    print(f"logits_full shape: {logits_full.shape}")
    print(f"w_intent sum (should be ~1.0): {w_intent.sum(dim=1).mean().item():.6f}")
    print(f"w_intent sample: {w_intent[0, :5]}")

    print("\nAnalyst Layer test passed.")
