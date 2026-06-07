"""
Manager Layer for A2M Framework
Models cross-asset synergy and generates final portfolio allocation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class nconv(nn.Module):
    """Graph convolution operation via Einstein summation."""
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        # x: [batch, channels, num_nodes, time]
        # A: [num_nodes, num_nodes]
        x = torch.einsum('ncvl,vw->ncwl', (x, A))
        return x.contiguous()


class GraphConvNet(nn.Module):
    """
    Graph Convolutional Network for static structural relationships.
    Multi-hop graph convolution block without residual connections.
    """
    def __init__(self, c_in, c_out, dropout, support_len=2, order=2):
        super(GraphConvNet, self).__init__()
        self.nconv = nconv()
        self.order = order

        # Input channels: (order * support_len + 1) * c_in
        # +1 for the original input
        c_in_total = (order * support_len + 1) * c_in

        self.mlp = nn.Conv2d(c_in_total, c_out, kernel_size=(1, 1))
        self.dropout = dropout

    def forward(self, x, support):
        """
        Args:
            x: [batch, channels, num_nodes, time]
            support: list of adjacency matrices
        Returns:
            h: [batch, c_out, num_nodes, time]
        """
        out = [x]

        # Multi-hop graph convolution
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)

            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)

        return h


class SpatialAttentionLayer(nn.Module):
    """
    Spatial Attention mechanism for dynamic correlation modeling (Equation 4 in paper).
    Captures time-varying relationships between assets.
    """
    def __init__(self, num_nodes, in_features, in_len):
        super(SpatialAttentionLayer, self).__init__()
        self.W1 = nn.Linear(in_len, 1, bias=False)
        self.W2 = nn.Linear(in_features, in_len, bias=False)
        self.W3 = nn.Linear(in_features, 1, bias=False)
        self.V = nn.Linear(num_nodes, num_nodes)

        # Avoid batch-normalizing across nodes to prevent cross-asset leakage

    def forward(self, inputs):
        """
        Args:
            inputs: [batch, num_features, num_nodes, window_len]
        Returns:
            S: [batch, num_nodes, num_nodes] - Spatial attention matrix
        """
        # inputs: (batch, num_features, num_nodes, window_len)
        part1 = inputs.permute(0, 2, 1, 3)  # [batch, num_nodes, num_features, window_len]
        part2 = inputs.permute(0, 2, 3, 1)  # [batch, num_nodes, window_len, num_features]

        part1 = self.W1(part1).squeeze(-1)  # [batch, num_nodes, num_features]
        part1 = self.W2(part1)  # [batch, num_nodes, in_len]
        part2 = self.W3(part2).squeeze(-1).permute(0, 2, 1)  # [batch, num_features, num_nodes]

        # Compute attention scores and normalize
        S = torch.bmm(part1, part2)  # [batch, num_nodes, num_nodes]
        S = F.relu(S)
        S = self.V(S)
        S = F.softmax(S, dim=-1)

        return S


class ManagerLayer(nn.Module):
    """
    Manager Layer: Portfolio Synergy Construction
    - Receives temporal features H_T and intent portfolio w_intent from Analyst
    - Models cross-asset relationships via GCN and Spatial Attention
    - Generates final portfolio with synergistic adjustments

    Ablation switches:
    - use_gcn: If False, skip GCN branch (for w/o GCN ablation)
    - use_spatial_attn: If False, skip Spatial Attention (for w/o S-A ablation)
    """
    def __init__(self, num_assets, in_features, hidden_dim_analyst, hidden_dim_manager,
                 window_len, dropout=0.3, gcn_order=2, D_a=32,
                 adjacency_matrix=None, use_adaptive=True, adaptive_dim=8,
                 max_asset_weight=None, use_gcn=True, use_spatial_attn=True):
        super(ManagerLayer, self).__init__()
        self.num_assets = num_assets
        self.hidden_dim_manager = hidden_dim_manager
        self.max_asset_weight = max_asset_weight

        # Ablation switches
        self.use_gcn = use_gcn
        self.use_spatial_attn = use_spatial_attn

        # Input: concatenate original features X_a and temporal features H_T
        # Shape: [batch, num_assets, window_len, in_features + hidden_dim_analyst]
        self.input_dim = in_features + hidden_dim_analyst

        # Static adjacency matrix
        if adjacency_matrix is not None:
            normalized_adj = self._normalize_adjacency(adjacency_matrix)
            self.register_buffer('adjacency', normalized_adj)
            self.supports = [normalized_adj]
            self.support_len = 1
        else:
            self.supports = []
            self.support_len = 0

        # Adaptive adjacency matrix (learnable)
        self.use_adaptive = use_adaptive
        if use_adaptive:
            # Use multi-dimensional embeddings to avoid rank-1 adaptive graph
            self.nodevec = nn.Parameter(torch.randn(num_assets, adaptive_dim), requires_grad=True)
            self.support_len += 1

        # Optional normalization on concatenated input to stabilize scale of [X_a; H_T]
        self.input_norm = nn.BatchNorm2d(self.input_dim)

        # GCN branch for static structural synergy (conditional)
        if self.use_gcn:
            self.gcn = GraphConvNet(self.input_dim, hidden_dim_manager, dropout,
                                   support_len=self.support_len, order=gcn_order)
        else:
            # Fallback: simple linear projection when GCN is disabled
            self.linear_proj = nn.Conv2d(self.input_dim, hidden_dim_manager, kernel_size=(1, 1))
            self.linear_dropout = nn.Dropout(dropout)

        # Spatial Attention branch for dynamic synergy (conditional)
        if self.use_spatial_attn:
            self.spatial_attention = SpatialAttentionLayer(num_assets, self.input_dim, window_len)

        # FC layers for residual policy
        self.fc1 = nn.Conv2d(hidden_dim_manager, hidden_dim_manager, kernel_size=(1, 1))
        self.bn1 = nn.BatchNorm2d(hidden_dim_manager)

        # Pool over time dimension
        self.pool = nn.AdaptiveAvgPool2d((num_assets, 1))

        # Residual delta heads (stocks + cash)
        self.fc_delta = nn.Linear(hidden_dim_manager + 2, 1)
        self.fc_cash = nn.Sequential(
            nn.Linear(hidden_dim_manager + 1, hidden_dim_manager),
            nn.ReLU(),
            nn.Linear(hidden_dim_manager, 1)
        )

        # Learnable log standard deviation for delta logits
        self.action_std_log = nn.Parameter(torch.full((num_assets + 1,), -1.0))

    def forward(self, X_a, H_T, w_intent, logits_intent, deterministic=False, mask=None):
        """
        Args:
            X_a: [batch, num_assets, window_len, in_features] - Original asset features
            H_T: [batch, num_assets, window_len, hidden_dim_analyst] - Temporal features from Analyst
            w_intent: [batch, num_assets+1] - Intent portfolio from Analyst (N stocks + cash)
            logits_intent: [batch, num_assets+1] - Analyst logits before softmax
            mask: [batch, num_assets] bool, True for invalid assets
        Returns:
            w_final: [batch, num_assets+1] - Final portfolio (N stocks + cash)
                     w_final[:, :N] are stock weights, w_final[:, N] is cash weight
        """
        batch_size = X_a.shape[0]

        # 1. Concatenate original features and temporal features
        H_in = torch.cat([X_a, H_T], dim=-1)  # [batch, N, K, F+D_h]

        # Permute for Conv2d: [batch, features, num_nodes, time]
        H_in = H_in.permute(0, 3, 1, 2)

        # Normalize concatenated input to reduce scale mismatch between X_a and H_T
        H_in = self.input_norm(H_in)

        # 2. Prepare supports (adjacency matrices) - only if GCN is enabled
        supports = []
        if self.use_gcn:
            if self.supports:
                supports.extend(self.supports)

            if self.use_adaptive:
                # Adaptive adjacency matrix (symmetric & row-normalized)
                logits = torch.mm(self.nodevec, self.nodevec.t())
                logits = 0.5 * (logits + logits.t())  # symmetrize
                logits = F.relu(logits)
                adp = torch.softmax(logits, dim=-1)
                adp = 0.5 * (adp + adp.t())  # enforce symmetry after softmax
                adp = adp / (adp.sum(dim=-1, keepdim=True) + 1e-6)
                supports.append(adp)

        # 3. GCN branch: static structural synergy (conditional)
        if self.use_gcn:
            Z_features = self.gcn(H_in, supports)  # [batch, D_syn, N, K]
        else:
            # Fallback: simple linear projection
            Z_features = self.linear_proj(H_in)  # [batch, D_syn, N, K]
            Z_features = self.linear_dropout(Z_features)

        # 4. Spatial Attention branch: dynamic synergy (conditional)
        if self.use_spatial_attn:
            S = self.spatial_attention(H_in)  # [batch, N, N]
            # 5. Feature fusion: apply spatial attention to features
            # S: [batch, N, N], Z_features: [batch, D_syn, N, K]
            # Result: [batch, D_syn, N, K]
            H_syn = torch.einsum('bnm,bcml->bcnl', S, Z_features)
        else:
            # Skip spatial attention - use features directly
            H_syn = Z_features

        # 6. Transform synergy features
        H_syn = F.relu(self.bn1(self.fc1(H_syn)))

        # 7. Pool over time dimension
        H_syn_pooled = self.pool(H_syn).squeeze(-1)  # [batch, D_syn, N]
        H_syn_pooled = H_syn_pooled.permute(0, 2, 1)  # [batch, N, D_syn]

        # 8. Inject intent portfolio (stocks + cash) as explicit guidance
        # w_intent is [batch, N+1]; broadcast cash weight to all assets
        w_intent_stocks = w_intent[:, :self.num_assets].unsqueeze(-1)  # [batch, N, 1]
        w_intent_cash = w_intent[:, self.num_assets:self.num_assets + 1].unsqueeze(-1)  # [batch, 1, 1]
        w_intent_cash = w_intent_cash.expand(-1, self.num_assets, 1)  # [batch, N, 1]
        H_concat = torch.cat([H_syn_pooled, w_intent_stocks, w_intent_cash], dim=-1)  # [batch, N, D_syn+2]

        # 9. Generate residual delta logits for assets
        delta_mu_assets = self.fc_delta(H_concat).squeeze(-1)  # [batch, N]

        # 10. Generate residual delta for cash using pooled context
        cash_context = torch.mean(H_syn_pooled, dim=1)  # [batch, D_syn]
        cash_intent = w_intent[:, self.num_assets].unsqueeze(-1)  # [batch, 1]
        cash_input = torch.cat([cash_context, cash_intent], dim=-1)
        delta_mu_cash = self.fc_cash(cash_input).squeeze(-1)  # [batch]

        delta_mu = torch.cat([delta_mu_assets, delta_mu_cash.unsqueeze(-1)], dim=1)  # [batch, N+1]
        delta_logits, log_prob = self._sample_delta(delta_mu, deterministic=deterministic)

        logits_final = logits_intent + delta_logits
        if mask is not None:
            logits_final = logits_final.clone()
            logits_final[:, :self.num_assets] = logits_final[:, :self.num_assets].masked_fill(mask, -1e9)
        w_final = F.softmax(logits_final, dim=-1)
        w_final = self._apply_weight_cap(w_final)

        return w_final, log_prob

    @staticmethod
    def _normalize_adjacency(adj, eps=1e-6):
        """Symmetric degree normalization to stabilize multi-hop GCN."""
        if adj.dim() != 2:
            raise ValueError("Adjacency must be 2-D (num_nodes x num_nodes).")
        deg = torch.clamp(adj.sum(dim=1), min=eps)
        deg_inv_sqrt = torch.pow(deg, -0.5)
        deg_inv_sqrt = torch.diag(deg_inv_sqrt)
        return deg_inv_sqrt @ adj @ deg_inv_sqrt

    def _sample_delta(self, delta_mu, deterministic=False):
        if deterministic:
            sampled_delta = delta_mu
            log_prob = None
        else:
            std = torch.exp(self.action_std_log).unsqueeze(0)
            std = torch.clamp(std, min=1e-3)
            std = std.expand_as(delta_mu)
            dist = Normal(delta_mu, std)
            sampled_delta = dist.sample()
            log_prob = dist.log_prob(sampled_delta).sum(dim=-1)

        return sampled_delta, log_prob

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
        return w_new / (w_new.sum(dim=1, keepdim=True) + 1e-8)


if __name__ == "__main__":
    # Test Manager Layer
    batch_size = 32
    num_assets = 24
    window_len = 13
    in_features = 6
    hidden_dim_analyst = 128
    hidden_dim_manager = 64

    # Create model
    adjacency = torch.rand(num_assets, num_assets)
    adjacency = (adjacency + adjacency.t()) / 2  # Symmetric
    manager = ManagerLayer(num_assets, in_features, hidden_dim_analyst, hidden_dim_manager,
                          window_len, adjacency_matrix=adjacency)

    # Create dummy inputs
    X_a = torch.randn(batch_size, num_assets, window_len, in_features)
    H_T = torch.randn(batch_size, num_assets, window_len, hidden_dim_analyst)
    w_intent = torch.softmax(torch.randn(batch_size, num_assets + 1), dim=1)
    logits_intent = torch.randn(batch_size, num_assets + 1)

    # Forward pass
    w_final, log_prob = manager(X_a, H_T, w_intent, logits_intent)

    print(f"X_a shape: {X_a.shape}")
    print(f"H_T shape: {H_T.shape}")
    print(f"w_intent shape: {w_intent.shape}")
    print(f"w_final shape: {w_final.shape}")
    print(f"log_prob shape: {log_prob.shape}")
    print(f"w_final sum (should be ~1.0): {w_final.sum(dim=1).mean().item():.6f}")
    print(f"w_final sample: {w_final[0, :5]}")

    print("\nManager Layer test passed.")
