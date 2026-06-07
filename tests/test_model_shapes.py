import torch

from a2m.model.Analyst import AnalystLayer
from a2m.model.Manager import ManagerLayer


def test_a2m_model_forward_shapes():
    torch.manual_seed(0)

    batch_size = 4
    num_assets = 6
    window_len = 8
    in_features = 5
    analyst_hidden_dim = 16
    manager_hidden_dim = 12

    analyst = AnalystLayer(
        num_assets=num_assets,
        in_features=in_features,
        hidden_dim=analyst_hidden_dim,
        window_len=window_len,
        num_blocks=2,
        kernel_size=2,
        dropout=0.0,
    )
    manager = ManagerLayer(
        num_assets=num_assets,
        in_features=in_features,
        hidden_dim_analyst=analyst_hidden_dim,
        hidden_dim_manager=manager_hidden_dim,
        window_len=window_len,
        dropout=0.0,
        gcn_order=2,
        adjacency_matrix=torch.eye(num_assets),
        use_adaptive=True,
    )

    analyst.eval()
    manager.eval()

    x = torch.randn(batch_size, num_assets, window_len, in_features)
    with torch.no_grad():
        h_t, w_intent, analyst_log_prob, logits_intent = analyst(x, deterministic=True)
        w_final, manager_log_prob = manager(
            x,
            h_t,
            w_intent,
            logits_intent,
            deterministic=True,
        )

    assert h_t.shape == (batch_size, num_assets, window_len, analyst_hidden_dim)
    assert w_intent.shape == (batch_size, num_assets + 1)
    assert logits_intent.shape == (batch_size, num_assets + 1)
    assert analyst_log_prob is None

    assert w_final.shape == (batch_size, num_assets + 1)
    assert manager_log_prob is None
    assert torch.allclose(w_intent.sum(dim=1), torch.ones(batch_size), atol=1e-6)
    assert torch.allclose(w_final.sum(dim=1), torch.ones(batch_size), atol=1e-6)
    assert torch.all(w_final >= 0)
