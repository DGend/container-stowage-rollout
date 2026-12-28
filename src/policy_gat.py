# PWW-DISCLOSURE: public
"""GAT feature extractor for MaskablePPO on the container stowage env (paper B).

The env emits a flat observation `[6 container feats | 4 feats per bay × n_bays]`.
This extractor reshapes it into per-bay nodes, broadcasts the current-container
features onto every node, runs a small dense GATv2 over the bays (fully connected
+ self-loops), mean-pools, and concatenates the container features. It lets the
GAT vs. MLP (set/flat) comparison run under identical PPO training.

Dense GATv2 (no torch_geometric dependency) — same design as the paper-A ablation.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class DenseGATv2(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, leaky=0.2):
        super().__init__()
        self.h, self.d = heads, out_dim
        self.Wl = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.Wr = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.a = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.a)
        self.act = nn.LeakyReLU(leaky)

    def forward(self, H):                       # H: [B, N, in]
        b, n, _ = H.shape
        wl = self.Wl(H).view(b, n, self.h, self.d)
        wr = self.Wr(H).view(b, n, self.h, self.d)
        s = self.act(wl.unsqueeze(2) + wr.unsqueeze(1))       # [B,N,N,H,D]
        e = torch.einsum("bijhd,hd->bijh", s, self.a)         # [B,N,N,H]
        alpha = torch.softmax(e, dim=2)
        out = torch.einsum("bijh,bjhd->bihd", alpha, wr)      # [B,N,H,D]
        return out.reshape(b, n, self.h * self.d)


class GATExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, n_bays: int, bay_feat: int = 5,
                 cont_feat: int = 6, hid: int = 16, heads: int = 4, layers: int = 2,
                 features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        self.n_bays, self.bf, self.cf = n_bays, bay_feat, cont_feat
        node_in = bay_feat + cont_feat
        self.in_proj = nn.Linear(node_in, hid * heads)
        d = hid * heads
        self.gats = nn.ModuleList([DenseGATv2(d, hid, heads) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(d + cont_feat, features_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        cont = obs[:, :self.cf]                                    # [B, cf]
        bays = obs[:, self.cf:].reshape(b, self.n_bays, self.bf)   # [B, N, bf]
        nodes = torch.cat([bays, cont.unsqueeze(1).expand(-1, self.n_bays, -1)], -1)
        h = torch.relu(self.in_proj(nodes))
        for gat in self.gats:
            h = torch.relu(gat(h)) + h
        pooled = h.mean(dim=1)                                     # [B, d]
        return self.head(torch.cat([pooled, cont], dim=-1))
