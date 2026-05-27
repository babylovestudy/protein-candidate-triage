"""Graph neural network for protein residue-level interaction graphs.

Constructs a k-NN graph over ESM-2 per-residue embeddings and applies
GNN layers to learn structure-aware residue representations.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


# Try importing torch-geometric; fall back to a lightweight adjacency GNN if not available
try:
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv, global_mean_pool
    _HAS_PYG = True
except ImportError:
    _HAS_PYG = False


class ResidueGraphBuilder:
    """Build a k-NN adjacency from per-residue embeddings."""

    def __init__(self, k: int = 10):
        self.k = k

    def build(self, per_residue_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct edge_index from k-nearest neighbors.

        Args:
            per_residue_emb: (L, D) per-residue embeddings for one sequence.

        Returns:
            edge_index: (2, E) in PyG COO format.
            edge_weight: (E,) optional weights.
        """
        L = per_residue_emb.shape[0]
        if L <= 1:
            return torch.empty((2, 0), dtype=torch.long), torch.empty(0)

        k = min(self.k, L - 1)
        # Cosine similarity matrix
        emb_norm = F.normalize(per_residue_emb, p=2, dim=-1)
        sim = emb_norm @ emb_norm.T  # (L, L)
        # Self-exclude
        sim.fill_diagonal_(-float("inf"))
        _, topk_idx = sim.topk(k, dim=-1)  # (L, k)

        src = torch.arange(L).unsqueeze(1).expand(L, k).reshape(-1)
        dst = topk_idx.reshape(-1)
        edge_index = torch.stack([src, dst], dim=0)
        return edge_index, torch.ones(edge_index.shape[1])


class LightweightGNN(nn.Module):
    """A simple adjacency-based GNN that does NOT require torch-geometric.

    Uses a learnable message-passing on the k-NN graph via dense operations.
    Suitable when torch-geometric is not installed.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        k: int = 10,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]
        self.k = k
        self.graph_builder = ResidueGraphBuilder(k=k)

        self.layers = nn.ModuleList()
        dims = [in_dim] + hidden_dims
        for i in range(len(dims) - 1):
            self.layers.append(
                nn.Sequential(
                    nn.Linear(dims[i] * 2, dims[i + 1]),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            )

        self.final_dim = hidden_dims[-1] if hidden_dims else in_dim

    def forward(self, per_residue_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass for a single protein graph.

        Args:
            per_residue_emb: (L, D) per-residue embeddings.

        Returns:
            pooled: (D',) graph-level representation.
        """
        L = per_residue_emb.shape[0]
        if L <= 1:
            return per_residue_emb.mean(dim=0)

        edge_index, _ = self.graph_builder.build(per_residue_emb)
        if edge_index.numel() == 0:
            return per_residue_emb.mean(dim=0)

        h = per_residue_emb  # (L, D)
        src, dst = edge_index[0], edge_index[1]

        for layer in self.layers:
            neighbor_msg = h[dst]  # (E, D)
            self_msg = h[src]     # (E, D)
            edge_features = torch.cat([self_msg, neighbor_msg], dim=-1)
            edge_out = layer(edge_features)  # (E, D')

            # Aggregate back to nodes (mean aggregation)
            h_new = torch.zeros(L, edge_out.shape[1], device=h.device)
            h_new = h_new.index_add(0, src, edge_out)
            degree = torch.bincount(src, minlength=L).clamp(min=1).float()
            h = h_new / degree.unsqueeze(-1)

        return h.mean(dim=0)

    def batch_forward(self, per_residue_list: list[torch.Tensor]) -> torch.Tensor:
        """Process a batch of variable-length per-residue embeddings.

        Args:
            per_residue_list: list of (L_i, D) tensors.

        Returns:
            pooled: (B, D') batch of graph-level representations.
        """
        pooled = torch.stack([self.forward(emb) for emb in per_residue_list])
        return pooled


class PyGGNN(nn.Module):
    """GNN using torch-geometric layers (GAT/GCN/SAGE).

    Only usable when torch-geometric is installed.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int] | None = None,
        layer_type: str = "gat",
        heads: int = 4,
        dropout: float = 0.2,
        k: int = 10,
    ):
        super().__init__()
        if not _HAS_PYG:
            raise ImportError("torch-geometric is required for PyGGNN")
        if hidden_dims is None:
            hidden_dims = [256, 128]
        self.k = k
        self.graph_builder = ResidueGraphBuilder(k=k)

        self.convs = nn.ModuleList()
        dims = [in_dim] + hidden_dims
        conv_cls = {"gcn": GCNConv, "gat": GATConv, "sage": SAGEConv}[layer_type]
        for i in range(len(dims) - 1):
            if layer_type == "gat":
                self.convs.append(conv_cls(dims[i], dims[i + 1] // heads, heads=heads, dropout=dropout))
            else:
                self.convs.append(conv_cls(dims[i], dims[i + 1], dropout=dropout))

        self.final_dim = hidden_dims[-1] if hidden_dims else in_dim

    def forward(self, per_residue_emb: torch.Tensor) -> torch.Tensor:
        L = per_residue_emb.shape[0]
        if L <= 1:
            return per_residue_emb.mean(dim=0)
        edge_index, edge_weight = self.graph_builder.build(per_residue_emb)
        if edge_index.numel() == 0:
            return per_residue_emb.mean(dim=0)

        h = per_residue_emb
        for conv in self.convs:
            h = conv(h, edge_index).relu()
        return global_mean_pool(h, batch=torch.zeros(L, dtype=torch.long, device=h.device))


class ProteinGNN(nn.Module):
    """Frontend for protein GNN — selects backend automatically."""

    def __init__(
        self,
        in_dim: int = 320,
        hidden_dims: list[int] | None = None,
        layer_type: str = "gat",
        heads: int = 4,
        dropout: float = 0.2,
        k: int = 10,
    ):
        super().__init__()
        if _HAS_PYG:
            self.gnn = PyGGNN(in_dim, hidden_dims, layer_type, heads, dropout, k)
        else:
            self.gnn = LightweightGNN(in_dim, hidden_dims, dropout, k)
        self._output_dim = self.gnn.final_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, per_residue_emb: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
        """Process single or batch of per-residue embeddings."""
        if isinstance(per_residue_emb, list):
            if _HAS_PYG:
                raise ValueError("PyG batch mode: use per-protein forward")
            return self.gnn.batch_forward(per_residue_emb)
        return self.gnn(per_residue_emb)
