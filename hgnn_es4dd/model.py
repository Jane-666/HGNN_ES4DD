from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import TorchGraph


class GatedEdgeSemanticFusion(nn.Module):
    """Fuse projection-specific edge semantic representations with learned gates."""

    def __init__(self, hidden_dim: int, num_projection_units: int, dropout: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_projection_units = num_projection_units
        fusion_input_dim = hidden_dim * num_projection_units
        self.gate = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_projection_units),
        )
        self.transform = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, edge_semantics: torch.Tensor) -> torch.Tensor:
        # edge_semantics: [num_edges, K, hidden_dim]
        flat = edge_semantics.flatten(start_dim=1)
        weights = torch.softmax(self.gate(flat), dim=-1)  # [num_edges, K]
        gated = torch.sum(weights.unsqueeze(-1) * edge_semantics, dim=1)
        transformed = self.transform(flat)
        return self.dropout(gated + transformed)


class TorchSAGEConvPool(nn.Module):
    """DGL-free GraphSAGE layer with pool aggregation."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.pool_proj = nn.Linear(hidden_dim, hidden_dim)
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.neigh_proj = nn.Linear(hidden_dim, hidden_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in (self.pool_proj, self.self_proj, self.neigh_proj):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, graph: TorchGraph, node_repr: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        src = graph.src.to(node_repr.device)
        dst = graph.dst.to(node_repr.device)
        num_nodes = node_repr.shape[0]

        pooled_source = F.relu(self.pool_proj(node_repr))
        messages = pooled_source[src] * edge_weight.to(node_repr.device, node_repr.dtype).unsqueeze(-1)

        aggregated = torch.full(
            (num_nodes, messages.shape[1]),
            -torch.inf,
            dtype=messages.dtype,
            device=messages.device,
        )
        aggregated.scatter_reduce_(0, dst.unsqueeze(-1).expand_as(messages), messages, reduce="amax", include_self=True)
        aggregated = torch.where(torch.isinf(aggregated), torch.zeros_like(aggregated), aggregated)
        return self.self_proj(node_repr) + self.neigh_proj(aggregated)


class HGNNES4DD(nn.Module):
    """Heterogeneous Graph Neural Network with Edge Semantics for Disease Diagnosis.

    The model uses relation attributes and relation type embeddings to encode
    edge semantics, applies gated fusion over multiple projection units, and
    uses the resulting semantic edge weights during GraphSAGE-style message
    passing.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_relation_types: int,
        edge_attr_dim: int,
        num_projection_units: int = 5,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_projection_units = num_projection_units
        self.num_layers = num_layers

        self.node_proj = nn.Linear(input_dim, hidden_dim)
        self.relation_embedding = nn.Embedding(num_relation_types, hidden_dim)
        self.edge_attr_encoder = nn.Sequential(
            nn.Linear(edge_attr_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_attr_gate = nn.Parameter(torch.tensor(-2.0))

        self.edge_projection_units = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=True) for _ in range(num_projection_units)]
        )
        self.projection_bias = nn.Parameter(torch.zeros(num_projection_units, hidden_dim))
        self.edge_fusion = GatedEdgeSemanticFusion(hidden_dim, num_projection_units, dropout)

        self.convs = nn.ModuleList([TorchSAGEConvPool(hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_classes))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.node_proj.weight)
        nn.init.zeros_(self.node_proj.bias)
        nn.init.normal_(self.relation_embedding.weight, mean=0.0, std=0.1)
        for module in self.edge_projection_units:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def compute_semantic_edge_weights(self, graph: TorchGraph) -> torch.Tensor:
        edge_type = graph.edge_type.to(self.relation_embedding.weight.device)
        edge_attr = graph.edge_attr.to(self.relation_embedding.weight.device, dtype=self.relation_embedding.weight.dtype)

        type_semantic = self.relation_embedding(edge_type)
        attr_semantic = self.edge_attr_encoder(edge_attr)
        base_edge_semantic = type_semantic + torch.sigmoid(self.edge_attr_gate) * attr_semantic

        projected = []
        for k, projection in enumerate(self.edge_projection_units):
            projected.append(projection(base_edge_semantic) + self.projection_bias[k])
        projected = torch.stack(projected, dim=1)  # [num_edges, K, hidden_dim]
        fused = self.edge_fusion(projected)
        return torch.sigmoid(torch.norm(fused, p=2, dim=1))

    def forward(self, graph: TorchGraph, node_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        graph = graph.to(node_features.device)
        initial = self.node_proj(node_features.float())
        edge_weight = self.compute_semantic_edge_weights(graph)

        hidden = initial
        for conv, norm in zip(self.convs, self.norms):
            hidden = conv(graph, hidden, edge_weight)
            hidden = self.dropout(F.elu(norm(hidden)))

        patient_repr = F.normalize(hidden + initial, p=2, dim=1)
        logits = self.classifier(patient_repr)
        return patient_repr, logits
