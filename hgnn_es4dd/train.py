from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .data import TorchGraph
from .model import HGNNES4DD


@dataclass
class TrainConfig:
    hidden_dim: int = 128
    num_projection_units: int = 5
    num_layers: int = 3
    dropout: float = 0.2
    lr: float = 0.002
    weight_decay: float = 1e-5
    epochs: int = 300
    patience: int = 20
    device: str = "auto"


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, indices: torch.Tensor) -> Dict[str, float]:
    with torch.no_grad():
        pred = torch.argmax(logits[indices], dim=1).detach().cpu().numpy()
        true = labels[indices].detach().cpu().numpy()
    return {
        "micro_f1": float(f1_score(true, pred, average="micro")),
        "macro_f1": float(f1_score(true, pred, average="macro")),
    }


def evaluate(
    model: HGNNES4DD,
    graph: TorchGraph,
    features: torch.Tensor,
    labels: torch.Tensor,
    indices: torch.Tensor,
    loss_fn: nn.Module,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    with torch.no_grad():
        _, logits = model(graph, features)
        loss = loss_fn(logits[indices], labels[indices])
        metrics = compute_metrics(logits, labels, indices)
    return float(loss.item()), metrics


def train_model(
    graph: TorchGraph,
    features: torch.Tensor,
    labels: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    test_idx: torch.Tensor,
    num_classes: int,
    config: TrainConfig,
) -> Tuple[HGNNES4DD, Dict[str, float]]:
    device = resolve_device(config.device)
    graph = graph.to(device)
    features = features.to(device=device, dtype=torch.float32)
    labels = labels.to(device=device, dtype=torch.long)
    train_idx = train_idx.to(device=device, dtype=torch.long)
    val_idx = val_idx.to(device=device, dtype=torch.long)
    test_idx = test_idx.to(device=device, dtype=torch.long)

    model = HGNNES4DD(
        input_dim=int(features.shape[1]),
        hidden_dim=config.hidden_dim,
        num_classes=num_classes,
        num_relation_types=graph.num_edge_types,
        edge_attr_dim=int(graph.edge_attr.shape[1]),
        num_projection_units=config.num_projection_units,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    best_state = None
    best_val_macro = -np.inf
    best_epoch = 0
    wait = 0
    best_test_metrics: Dict[str, float] = {}

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()
        _, logits = model(graph, features)
        loss = loss_fn(logits[train_idx], labels[train_idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        val_loss, val_metrics = evaluate(model, graph, features, labels, val_idx, loss_fn)
        test_loss, test_metrics = evaluate(model, graph, features, labels, test_idx, loss_fn)

        if val_metrics["macro_f1"] > best_val_macro:
            best_val_macro = val_metrics["macro_f1"]
            best_epoch = epoch
            wait = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_test_metrics = test_metrics.copy()
        else:
            wait += 1

        print(
            f"Epoch {epoch:03d} | loss {loss.item():.4f} | "
            f"val Micro-F1 {val_metrics['micro_f1']:.4f} | val Macro-F1 {val_metrics['macro_f1']:.4f} | "
            f"test Micro-F1 {test_metrics['micro_f1']:.4f} | test Macro-F1 {test_metrics['macro_f1']:.4f}"
        )

        if wait >= config.patience:
            print(f"Early stopping at epoch {epoch}; best epoch: {best_epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    result = {
        "best_epoch": float(best_epoch),
        "best_val_macro_f1": float(best_val_macro),
        "test_micro_f1": float(best_test_metrics.get("micro_f1", 0.0)),
        "test_macro_f1": float(best_test_metrics.get("macro_f1", 0.0)),
    }
    return model, result
