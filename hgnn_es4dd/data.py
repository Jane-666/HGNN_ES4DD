from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset


@dataclass
class TorchGraph:
    """Minimal directed graph container used by HGNN-ES4DD."""

    src: torch.Tensor
    dst: torch.Tensor
    edge_type: torch.Tensor
    edge_attr: torch.Tensor
    num_nodes: int

    def to(self, device: torch.device | str) -> "TorchGraph":
        device = torch.device(device)
        return TorchGraph(
            src=self.src.to(device=device, dtype=torch.long),
            dst=self.dst.to(device=device, dtype=torch.long),
            edge_type=self.edge_type.to(device=device, dtype=torch.long),
            edge_attr=self.edge_attr.to(device=device, dtype=torch.float32),
            num_nodes=self.num_nodes,
        )

    @property
    def num_edges(self) -> int:
        return int(self.src.numel())

    @property
    def num_edge_types(self) -> int:
        if self.edge_type.numel() == 0:
            return 1
        return int(self.edge_type.max().item()) + 1


def _torch_load(path: Path):
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def load_node_features(path: str | Path) -> torch.Tensor:
    """Load node features from a tab-separated node.dat file.

    Expected format: node_id \t node_type \t ... \t comma-separated-features
    The function uses the last column as the feature field, which keeps it
    compatible with the original project files.
    """

    features = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            features.append([float(x) for x in parts[-1].split(",")])
    if not features:
        raise ValueError(f"No node features were loaded from {path}.")
    return torch.tensor(features, dtype=torch.float32)


def load_labels(path: str | Path) -> torch.Tensor:
    path = Path(path)
    if path.suffix == ".npy":
        labels = np.load(path)
        return torch.as_tensor(labels, dtype=torch.long)

    values = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if not parts:
                continue
            values.append(int(float(parts[-1])))
    if not values:
        raise ValueError(f"No labels were loaded from {path}.")
    return torch.tensor(values, dtype=torch.long)


def _extract_indices(obj) -> torch.Tensor:
    if isinstance(obj, TensorDataset):
        return obj.tensors[0].long()
    if isinstance(obj, torch.Tensor):
        return obj.long()
    if isinstance(obj, (list, tuple)):
        if len(obj) == 1 and isinstance(obj[0], torch.Tensor):
            return obj[0].long()
        return torch.tensor(obj, dtype=torch.long)
    raise TypeError(f"Unsupported split object type: {type(obj)}")


def load_split_indices(data_dir: str | Path, ratio: str = "0.8") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data_dir = Path(data_dir)
    train = _extract_indices(_torch_load(data_dir / f"train_dataset_{ratio}.pt"))
    val = _extract_indices(_torch_load(data_dir / f"val_dataset_{ratio}.pt"))
    test = _extract_indices(_torch_load(data_dir / f"test_dataset_{ratio}.pt"))
    return train, val, test


def load_edges(path: str | Path) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    src_list, dst_list, type_list, weight_list = [], [], [], []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            src_list.append(int(parts[0]))
            dst_list.append(int(parts[1]))
            type_list.append(int(float(parts[2])))
            weight_list.append(float(parts[3]) if len(parts) >= 4 else 1.0)
    if not src_list:
        raise ValueError(f"No edges were loaded from {path}.")
    return (
        torch.tensor(src_list, dtype=torch.long),
        torch.tensor(dst_list, dtype=torch.long),
        torch.tensor(type_list, dtype=torch.long),
        torch.tensor(weight_list, dtype=torch.float32),
    )


def _safe_log_norm(values: torch.Tensor) -> torch.Tensor:
    values = torch.log1p(values.float())
    return values / values.max().clamp(min=1.0)


def build_relation_attributes(
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_type: torch.Tensor,
    raw_weight: torch.Tensor,
    num_nodes: int,
    num_patients: int,
) -> torch.Tensor:
    """Construct relation attributes used by HGNN-ES4DD.

    Attributes include edge type one-hot encoding, source/target total degree,
    source/target relation-specific degree, clinical item inverse frequency,
    and structural weight.
    """

    src = src.long()
    dst = dst.long()
    edge_type = edge_type.long()
    raw_weight = raw_weight.float()
    num_edges = int(src.numel())
    num_edge_types = int(edge_type.max().item()) + 1 if num_edges else 1
    device = src.device

    type_onehot = torch.zeros(num_edges, num_edge_types, dtype=torch.float32, device=device)
    type_onehot[torch.arange(num_edges, device=device), edge_type.clamp(min=0, max=num_edge_types - 1)] = 1.0

    ones = torch.ones(num_edges, dtype=torch.float32, device=device)
    out_deg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    in_deg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    out_deg.index_add_(0, src, ones)
    in_deg.index_add_(0, dst, ones)
    total_deg = out_deg + in_deg

    src_total_deg = _safe_log_norm(total_deg[src]).unsqueeze(1)
    dst_total_deg = _safe_log_norm(total_deg[dst]).unsqueeze(1)

    src_rel_degree = torch.zeros(num_edges, dtype=torch.float32, device=device)
    dst_rel_degree = torch.zeros(num_edges, dtype=torch.float32, device=device)
    for rel in range(num_edge_types):
        mask = edge_type == rel
        if not bool(mask.any()):
            continue
        rel_src_deg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        rel_dst_deg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        rel_ones = torch.ones(int(mask.sum().item()), dtype=torch.float32, device=device)
        rel_src_deg.index_add_(0, src[mask], rel_ones)
        rel_dst_deg.index_add_(0, dst[mask], rel_ones)
        src_rel_degree[mask] = rel_src_deg[src[mask]]
        dst_rel_degree[mask] = rel_dst_deg[dst[mask]]
    src_rel_degree = _safe_log_norm(src_rel_degree).unsqueeze(1)
    dst_rel_degree = _safe_log_norm(dst_rel_degree).unsqueeze(1)

    src_is_patient = src < num_patients
    dst_is_patient = dst < num_patients
    src_is_item = ~src_is_patient
    dst_is_item = ~dst_is_patient
    patient_item_edge = (src_is_patient & dst_is_item) | (src_is_item & dst_is_patient)
    item_node = torch.where(dst_is_item, dst, torch.where(src_is_item, src, torch.zeros_like(src)))

    item_df = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    if bool(patient_item_edge.any()):
        item_df.index_add_(
            0,
            item_node[patient_item_edge],
            torch.ones(int(patient_item_edge.sum().item()), dtype=torch.float32, device=device),
        )
    item_idf_all = torch.log((float(num_patients) + 1.0) / (item_df + 1.0)) + 1.0
    item_idf = item_idf_all[item_node]
    item_idf = item_idf / item_idf.max().clamp(min=1.0)
    item_idf = torch.where(patient_item_edge, item_idf, torch.zeros_like(item_idf)).unsqueeze(1)

    structural_weight = 1.0 / torch.sqrt(total_deg[src].clamp(min=1.0) * total_deg[dst].clamp(min=1.0))
    structural_weight = (structural_weight / structural_weight.max().clamp(min=1.0)).unsqueeze(1)

    raw_weight_norm = raw_weight.to(device=device)
    raw_weight_norm = raw_weight_norm / raw_weight_norm.abs().max().clamp(min=1.0)
    raw_weight_norm = raw_weight_norm.unsqueeze(1)

    return torch.cat(
        [
            type_onehot,
            src_total_deg,
            dst_total_deg,
            src_rel_degree,
            dst_rel_degree,
            item_idf,
            structural_weight,
            raw_weight_norm,
        ],
        dim=1,
    )


def load_graph_from_directory(
    data_dir: str | Path,
    num_nodes: Optional[int] = None,
    num_patients: Optional[int] = None,
    add_self_loops: bool = False,
) -> Tuple[TorchGraph, torch.Tensor, torch.Tensor]:
    data_dir = Path(data_dir)
    features = load_node_features(data_dir / "node.dat")
    if num_nodes is None:
        num_nodes = int(features.shape[0])
    if num_patients is None:
        raise ValueError("num_patients must be provided for relation attribute construction.")

    src, dst, edge_type, raw_weight = load_edges(data_dir / "link.dat")
    if add_self_loops:
        self_nodes = torch.arange(num_nodes, dtype=torch.long)
        loop_type = int(edge_type.max().item()) + 1 if edge_type.numel() else 0
        src = torch.cat([src, self_nodes], dim=0)
        dst = torch.cat([dst, self_nodes], dim=0)
        edge_type = torch.cat([edge_type, torch.full_like(self_nodes, loop_type)], dim=0)
        raw_weight = torch.cat([raw_weight, torch.ones(num_nodes, dtype=torch.float32)], dim=0)

    edge_attr = build_relation_attributes(src, dst, edge_type, raw_weight, num_nodes, num_patients)
    graph = TorchGraph(src=src, dst=dst, edge_type=edge_type, edge_attr=edge_attr, num_nodes=num_nodes)

    label_path = data_dir / "labels.npy"
    if not label_path.exists():
        label_path = data_dir / "label.dat"
    labels = load_labels(label_path)
    return graph, features, labels


def create_synthetic_dataset(
    num_patients: int = 120,
    num_drugs: int = 30,
    num_procedures: int = 20,
    num_classes: int = 6,
    feature_dim: int = 32,
    seed: int = 0,
) -> Tuple[TorchGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a small synthetic graph for checking that the pipeline runs.

    This demo data is not derived from MIMIC and is not intended for reporting
    experimental results.
    """

    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    num_nodes = num_patients + num_drugs + num_procedures
    labels = torch.arange(num_patients, dtype=torch.long) % num_classes
    labels = labels[torch.randperm(num_patients, generator=generator)]

    class_centers = torch.randn(num_classes, feature_dim, generator=generator) * 0.8
    features = torch.randn(num_nodes, feature_dim, generator=generator) * 0.2
    features[:num_patients] += class_centers[labels]
    features[num_patients:] += torch.randn(num_drugs + num_procedures, feature_dim, generator=generator) * 0.3

    src, dst, etype, weight = [], [], [], []
    drug_offset = num_patients
    proc_offset = num_patients + num_drugs
    for p in range(num_patients):
        cls = int(labels[p].item())
        drug_pool = np.arange(drug_offset, drug_offset + num_drugs)
        proc_pool = np.arange(proc_offset, proc_offset + num_procedures)
        chosen_drugs = rng.choice(drug_pool, size=4, replace=False)
        chosen_procs = rng.choice(proc_pool, size=3, replace=False)
        # Add weak class-dependent preference.
        chosen_drugs[0] = drug_offset + (cls % num_drugs)
        chosen_procs[0] = proc_offset + (cls % num_procedures)
        for d in chosen_drugs:
            src.extend([p, int(d)])
            dst.extend([int(d), p])
            etype.extend([0, 1])
            weight.extend([1.0, 1.0])
        for q in chosen_procs:
            src.extend([p, int(q)])
            dst.extend([int(q), p])
            etype.extend([2, 3])
            weight.extend([1.0, 1.0])

    src_t = torch.tensor(src, dtype=torch.long)
    dst_t = torch.tensor(dst, dtype=torch.long)
    etype_t = torch.tensor(etype, dtype=torch.long)
    weight_t = torch.tensor(weight, dtype=torch.float32)
    edge_attr = build_relation_attributes(src_t, dst_t, etype_t, weight_t, num_nodes, num_patients)
    graph = TorchGraph(src_t, dst_t, etype_t, edge_attr, num_nodes)

    perm = torch.randperm(num_patients, generator=generator)
    n_train = int(num_patients * 0.8)
    n_val = int(num_patients * 0.1)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    return graph, features, labels, train_idx, val_idx, test_idx
