import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

from hgnn_es4dd import TrainConfig, load_graph_from_directory, load_split_indices, train_model


def parse_args():
    parser = argparse.ArgumentParser(description="Run HGNN-ES4DD on processed MIMIC graph files.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing node.dat, link.dat, labels.npy, and split .pt files.")
    parser.add_argument("--num-patients", type=int, required=True)
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--ratio", type=str, default="0.8")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-projection-units", type=int, default=5)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--add-self-loops", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    graph, features, labels = load_graph_from_directory(
        data_dir=data_dir,
        num_patients=args.num_patients,
        add_self_loops=args.add_self_loops,
    )
    train_idx, val_idx, test_idx = load_split_indices(data_dir, ratio=args.ratio)
    config = TrainConfig(
        hidden_dim=args.hidden_dim,
        num_projection_units=args.num_projection_units,
        num_layers=args.num_layers,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        device=args.device,
    )
    _, result = train_model(
        graph=graph,
        features=features,
        labels=labels,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        num_classes=args.num_classes,
        config=config,
    )
    print("Final result:", result)


if __name__ == "__main__":
    main()
