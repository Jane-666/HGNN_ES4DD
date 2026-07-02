import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hgnn_es4dd import TrainConfig, load_graph_from_directory, load_split_indices, train_model


def main():
    data_dir = ROOT / "example_data" / "synthetic_mini"
    graph, features, labels = load_graph_from_directory(data_dir=data_dir, num_patients=60)
    train_idx, val_idx, test_idx = load_split_indices(data_dir, ratio="0.8")

    config = TrainConfig(
        hidden_dim=32,
        num_projection_units=3,
        num_layers=1,
        dropout=0.2,
        lr=0.002,
        weight_decay=1e-5,
        epochs=3,
        patience=2,
        device="auto",
    )
    _, result = train_model(
        graph=graph,
        features=features,
        labels=labels,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        num_classes=6,
        config=config,
    )
    print("Synthetic file demo result:", result)


if __name__ == "__main__":
    main()
