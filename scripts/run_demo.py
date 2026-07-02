import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hgnn_es4dd import TrainConfig, create_synthetic_dataset, train_model


def main():
    graph, features, labels, train_idx, val_idx, test_idx = create_synthetic_dataset(num_patients=60, num_drugs=15, num_procedures=10, feature_dim=16, seed=0)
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
    print("Demo result:", result)


if __name__ == "__main__":
    main()
