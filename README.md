# HGNN-ES4DD

Implementation for the manuscript:

**HGNN-ES4DD: A Heterogeneous Graph Neural Network with Edge Semantics for Disease Diagnosis**

HGNN-ES4DD constructs a Patient--Drug--Procedure medical heterogeneous graph and models Patient--clinical item interaction edges using relation attributes, relation-aware edge semantic encoding, gated edge semantic fusion, and graph message passing with semantic edge weights.

## Main components

- Patient--Drug--Procedure medical heterogeneous graph construction
- Relation attribute construction from graph structure and relation statistics
- Relation-aware edge semantic encoding
- Gated fusion over multiple edge semantic projection units
- GraphSAGE-style message passing with semantic edge weights
- Patient node disease classification

This repository contains a direct supervised implementation of HGNN-ES4DD aligned with the manuscript.

## Data availability

This repository does not include raw MIMIC-III or MIMIC-IV data, patient-level derived data, or processed clinical graph files.

MIMIC-III and MIMIC-IV can be accessed through PhysioNet after completing the required certification and meeting the corresponding data use requirements. Users should prepare processed graph files locally and place them under a private data directory.

The expected processed-data format is compatible with the project scripts:

```text
data/<dataset>/
├── node.dat
├── link.dat
├── labels.npy
├── train_dataset_0.8.pt
├── val_dataset_0.8.pt
└── test_dataset_0.8.pt
```

`node.dat` stores node features, `link.dat` stores directed graph edges and relation types, `labels.npy` stores Patient node disease labels, and the three `.pt` files store train/validation/test Patient indices.

## Included synthetic verification data

A small synthetic Patient--Drug--Procedure graph is included under:

```text
example_data/synthetic_mini/
```

This synthetic dataset is randomly generated and is not derived from MIMIC-III or MIMIC-IV. It is provided only to verify that the public pipeline can load graph files, construct relation attributes, compute semantic edge weights, train the model, and report Micro-F1/Macro-F1 end to end. It must not be used for reporting manuscript results.

## Environment

The experiments in the manuscript were conducted with the following main environment:

```text
Python 3.10
PyTorch 2.7.1
CUDA 12.8
scikit-learn
numpy
```

A minimal installation can be prepared with:

```bash
pip install -r requirements.txt
```

## Run the in-memory synthetic demo

This demo creates a synthetic graph in memory and checks that the model can train.

```bash
python scripts/run_demo.py
```

## Run the file-based synthetic verification

This command loads the included synthetic files from `example_data/synthetic_mini/` and verifies the same data-loading path used for processed MIMIC-style graph files.

```bash
python scripts/run_synthetic_files.py
```

A successful run prints epoch logs and a final result dictionary containing `best_epoch`, `best_val_macro_f1`, `test_micro_f1`, and `test_macro_f1`.

## Run on processed MIMIC-style data

After preparing the processed files locally, run:

```bash
python scripts/run_mimic.py \
  --data-dir data/mydata3 \
  --num-patients 8467 \
  --num-classes 6 \
  --ratio 0.8
```

For a MIMIC-IV-style processed graph:

```bash
python scripts/run_mimic.py \
  --data-dir data/mydata4 \
  --num-patients 9000 \
  --num-classes 6 \
  --ratio 0.8
```

## Notes

- The repository does not redistribute MIMIC data or patient-level processed files.
- The included synthetic data are only for software verification and are not used for reporting manuscript results.
- Default hyperparameters follow the manuscript: hidden dimension 128, 5 edge semantic projection units, 3 graph message passing layers, dropout 0.2, learning rate 0.002, and weight decay 1e-5.

## Citation

If you use this code, please cite the paper after publication.
