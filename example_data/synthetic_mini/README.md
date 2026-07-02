# Synthetic mini dataset

This directory contains a small synthetic Patient--Drug--Procedure graph for verifying that the public HGNN-ES4DD pipeline runs end-to-end. It is randomly generated and is not derived from MIMIC-III or MIMIC-IV. Do not use it for reporting manuscript results.

Files:
- node.dat: synthetic node features
- link.dat: synthetic directed Patient--Drug and Patient--Procedure edges
- labels.npy: synthetic labels for Patient nodes
- train_dataset_0.8.pt / val_dataset_0.8.pt / test_dataset_0.8.pt: 8:1:1 split indices
