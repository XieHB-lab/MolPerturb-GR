# MolPerturb-GR

MolPerturb-GR predicts drug-induced transcriptional perturbations from a molecular SMILES string and a pre-treatment gene expression profile.

This repository is a modular Python organization of the reference notebook
`Structure_Gated_SMILES_20261024 (residual0.7).ipynb`. The model architecture,
three-stage optimization, loss terms, validation metric used for Stage 3 model
selection, and plain `state_dict` checkpoint format are retained from that
notebook. The companion reproduction notebook is included under `notebooks/`.

## Repository structure

```text
MolPerturb-GR/
├── src/molperturb_gr/
│   ├── config.py       # Reference hyperparameters and paths
│   ├── encoder.py      # SMILES tokenizer and pretrained encoder
│   ├── dataset.py      # PairDataset and pairs_fold*.pkl parsing
│   ├── model.py        # Backbone, experts, gene-wise gates, residual model
│   ├── losses.py       # Smooth L1, cosine, Top-50/Top-20 and anchor losses
│   ├── metrics.py      # Δ PCC, Recall, Direction, Δ RMSE, Gpost metrics
│   ├── training.py     # Three-stage training for one fold
│   ├── pipeline.py     # Five-fold CV, global model and external validation
│   ├── inference.py    # CSV inference
│   └── utils.py        # Seeds and device selection
├── scripts/
│   ├── train.py        # Training command
│   └── predict.py      # Prediction command
├── notebooks/          # Original training and reproduction notebooks
├── requirements.txt
├── pyproject.toml
├── main.py
└── run.py
```

## Installation

Python 3.9 or newer is recommended.

```bash
pip install -r requirements.txt
pip install -e .
```

## Training data layout

The reference training workflow expects the following files under the data root:

```text
DATA_ROOT/
├── pairs_fold0.pkl
├── pairs_fold1.pkl
├── pairs_fold2.pkl
├── pairs_fold3.pkl
├── pairs_fold4.pkl
├── molecules.csv
├── encoder_pretrain_contrastive.pt
└── validation/
    ├── molecules.csv              # used if root/molecules.csv is absent
    ├── BT20-expression-pre.csv
    ├── BT20-expression-post.csv
    └── ...
```

The `pairs_fold*.pkl` files must contain `train_pairs` and `val_pairs`. Each
pair record must provide `Molecule_id`, `G_pre`, and `Δ`. The molecule mapping
CSV must contain an ID column and a SMILES column. Gene columns must follow
the same 977-gene order used to train the model.

The pretrained encoder checkpoint is a required input. It must contain
`vocab`, `vocab_size`, and `encoder_state`. This repository does not claim to
retrain the contrastive pretraining stage; the supplied reference notebook
loads an already pretrained encoder.

## Train

```bash
python scripts/train.py --root /path/to/DATA_ROOT
```

Optional flags:

```bash
python scripts/train.py --root /path/to/DATA_ROOT --no-global
python scripts/train.py --root /path/to/DATA_ROOT --no-external
```

The default configuration follows the reference notebook: seed 42, batch size
128, Stage 1/2/3 epoch limits of 15/15/25, patience 7, hidden dimension 256,
SMILES embedding dimension 2048, and residual scale 0.7.

Stage 3 checkpoint selection uses **All-gene Δ PCC**, as in the reference
notebook. The additional global model is trained on all available pairs and
its reported metrics are in-sample; they must not be interpreted as independent
validation results.

## Predict

Input CSV must contain one `SMILES` column and the 977 gene expression columns
in exactly the same order used during training.

```bash
python scripts/predict.py \
  --input example/query_molecules.csv \
  --encoder /path/to/encoder_pretrain_contrastive.pt \
  --checkpoint /path/to/best_GatedResidual_fold0.pt \
  --output-prefix results/query
```

Outputs:

- `results/query_predicted_delta.csv`
- `results/query_predicted_gpost.csv`

A single fold checkpoint produces a single-model prediction. For ensemble
prediction, use all five fold checkpoints and average their predicted Δ
profiles; the external-validation pipeline in `pipeline.py` implements this
five-fold averaging procedure.

## Checkpoint compatibility

The fold and global checkpoints are saved as plain PyTorch `state_dict`
objects. The model must be instantiated with the matching pretrained encoder
vocabulary and architecture before loading them.

## Important release notes

- The included notebooks are the source of truth for the current implementation.
- No training data, pretrained encoder weights, or trained model weights are
  bundled. Their redistribution and licensing must be checked separately.
- The modular scripts have passed Python syntax compilation. Before public
  release, run an end-to-end reproduction on the original data and compare
  fold metrics and checkpoint predictions against the reference notebook.
- The reference notebook's global-model evaluation is in-sample.
