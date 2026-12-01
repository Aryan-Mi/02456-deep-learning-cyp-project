# 02456 Deep Learning - Project 3 (CYP Inhibition 🧬)

This repository is based on the [starter code](https://github.com/khelverskovp/dtu-cyp-project) on the DTU Deep Learning project **Predicting CYP Inhibition with Molecular Foundation Models**, and contains results & experiments of fine-tuning pre-trained models to achieve better predictions, results and transferred learning.

## Group 46
1. Anya Helle Pritzl (S245208)
2. Aryan Mirzazadeh (S204489)
3. Katrzyna Rogalska (S263142)
4. Anna Olivia DeCarle McFall (S184307)

## Initial Setup

The data comes from:

- [OpenADMET CYP Inhibition Blind Challenge](https://huggingface.co/spaces/openadmet/cyp-challenge)
- [Hugginface Dataset](https://huggingface.co/datasets/openadmet/cyp-challenge-train-test)

The repo gave a simple, working fine-tuning setup to build on:

- **Atom-JEPA**: code for loading the pretrained Atom-JEPA model and fine-tuning it with a simple readout head.
- **Four baselines** to compare against: an MLP on Morgan fingerprints, on RDKit descriptors, and on both, plus LightGBM on both.
- **A simple fine-tuning protocol**: fixed train/validation/test splits, one training loop for all models, and the challenge metrics.

Your job is to extend and change it to complete the tasks in the project description.

Along the way you can submit your test predictions to the [project leaderboard](https://khelverskovp.github.io/dtu-cyp-leaderboard/) to see how you rank.

## What is in the repo

| Path                             | What it does                                                                                                   |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `prepare_data.py`                | Downloads the two datasets, generates 3D conformers and splits each into 70/15/15 train/val/test               |
| `finetune.py`                    | Trains one model, picks the best epoch on validation, then evaluates on test                                   |
| `models/atom_jepa.py`            | Atom-JEPA encoder + readout head                                                                               |
| `models/baselines.py`            | Morgan / RDKit features + readout head                                                                         |
| `models/chemeleon.py`            | CheMeleon graph encoder + shared readout head                                                                  |
| `models/gbm.py`                  | LightGBM on Morgan + RDKit features                                                                            |
| `models/readouts.py`             | Readout heads (linear, MLP). **Add your own here**                                                             |
| `conf/`                          | [Hydra](https://hydra.cc) configs: `config.yaml` (shared), `model/` (one per model), `readout/` (one per head) |
| `prepare_data.sh`, `finetune.sh` | Script for fetching the prepared data provided by the starter code                                             |
| `finetune[_uv].sh`               | DTU HPC job scripts (the uv one was the one used throughout this project. The original is kept for reference)  |

## Setup

Install dependepcie:

```bash
uv sync
```

Fetch (reproducicble) data

```bash
uv run python -u prepare_data.py --out data --workers 1 --seed 42
```

Fetching the pretrained CheMeleon encoder checkpoint:

```bash
uv run python fetch_chemeleon.py
```

This saves the pretrained weights in the checkpoints folder which is gitignored.
And that script is copied from their docs at: [Initializing CheMeleon](https://chemprop.readthedocs.io/en/latest/chemeleon_foundation_finetuning.html)

## Run on DTU HPC

**1. Prepare the data (once).** This writes `data/regression/` and `data/classification/` (each with `train.csv`, `val.csv`, `test.csv`) and takes a few minutes. Open a terminal and run:

```bash
bsub < prepare_data.sh
```

**2. Fine-tune.** Pick the model and task with `-env` (default: Atom-JEPA, regression):

```bash
bsub < finetune_uv.sh
bsub -env "MODEL=morgan_mlp, TASK=classification" < finetune_uv.sh
bsub -env "MODEL=atom_jepa, OVERRIDES=readout=linear train.epochs=10" < finetune_uv.sh
```

`MODEL` is `atom_jepa`, `morgan_mlp`, `rdkit_mlp`, `morgan_rdkit_mlp`, `morgan_rdkit_lgbm` or `chemeleon`. `TASK` is `regression` or `classification`. `OVERRIDES` takes any Hydra settings, separated by spaces. Check jobs with `bjobs`.

## Tasks and results

There are two separate datasets from the [challenge data](https://huggingface.co/datasets/openadmet/cyp-challenge-train-test), one per task:

- **Regression** (`cyp-challenge-TRAIN_inhibition.csv`): pIC50 for CYP1A2, CYP2C9, CYP2D6 and CYP3A4. Leaderboard score: MA-ST-RAE, the soft-threshold relative absolute error averaged over the four enzymes (lower is better).
- **Classification** (`cyp-challenge-TRAIN_TDI.csv`): time-dependent inhibition (TDI) for CYP2D6 and CYP3A4. Leaderboard score: MCC, averaged over the two enzymes (higher is better).

Many molecules appear in both datasets; they are always in the same split for both tasks, so you can safely combine the tasks. Missing labels are ignored in the loss. Each run is saved in `runs/<task>/<model>/<experiment>/<timestamp>/` with the validation history, the best checkpoint, `test_metrics.json` and `test_predictions.csv`. Use the same splits for every model, choose settings on validation, and use the test split only for the final comparison.

## Models and readouts

| `model=`            | Input                                                    | Default readout |
| ------------------- | -------------------------------------------------------- | --------------- |
| `atom_jepa`         | 3D conformer → pretrained Atom-JEPA encoder (fine-tuned) | `mlp`           |
| `morgan_mlp`        | Morgan count fingerprint                                 | `mlp`           |
| `rdkit_mlp`         | 200 normalized RDKit descriptors                         | `mlp`           |
| `morgan_rdkit_mlp`  | Both, concatenated                                       | `mlp`           |
| `morgan_rdkit_lgbm` | Both, concatenated                                       | none (LightGBM) |
| `chemeleon`         | SMILES → 2D graph → pretrained CheMeleon encoder         | `mlp`           |

The MLP baselines follow those in the [Atom-JEPA repository](https://github.com/khelverskovp/atom-jepa). Any readout works with any neural model, e.g. `model=atom_jepa readout=linear`. `morgan_rdkit_lgbm` is a gradient-boosted tree baseline outside the epoch loop: one LightGBM model per enzyme, with early stopping on validation.

> **Extending the code is the core of the project.** Below is how to add your own readout head and your own model.

## Notes

- Two molecules (`OCNT-0453746`, `OCNT-0453782`) are excluded because their SMILES have impossible stereochemistry, so no 3D conformer exists. Both only have a negative CYP3A4 TDI label.
- Atom-JEPA runs in fp32 by default, because V100 GPUs do not support bf16 natively. On L40s or A100s, `model.precision=bf16` is faster.
