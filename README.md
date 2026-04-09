# Embryo Stage Classification (DLMI Assignment)

This project trains and evaluates deep learning models for multi-class embryo development stage classification from frame-level embryo images.

## Project Objective

Build a robust image classifier for ordered embryo stages using transfer learning and an ordinal-aware loss.

## Folder Structure

- `src.ipynb`: main end-to-end notebook (data preparation, training, evaluation, plots).
- `logs/`: saved run logs for selected models.
  - `inception.txt`
  - `vgg16.txt`
  - `vgg19.txt`

## Pipeline Summary

The notebook includes:

- Building a frame-level dataframe from annotation CSVs.
- Group-safe train/validation split by video (`GroupShuffleSplit`) to reduce leakage.
- Separate transform pipelines for standard models (224x224) and Inception (299x299).
- Transfer learning models:
  - MobileNetV2
  - InceptionV3
  - VGG16
  - VGG19
- Custom `OrdinalEMDLoss`:
  - Cross-Entropy term
  - Earth Mover's Distance term on class CDFs
- Training loop with checkpointing (`*_last.pth`, `*_best.pth`).
- Evaluation using:
  - training curves
  - validation accuracy comparison
  - confusion matrices
  - classification reports

## Classes

The notebook uses the following embryo stage labels:

`tPB2, tPNa, tPNf, t2, t3, t4, t5, t6, t7, t8, t9+, tM, tSB, tB, tEB, tHB`

## Setup

1. Create and activate a Python environment.
2. Install dependencies used in the notebook:
   - torch
   - torchvision
   - torchaudio
   - pandas
   - numpy
   - pillow
   - scikit-learn
   - matplotlib
   - tqdm
   - torchinfo

Example:

```bash
pip install torch torchvision torchaudio pandas numpy pillow scikit-learn matplotlib tqdm torchinfo
```

## Data Configuration

The notebook currently uses Kaggle-style absolute paths. Update these variables in `src.ipynb` before running locally:

- `BASE`
- `FRAME_DIR`
- `ANNOT_DIR`
- optional cached files such as prefix map / master dataframe paths

## How To Run

1. Open `src.ipynb`.
2. Run cells top to bottom.
3. Train selected models (or load checkpoints if already available).
4. Review plots and classification metrics generated in later cells.

## Outputs

Typical outputs include:

- Model checkpoints in a checkpoint folder (best and last states).
- Saved figures such as:
  - `training_curves.png`
  - `accuracy_comparison.png`
  - `confusion_matrices.png`
- Console classification reports for each model.

## Notes

- Reproducibility can still vary across hardware and software versions even with fixed seeds.
- Since classes are ordinal in time/progression, the EMD component helps penalize distant stage errors more than near-stage errors.
