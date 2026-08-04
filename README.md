# DATASCI 281 Final Project: Cell-Type Classification in H&E Histology

This repository implements a reproducible, rubric-aligned comparison of simple,
handcrafted, and pretrained image features for PhenoCell patch classification.
Each valid 16 x 16 region in a 224 x 224 H&E tile is assigned the majority
semantic label and classified into Background or one of 14 biological cell types.

## Rubric coverage

- **Simple features:** HOG; RGB/H&E color statistics; local binary patterns.
- **Complex feature:** frozen ImageNet ResNet-18 embeddings.
- **Additional advanced model:** Phikon-v2 contextual pathology tokens plus a
  class-balanced residual MLP probe.
- **Classifiers:** multinomial logistic regression and linear hinge-loss SVM.
- **Model selection:** hyperparameters and class weighting selected only on the
  validation split; the test split is used only for final evaluation.
- **Analysis:** feature illustrations, class/feature variation, PCA, t-SNE,
  per-class metrics, confusion matrices, training time, and inference time.

## Dataset

PhenoCell is the PathoCellBench colorectal H&E subset with 14 biological cell
categories plus Background. Access is gated on Hugging Face.

1. Accept the terms at <https://huggingface.co/datasets/Kainmueller-Lab/PathoCell>.
2. Authenticate with `hf auth login`.
3. Run `python download_phenocell.py`.

The download is approximately 3.15 GB and is intentionally ignored by Git.

## Environment

Python 3.10-3.12 is supported. Create an isolated environment and install:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For GPU execution, install the CUDA build of PyTorch appropriate for the local
system before running the embedding commands.

## Complete run order

```powershell
python run_project.py features
python run_project.py embed --encoder resnet18
python run_project.py experiments
python run_project.py visualize
python run_project.py report
```

Executed advanced pathology models:

```powershell
python run_project.py phikon-grids --batch-size 4
python run_project.py experiments --include-phikon
python run_project.py deep-variants --epochs 30 --batch-size 32
python run_project.py cache-phikon-pixels --batch-size 32
python run_project.py finetune-phikon --head multiscale_pyramid --epochs 3 --batch-size 4
python run_project.py finetune-phikon --head spatial_cnn --epochs 3 --batch-size 4
python -m src.deep_reporting
python run_project.py visualize --include-phikon
python run_project.py report
```

`Phikon-v2` is a roughly 300M-parameter ViT-L/16 model. A CUDA-enabled PyTorch
environment is strongly recommended. Its 196 contextual patch tokens align
exactly with the project's 14 x 14 grid.

## Executed deep-model results

The frozen Phikon-v2 multi-scale pyramid is the selected model: validation/test
biological macro-F1 `0.241/0.249`, compared with `0.166` for ResNet-18
logistic regression. The Phikon token MLP reached `0.238`, the 2D transformer
`0.236`, and the spatial CNN `0.232`. Unfreezing the final Phikon block did
not help (`0.243` with the multi-scale head and `0.240` with the spatial CNN).
All values use the identical rubric subset and validation-only epoch selection.

## Experimental design

The main fair comparison uses one deterministic stratified subset:

- Up to 3,000 training observations per class
- Up to 750 validation observations per class
- Up to 750 test observations per class

Rare categories retain every available example. The validation split has only
3 NK-cell patches and the test split has only 5, so these estimates are highly
uncertain and are discussed explicitly in the report.

The same row indices are used for every representation. Logistic regression
searches `C = {0.01, 0.1, 1, 10}` and class weighting on/off. The scalable
linear SVM uses hinge loss optimized by SGD, with the same inverse-regularization
search and class weighting comparison. The best configuration is refit on the
complete training subset before one final test evaluation.

## Outputs

- `data/processed/patch_dataset.npz`: canonical 66-feature table and row metadata
- `data/processed/rubric_subset.npz`: shared comparison rows
- `results/model_summary.csv`: required linear-classifier comparison`n- `results/deep_model_summary.csv`: consolidated ResNet/Phikon architecture results`n- `results/phikon_spatial/`: histories, predictions, per-class tables, and checkpoints
- `results/validation_search.csv`: complete validation-only search history
- `results/per_class__*.csv`: category-level precision, recall, F1, and support
- `figures/`: feature illustrations, variation, PCA/t-SNE, confusion matrices
- `models/`: fitted classical estimators
- `report/final_project_report.docx` and `.pdf`: final written report

## Reproducibility and leakage controls

- Train, validation, and test groups come from the dataset-provided sample split.
- Padding is detected from the image and removed before classification.
- Invalid padding patches do not contribute to spatial-neighborhood features.
- Semantic masks are used only to derive supervised labels.
- Ground-truth instance-mask features are not used by the classifiers.
- Model selection uses biological macro-F1 on validation data, excluding
  Background; the test split is never used to choose hyperparameters.
- Random seeds are fixed to 281.

## Tests

```powershell
python -m pytest -q tests -p no:cacheprovider
```

## Team contributions

Repository history currently attributes the core preprocessing, model pipeline,
and deep comparisons to Anthony Mendoza; the exploratory/HOG notebooks to
`jhouser220`; and ROC analysis to Hubert Jaegy. The team should verify and expand
this section in the final report before submission.
