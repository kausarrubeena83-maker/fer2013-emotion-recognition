# Comparative Analysis of Deep Learning Models for Facial Emotion Recognition on FER-2013

Code, saved predictions and result tables for the paper
**"Comparative Analysis of Deep Learning Models for Facial Emotion Recognition on FER-2013: Effects of Class-Imbalance Handling and GAN-Based Augmentation"**
by Rubeena Kausar, Department of Computer Science & IT, Superior University, Lahore, Pakistan (rubeenakausar2006@gmail.com).

## What is in this repository
| Path | Content |
|---|---|
| `notebooks/01_main_experiments.ipynb` | Google Colab notebook: FER-2013 split, five models (Simple CNN, ResNet50, EfficientNet-B0, MobileNetV2, ViT-B/16), class weights, conditional-GAN augmentation, Grad-CAM |
| `notebooks/02_raf_db_and_multiple_seeds.ipynb` | RAF-DB cross-dataset test of the saved models and repeated runs with new random seeds |
| `results/tables/` | Result tables (`results.json`, per-class F1, class distribution) and the statistics (`stats.json`: bootstrap CIs, McNemar tests) |
| `results/preds/` | Test-set predictions (`y` = true labels, `p` = predicted labels) of all nine runs (seed 42) |
| `results/figures/` | Selected figures from the paper |

## How to reproduce
1. Open `01_main_experiments.ipynb` in Google Colab with a T4 GPU and run all cells (it asks for your Kaggle `kaggle.json`). Results are saved to Google Drive (`fer_project`).
2. Open `02_raf_db_and_multiple_seeds.ipynb` and run it after the first notebook.
3. Fixed settings: stratified 85/15 train/validation split of the FER-2013 training partition with seed 42; official test partition (7,178 images) used once per run; checkpoint chosen by best validation macro F1.

## Data
The FER-2013 dataset is not included. Download it from Kaggle (`msambare/fer2013`). RAF-DB must be requested from its authors.

## Main results (seed 42, FER-2013 test set)
| Model | Accuracy (%) | Macro F1 (%) |
|---|---|---|
| Simple CNN | 65.13 | 59.53 |
| ResNet50 | 69.09 | 67.85 |
| EfficientNet-B0 | 68.35 | 67.12 |
| MobileNetV2 | 67.89 | 66.21 |
| ViT-B/16 | 70.21 | 68.27 |

All results are from single training runs; see the paper for confidence intervals, McNemar tests and limitations.

## License
MIT (see `LICENSE`). The FER-2013 and RAF-DB datasets have their own terms.
