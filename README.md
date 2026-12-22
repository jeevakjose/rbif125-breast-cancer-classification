# RBIF 125: Breast tumor classification

## Scientific objective
Primary question: do nuclear shape and texture measurements improve malignant-versus-benign classification beyond nuclear size measurements alone?

The **Wisconsin** analysis compares logistic regression and random forest with nine size features versus all 30 features. The **BreaKHis** analysis is a supplementary comparison of extracted color/texture features versus a simple CNN on the same images. These are independent datasets, specimen types, and cohorts: **do not rank models by comparing scores across datasets**.

## Files
- `notebooks/wisconsin.ipynb`: main analysis, with original saved outputs.
- `notebooks/breakhis.ipynb`: supplementary analysis, with original saved outputs.
- `scripts/run_wisconsin.py` and `scripts/run_breakhis.py`: runnable exports of the notebook code.
- `figures/wisconsin/` and `figures/breakhis/`: figures recovered from notebook outputs.
- `results/*_recorded_outputs.txt`: recorded notebook text outputs, not a new execution.
- `environment.yml`: pinned portable environment specification.

## Data sources
- [Wisconsin Diagnostic / UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). Loaded using scikit-learn: 569 samples (357 benign, 212 malignant), 30 features; malignant is recoded to 1.
- [BreaKHis / UFPR](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/). The script downloads the approximately 4.27 GB archive and extracts only 40× PNG images. It retains 1,961 distinct images after removing 34 exact duplicates from 1,995 images; 81 patient identifiers. See the source's current usage terms and cite the original authors. Raw images and the archive are not included here.

## Installation
Install Conda or Mamba, then run from this repository directory:

```bash
conda env create -f environment.yml
conda activate rbif125-breast-cancer
```

The pinned environment is a portable target and has **not been installation-tested in this review**. Original BreaKHis outputs report Python 3.13.18, PyTorch 2.14.1+cu130, scikit-learn 1.6.1, scikit-image 0.25.2, and a Tesla T4. The portable file uses Python 3.11 and PyTorch 2.6.0; it is not an exact reconstruction of that Colab GPU environment. GPU support depends on the host driver and PyTorch build. Seeds do not guarantee identical GPU results across environments. Full original environment inventories were not supplied.

## Running
Run the main analysis:

```bash
python scripts/run_wisconsin.py
```

Run the supplementary image analysis (allow several GB of disk space and time for download/training; a compatible GPU is helpful but not required):

```bash
python scripts/run_breakhis.py
```

Default generated paths are `outputs/wisconsin/` and `outputs/breakhis/`. They include data, model files, result CSVs, and figures. Paths can be overridden:

```bash
WDBC_DIR=/your/path/wisconsin python scripts/run_wisconsin.py
BREAKHIS_DIR=/your/path/breakhis python scripts/run_breakhis.py
```

Alternatively, start `jupyter lab` and run the chosen notebook from top to bottom. In Colab, upload each notebook and run its cells in order; select a GPU for BreaKHis. Files are temporary in Colab until downloaded. Do not rerun training just to regenerate already-saved results. The scripts perform complete reruns including training and test evaluation; repeated reruns must not be used to tune against test scores.

## Evaluation design
Wisconsin: fixed seed 42; stratified 455/114 train/test split; identical five-fold stratified training CV splits for all four configurations; scaling inside logistic regression pipelines; F1-based grid selection. The test threshold is 0.5. A paired class-stratified sample bootstrap (5,000 repetitions) estimates F1 differences.

BreaKHis: image readability, dimensions, label consistency and decoded-pixel hashes checked; duplicates removed before stratified patient splitting. Training: 1,174 images/48 patients; validation: 396/16; test: 391/17. Traditional models use 28 color/texture features; all models use the same patient partitions and 128×128 images. CNN: three convolutional blocks (16/32/64 channels), dropout 0.3, 23,714 parameters, Adam 0.001, batch size 32, weighted cross-entropy, training-only flips. Best validation F1 checkpoint: epoch 8; early stopping after epoch 13; original training time 324.8 seconds. Paired class-stratified patient bootstrap uses 5,000 resamples. This is an image-level F1 statistic with patient-level resampling, not patient-level diagnostic F1.

## Recorded findings
| Dataset | Model | Feature group | Test accuracy | Malignant F1 | ROC-AUC |
|---|---|---|---:|---:|---:|
| Wisconsin | Logistic regression | Size | 0.9561 | 0.9383 | 0.9934 |
| Wisconsin | Logistic regression | Expanded | 0.9912 | 0.9880 | 0.9977 |
| Wisconsin | Random forest | Size | 0.9474 | 0.9250 | 0.9878 |
| Wisconsin | Random forest | Expanded | 0.9649 | 0.9500 | 0.9970 |
| BreaKHis | Logistic regression | Color/texture | 0.7212 | 0.8015 | 0.7615 |
| BreaKHis | Random forest | Color/texture | 0.7954 | 0.8592 | 0.8146 |
| BreaKHis | CNN | Pixels | 0.8721 | 0.9126 | 0.8607 |

Wisconsin expanded-minus-size F1 intervals include zero: logistic regression +0.0497 [−0.0011, 0.1162]; random forest +0.0250 [−0.0389, 0.0912]. Thus the observed gains are suggestive, not conclusive.

BreaKHis CNN-minus-baseline intervals exclude zero: logistic regression +0.1111 [0.0333, 0.1947]; random forest +0.0534 [0.0086, 0.1152]. These conditional intervals do not capture retraining or alternative-split variation; no external clinical validation was performed. Average precision is used for the precision–recall summary, not trapezoidal PR-AUC.

## Limitations and validation status
Small cohorts, correlated nuclear features, class imbalance, stain/acquisition differences, image resizing, and single-split evaluation limit generalization. Wisconsin has no patient-group metadata in this loader. Predictions are exploratory research outputs, not clinical diagnostic tools.

Repository preparation checked Python syntax for every code cell and exported script, confirmed saved notebooks contain no error outputs, and recovered six figure images. Full model training and the new environment installation were not repeated during packaging. Original notebook outputs were preserved; no training outcomes were fabricated. Raw predictions/models produced in Colab are not embedded in this ZIP; the code regenerates them. Add your downloaded result CSVs if desired.

## References
Wolberg et al. Breast Cancer Wisconsin (Diagnostic), UCI. https://doi.org/10.24432/C5DW2B

Spanhol et al. (2016). A Dataset for Breast Cancer Histopathological Image Classification. IEEE TBME 63(7):1455–1462. https://doi.org/10.1109/TBME.2015.2496264
