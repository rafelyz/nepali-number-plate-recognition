# Nepali Number Plate Recognition (MLDS Final Project)

Reads every Devanagari digit and letter from a Nepali vehicle number plate, e.g. `बा२च ४५६७`.

```
plate image → grayscale → find characters → split into rows → crop each to 32×32
            → character model predicts each crop → plate text
```

Four character classifiers are compared: **KNN**, **SVM (HOG)**, **Random Forest (HOG)** and a **CNN**.

## Notebooks

| Notebook | Contents | Status |
|---|---|---|
| `01_data_preparation.ipynb` | download, exploration, cleaning, 70 % train / 30 % validation split | done |
| `02_knn.ipynb` | Model 1: K-Nearest Neighbours | done |
| `03_svm.ipynb` | Model 2: SVM with HOG features | to do |
| `04_random_forest.ipynb` | Model 3: Random Forest with HOG features | to do |
| `05_cnn.ipynb` | Model 4: Convolutional Neural Network | to do |
| `06_plate_reader.ipynb` | reads whole plates with every trained model and compares them | done (KNN) |

Shared code (preprocessing and plate reading) is in `plate_utils.py`.

## Setup (Windows)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name mlds-final --display-name "Python (MLDS Final .venv)"
```

Open a notebook in VS Code and choose the kernel **Python (MLDS Final .venv)**.

`data/processed/` (the cleaned 70/30 split) and `models/` are included, so notebooks 02 and later run straight away.
The raw images are not in the repo. Running notebook 01 downloads them automatically into `data/kaggle_cache/` (no Kaggle account needed).

> **Note:** scikit-learn is pinned to 1.9.1 because Windows Smart App Control blocks a DLL in 1.10.0.

## Results so far

| Model | Val accuracy | Val macro-F1 | Accuracy, characters shifted 2 px | Whole-plate accuracy (test plates) |
|---|---|---|---|---|
| KNN | 97.3 % | 0.975 | 72.2 % | 24.0 % |

## Real plate photos

Put cropped plate photos in `data/plates_real/` with a `labels.csv`:

```
filename,text
plate_001.jpg,बा२च ४५६७
```

Rows of the plate are separated by one space. Then run `06_plate_reader.ipynb`.

## Dataset

[Nepali Number Plate Characters Dataset](https://www.kaggle.com/datasets/inspiring-lab/nepali-number-plate-characters-dataset)
by Inspiring Lab, licensed **CC BY-NC 4.0** (attribution, non-commercial use only).
