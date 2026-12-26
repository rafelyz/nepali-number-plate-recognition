# Nepali Number Plate Recognition (MLDS Final Project)

Reads the text of a Nepali vehicle number plate from a cropped, front-on photo, e.g. `बा२च ४५६७`.
Four models are compared, and a web page lets you try them side by side (see the last section).

**Data:** the single characters come from the Kaggle dataset of Inspiring Lab (CC BY-NC 4.0). The real plates were cut out by us from the Kaggle vehicle-photo datasets of **ishworsubedii** and **nishapokharel**, and every real plate was labelled by hand by the author, because neither dataset contains the plate text. Details and links: [Data sources and labels](#data-sources-and-labels).

| # | Model | What it reads | Needs the segmenter |
|---|---|---|---|
| 1 | **KNN** (PCA + nearest neighbour) | one character at a time | yes |
| 2 | **SVM** (HOG features) | one character at a time | yes |
| 3 | **CRNN + CTC** (CNN + BiLSTM) | the whole plate | no |
| 4 | **Whole-plate CNN** (10 slot heads) | the whole plate | no |

KNN and SVM are single-character classifiers. They need the plate cut into characters first (`seg_v2.py`, segmenter v4, kept frozen), so one bad cut ruins the plate.
They are very good at characters (97 to 98 % on the validation set) but score low on whole plates.
CRNN and the whole-plate CNN look at the whole plate directly.

```
KNN / SVM:  plate image → segmenter (boxes) → crop each character → classify each crop → join into text
CRNN:       plate image → CNN → BiLSTM → CTC decoding → text
CNN:        plate image → CNN → 10 slot classifiers → text
```

## Notebooks

| Notebook | Contents |
|---|---|
| `01_data_preparation.ipynb` | download, exploration, cleaning, 70 % train / 30 % validation split of the character dataset |
| `02_knn.ipynb` | Model 1: KNN, with per-class precision / recall / F1, confusion matrix, robustness tests, real-plate test |
| `03_svm.ipynb` | Model 2: SVM with HOG features, same evaluation |
| `04_crnn_ctc.ipynb` | Model 3: CRNN + CTC, trained on synthetic plates and fine-tuned on real plates, same evaluation |
| `05_cnn_plate.ipynb` | Model 4: whole-plate CNN with slot heads, same evaluation |
| `06_plate_reader.ipynb` | older notebook: reads the 23 held-out real plates with the first KNN and SVM models (not updated for the final four models) |

## Results

**Single characters** (the 30 % validation split of the character dataset, 7,139 characters, 34 classes):

| Model | Val accuracy | Val macro-F1 |
|---|---|---|
| KNN | 97.3 % | 0.975 |
| SVM (HOG) | 98.3 % | 0.983 |

**Whole plates**, tested on the **164 real plates** that were labelled by hand (5-fold cross-validation for the two models that are fine-tuned on real plates; the folds keep look-alike plates together and are the same for both):

| Model | Whole plates read exactly right | 95 % interval | Character error rate | Character macro-F1 |
|---|---|---|---|---|
| CRNN + CTC | **143 / 164 = 87.2 %** | 81.2 to 91.5 % | 2.7 % | 0.985 |
| Whole-plate CNN | 130 / 164 = 79.3 % | 72.4 to 84.8 % | 4.5 % | 0.960 |
| SVM + segmenter | 31 / 164 = 18.9 % | | 58.6 % | 0.47 |
| KNN + segmenter | 31 / 164 = 18.9 % | 13.6 to 25.6 % | 62.0 % | 0.44 |

On 42,857 synthetic validation plates the CRNN and the CNN are tied (about 91 %).
KNN and SVM were never trained on real plates. Segmentation is their weak point: the segmenter finds the right number of characters on only 75 of the 164 plates, and when it cuts the plate correctly they read about two thirds of the plates right (46 plates cut fully right, 31 of those read right).

**Read these numbers with care.** There is no clean, untouched test set of real plates:
the same 164 plates were used to design the plate generator, to fine-tune the models and to measure them (cross-validated), and 22 plates were removed earlier because the model failed on them.
Run-to-run changes of about 3 to 4 plates are normal. The 87.2 % is a fair estimate for plates like these, not a guarantee for any plate.

## Files

| Where | What |
|---|---|
| `plate_utils.py`, `seg_v2.py` | shared helpers, the 34 classes, preprocessing, the character segmenter (v4) |
| `crnn.py`, `crnn_data.py`, `train_crnn.py`, `finetune_crnn.py` | CRNN model, synthetic data, training, fine-tuning on real plates |
| `cnn_plate.py`, `train_cnn_plate.py`, `finetune_cnn_plate.py` | whole-plate CNN: model, training, fine-tuning |
| `plate_synth.py`, `make_val_large.py`, `make_train_extra.py`, `train_v4.py` | synthetic plates and characters, large synthetic validation set, KNN/SVM training data |
| `finetune_classic.py` | experiment: fine-tuning KNN/SVM on real character crops (no gain) |
| `plate_metrics.py`, `plate_real_eval.py`, `make_cv_report.py` | precision / recall / F1 and confusion matrices, real-plate evaluation, review page |
| `app.py`, `webapp/`, `run_app.sh`, `run_app.bat`, `start_app.command` | the web page |
| `models/` | final models (`crnn.pt`, `cnnplate_ft.pt`, `knn_plate.joblib`, `svm_plate.joblib`), the pre-trained starting points (`crnnv6.pt`, `cnnplate.pt`) and the models used by notebook 06 (`knn.joblib`, `svm.joblib`) |
| `data/real_labeled*/` | the 164 real plates (72 + 62 + 30), cut from the ishworsubedii and nishapokharel Kaggle datasets and labelled by hand by the author, with `labels.csv` |
| `reports/results/`, `reports/figures/` | result files (JSON) and figures made by the notebooks |
| `archive/` | older versions, scripts and results kept for reference; nothing here is needed to run the project |

Label format: rows of a plate are separated by one space, no spaces inside a row, the province line is left out. Letters outside the 34 classes are not allowed.

## Setup (Windows)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name mlds-final --display-name "Python (MLDS Final .venv)"
```

Open a notebook in VS Code and choose the kernel **Python (MLDS Final .venv)**.

The cleaned 70/30 character split (`data/processed/`), the 164 labelled real plates and these models are in the repository: `crnn.pt`, `crnnv6.pt`, `cnnplate.pt`, `cnnplate_ft.pt`, `knn_plate.joblib`, `knn.joblib`.
Some large files are **not** in the repository (GitHub does not accept files over 100 MB). Create them once before you use the notebooks that need them:

| Missing file | Needed by | How to create it |
|---|---|---|
| `models/svm_plate.joblib`, `models/svm.joblib` (371 MB, 126 MB) | `03_svm.ipynb` (section 9), `06_plate_reader.ipynb`, the web page | first run `python make_train_extra.py`, then run notebook 03 from the top (the grid search takes about 25 minutes) |
| `data/processed/train_extra.npz` | `03_svm.ipynb` | `python make_train_extra.py` |
| `data/processed/crnn_trainv6.npz`, `crnn_valv6.npz` (1.3 GB, 26 MB) | `04_crnn_ctc.ipynb` | `python crnn_data.py 100000 v6` |
| `data/processed/crnn_valv6_large.npz` (552 MB) | `04_crnn_ctc.ipynb`, `05_cnn_plate.ipynb` | `python make_val_large.py` |

Notebook 02 (KNN) and the CRNN and CNN predictions need none of these. The web page (`app.py`) needs `svm_plate.joblib`, so create it first.
The synthetic plates are made with fixed random seeds, so they are recreated the same way, but tiny differences between computers are possible.

The raw images are not in the repo. Running notebook 01 downloads them automatically into `data/kaggle_cache/` (no Kaggle account needed).

> **Note:** scikit-learn is pinned to 1.9.1 because Windows Smart App Control blocks a DLL in 1.10.0.

## Dataset

[Nepali Number Plate Characters Dataset](https://www.kaggle.com/datasets/inspiring-lab/nepali-number-plate-characters-dataset)
by Inspiring Lab, licensed **CC BY-NC 4.0** (attribution, non-commercial use only).

## Data sources and labels

| Data | Where it comes from | Licence |
|---|---|---|
| Single characters (train / validation, 34 classes) | Kaggle: [inspiring-lab/nepali-number-plate-characters-dataset](https://www.kaggle.com/datasets/inspiring-lab/nepali-number-plate-characters-dataset) | CC BY-NC 4.0 |
| 83 of the 164 real plates (`plate_*` 21 and `ishwor_*` 62) | cut out by us from the vehicle photos of Kaggle: [ishworsubedii/vehicle-number-plate-datasetnepal](https://www.kaggle.com/datasets/ishworsubedii/vehicle-number-plate-datasetnepal), using the plate boxes that dataset provides | not checked |
| 81 of the 164 real plates (`nisha_*` and `nisha2_*`) | cut out by us from the vehicle photos of Kaggle: [nishapokharel/nepali-vehicles-number-plate-dataset](https://www.kaggle.com/datasets/nishapokharel/nepali-vehicles-number-plate-dataset), found with a plate detector that we trained on the boxes of the first dataset | not checked |
| Synthetic plates | made by us (`plate_synth.py`) from the single characters above | |

**The real plates were labelled personally, by hand, by the author (working alone).** Neither real-plate dataset contains the text of the plates (one has only boxes, the other only photos), so none of the 164 labels was copied from a dataset; every one was typed and checked by the author, one plate at a time:
a draft reading by an early version of our own CRNN was shown on a review page and every plate was checked and corrected by the author; plates that could not be read, or were mislabelled, were dropped (22 of them were removed; they are not part of this repository).
Because the drafts came from our own model, a plate the model already read correctly may have been confirmed as it was; this can make the model look slightly better than it is.

The licences of the two real-plate datasets have **not been checked**. Check them before sharing the plate photos (they are in `data/real_labeled*`) outside the project, and credit the datasets.

## Real plate photos

Notebook 06 reads real plates from `data/plates_real/`, which is not in the repository. To use it, create that folder with your own cropped plate photos and a `labels.csv`:

```
filename,text
plate_001.jpg,बा२च ४५६७
```

## Try the models in a web page

```
pip install -r requirements.txt
python app.py          # then open http://127.0.0.1:8000
```

The page loads the four models (KNN, SVM, whole-plate CNN, CRNN + CTC), lets you drop in a cropped, front-on plate image or pick one of 24 example plates, and shows what each model reads.

- **Choose models:** tick one model for a single-model view, or several to compare them side by side (agreement line, table of readings, errors and times; with a true text the wrong characters are marked red).
- **How each model sees the plate:** KNN and SVM show the segmenter's boxes, each cut-out character, what the model looks at (PCA picture / HOG edges) and its top three choices. The whole-plate CNN shows its 10 slot answers with a heat map per slot. The CRNN shows the characters it wrote, a saliency map of where each one was decided (SmoothGrad, approximate) and the 300-step timeline. The CRNN and the CNN do not draw boxes.

Everything runs on your own computer: nothing is uploaded or saved.

Note for the report: the example plates come from the project's own real plates, and the CRNN and the whole-plate CNN were fine-tuned on those plates, so they read the examples almost perfectly.
For a fair test use a plate image that is not in `data/real_labeled*`; the honest accuracy numbers are the cross-validated ones in notebooks 04 and 05 (CRNN 87.2 %, whole-plate CNN 79.3 %).
