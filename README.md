# GLiTR: A Lightweight Model for Longitudinal Visual Question Answering on Glioma MRI

A lightweight model that answers questions about tumor change from the **whole MRI series** of a glioma patient, with **no tumor
segmentation as input**.

## Overview

After treatment, glioma patients receive MRI scans every few months. Given all scans of a patient and a question about one tumor
component (necrosis, enhancing tumor, edema), GLiTR answers whether the component **decreased, stayed stable, increased or fluctuated**
over the series (trend question), or whether it decreased, stayed stable or increased from the first to the last scan (net-change
question).

### Key Features

- **Whole series at real scan times**: every scan of a patient is read, placed at its acquisition time; one scan pair cannot show a
  component that rises and then falls.
- **No tumor segmentation as input**: crops are centered on the skull-stripped brain; no mask is read at training or inference.
- **Small trained part**: frozen BrainIAC (brain MRI) and BioBERT (text) encoders; only 2.3M parameters are trained.
- **Adjustable labels**: the labels come from one threshold pair per component (`glitr/labels.py`); set your own thresholds, rebuild the
  labels and retrain.

## Architecture

<p align="center"><img src="assets/model.png" width="95%"></p>

The image encoder (frozen BrainIAC) reads each scan separately. The features of its four MRI modalities (T1c, T1, T2, FLAIR) are
multiplied by learned weights, one set for each tumor component. The text encoder (frozen BioBERT) turns the question into one vector,
the same for every scan, and a sinusoidal time encoding turns each scan time (in weeks) into a vector. Each scan becomes one token
that fuses its visual features, their change since the previous scan, the question vector and its time encoding. A small transformer
relates the tokens of the whole series. Five fixed-size summaries of its output (mean, standard deviation, attention pool, net change
and monotonicity) feed two decision heads. The change head reads the mean and the standard deviation and decides whether the component
changed (if not: Stable). If it did, the direction head reads the other three summaries and the mean and chooses Decrease, Increase or
Fluctuating.

## Installation

```bash
git clone https://github.com/harsh-c-16/GLiTR-Longitudinal-VQA-on-Glioma-MRI.git
cd GLiTR-Longitudinal-VQA-on-Glioma-MRI
conda create -n glitr python=3.10
conda activate glitr
pip install -r requirements.txt
```

Frozen weights: download `BrainIAC.ckpt` from its authors ([BrainIAC](https://github.com/AIM-KannLab/BrainIAC)); it is licensed for
non-commercial academic research only and is not included here. BioBERT (`dmis-lab/biobert-v1.1`) and the two ResNet-18 encoders of the
encoder ablation are downloaded on first use.

## Dataset Preparation

Download the two public datasets (LUMIERE: CC0; MU-Glioma-Post: CC BY 4.0):

| Dataset | Source | Files used |
|---|---|---|
| LUMIERE | [figshare](https://doi.org/10.6084/m9.figshare.c.5904905.v1) | `Imaging/Patient-xxx/week-xxx/HD-GLIO-AUTO-segmentation/registered/`: `{CT1,T1,T2,FLAIR}_r2s_bet_reg.nii.gz`, `segmentation.nii.gz` |
| MU-Glioma-Post | [TCIA](https://doi.org/10.7937/7K9K-3C83) | `PatientID_xxxx/Timepoint_n/`: `*_brain_{t1c,t1n,t2w,t2f}.nii.gz`, `*_tumorMask.nii.gz` |

A scan is used only if all four modalities and the segmentation file are present. `preprocess.py` only checks that the segmentation file
exists and never opens it, so the model gets no segmentation.

Everything else is already in `configs/`:

| File | Content |
|---|---|
| `gt_lumiere.csv`, `gt_mu.csv` | Labels of the six questions: -1 Decrease, 0 Stable, 1 Increase, 2 Fluctuating. `tumor` is the enhancing tumor |
| `lumiere_volumes.csv` | Voxel counts behind the LUMIERE labels (599 scans, 91 patients), copied from `DeepBraTumIA-segmentation/atlas/segmentation/measured_volumes_in_mm3.json` of each scan (1 mm voxels, so mm³ = voxels) |
| `folds_lumiere.csv`, `folds_mu.csv` | Patient-level cross-validation folds |
| `mu_timepoint_days.csv` | Day of each MU scan, counted from the diagnosis |
| `hp.json` | Tuned hyperparameters of GLiTR for each test fold |
| `hp_resnet18.json`, `hp_medicalnet.json`, `hp_mean_pool.json` | The same for each replaced encoder and for mean pooling, each tuned on its own features |
| `hp_lr_20.json`, `hp_lr_100.json` | GLiTR with only the learning rate tuned, for at most 20 and 100 epochs |

## Usage

The commands are for LUMIERE. For MU, replace `lumiere` by `mu`; every `glitr.preprocess mu` call also needs
`--root MU-Glioma-Post --days configs/mu_timepoint_days.csv`.

```bash
# 1. Labels (already in configs/; run this only to check them or after changing the thresholds in glitr/labels.py)
python -m glitr.labels lumiere --volumes configs/lumiere_volumes.csv --out configs/gt_lumiere.csv
python -m glitr.labels mu --root MU-Glioma-Post --out configs/gt_mu.csv

# 2. Frozen features from raw MRI (GPU recommended)
python -m glitr.preprocess lumiere --root Lumiere_dataset/Imaging --brainiac BrainIAC.ckpt --out feats/lumiere
python -m glitr.preprocess mu --root MU-Glioma-Post --days configs/mu_timepoint_days.csv --brainiac BrainIAC.ckpt --out feats/mu

# 3. GLiTR: five folds, five seeds (42 to 46), hyperparameters of configs/hp.json
bash scripts/run_seeds.sh lumiere feats/lumiere runs

# 4. Ablations: inputs (same hyperparameters as GLiTR), then the image encoder (own hyperparameters)
NAME=no_images ARGS="--ablation no_images" bash scripts/run_seeds.sh lumiere feats/lumiere runs
NAME=no_order  ARGS="--ablation no_order"  bash scripts/run_seeds.sh lumiere feats/lumiere runs
for e in resnet18 medicalnet; do
  python -m glitr.preprocess lumiere --root Lumiere_dataset/Imaging --encoder $e --out feats_$e/lumiere
  NAME=$e HP_FILE=configs/hp_$e.json bash scripts/run_seeds.sh lumiere feats_$e/lumiere runs
done

# 5. Mean of all BrainIAC patch vectors instead of the first one
python -m glitr.preprocess lumiere --root Lumiere_dataset/Imaging --brainiac BrainIAC.ckpt --encoder brainiac_mean --out feats_mean/lumiere
NAME=mean_pool HP_FILE=configs/hp_mean_pool.json bash scripts/run_seeds.sh lumiere feats_mean/lumiere runs

# 6. GLiTR with the smaller tuning budget of the compared methods (learning rate only), for at most 20 and 100 epochs
NAME=lr_20  HP_FILE=configs/hp_lr_20.json  ARGS="--epochs 20 --patience 5 --eval-every 1"   bash scripts/run_seeds.sh lumiere feats/lumiere runs
NAME=lr_100 HP_FILE=configs/hp_lr_100.json ARGS="--epochs 100 --patience 25 --eval-every 1" bash scripts/run_seeds.sh lumiere feats/lumiere runs

# 7. Image-free baseline (CatBoost on the component, the question type, the number of scans and their time span)
python scripts/image_free.py lumiere feats/lumiere runs

# 8. Results: mean +- SD over the seeds, then paired comparisons with GLiTR; each bootstrap call is one Holm family
python scripts/summarize.py runs
python scripts/bootstrap.py runs --runs no_images no_order resnet18 medicalnet --out runs/report_ablations
python scripts/bootstrap.py runs --runs lr_20 lr_100 --pairs lr_100:lr_20 --out runs/report_tuning

# 9. Optional: repeat the tuning inside each fold's training and validation patients (30 Optuna trials, or the learning rate only)
bash scripts/tune.sh lumiere feats/lumiere hp_new.json runs_tune --tune-trials 30
bash scripts/tune.sh lumiere feats/lumiere hp_lr_20_new.json runs_tune_lr_20 --tune-lr --epochs 20 --patience 5 --eval-every 1

# 10. Optional: save the trained layers of one seed (five files, 9 MB each), then score them on their test folds without training
SEEDS=42 ARGS="--save-models" bash scripts/run_seeds.sh lumiere feats/lumiere runs_saved
SEEDS=42 ARGS="--models runs_saved/lumiere/full/s42" bash scripts/run_seeds.sh lumiere feats/lumiere runs_scored
```

- `--ablation no_images` sets every image feature to zero (question, number of scans and scan times remain). `--ablation no_order` shuffles
  the scans of a patient and sets the times to zero.
- `--tune-lr` tries 3e-5, 1e-4 and 3e-4 on one training/validation split of each fold (seed 42). If the best rate is at an edge of the
  grid, the next rate beyond it (a factor of 3) is added, at most twice. The best validation HM-F1 decides, then macro-F1. Dropout (0.30),
  weight decay (0.01) and focal gamma (2) are fixed.
- `bootstrap.py` prints unadjusted 95% intervals from 4,000 patient resamples, two-sided p-values and Holm-adjusted p-values. `*` marks an
  adjusted p below 0.05.
- Finished folds are not run again. Each run folder stores its settings, and a run with other settings in the same folder stops with an
  error. After changing the labels or the features, use a new output folder.
- The seed fixes the initialization, the sampling and the training/validation split. Predictions repeat exactly only if the features and
  the training both use the same GPU type as before. On another GPU type, the HM-F1 of one seed can move by a few hundredths, and a
  repeated tuning can choose other values.

## Repository Structure

```
GLiTR-Longitudinal-VQA-on-Glioma-MRI/
├── glitr/
│   ├── preprocess.py      # 1  raw MRI to frozen image features
│   ├── data.py            # 2  samples, folds, class-balanced batches
│   ├── model.py           # 3  architecture and loss
│   ├── train.py           # 4  training, tuning, cross-validation
│   ├── evaluate.py        # 5  HM-F1, macro-F1, AUROC
│   └── labels.py          # 6  label rule
├── scripts/
│   ├── run_seeds.sh       # 7  one method, five seeds
│   ├── tune.sh            # 8  tuning of the five folds
│   ├── image_free.py      # 9  image-free baseline
│   ├── summarize.py       # 10 mean and SD of every run
│   └── bootstrap.py       # 11 paired comparisons
├── configs/               # labels, folds, scan days, hyperparameters
├── assets/model.png
├── requirements.txt
└── LICENSE
```

## License

- **Code:** [MIT](LICENSE), for research and commercial use.
- **`configs/`:** the LUMIERE files come from LUMIERE (CC0). The MU files come from MU-Glioma-Post (CC BY 4.0), so cite that dataset when
  you use them.
- **BrainIAC weights:** not included. Their license allows non-commercial academic research only, and this limit also applies when you run
  GLiTR with BrainIAC features.

This is research code, not a clinical tool.

## Acknowledgments

- [BrainIAC](https://github.com/AIM-KannLab/BrainIAC) brain-MRI foundation model (Tak et al., 2026)
- [BioBERT](https://huggingface.co/dmis-lab/biobert-v1.1) biomedical language model (Lee et al., 2020)
- [3D ResNet-18](https://docs.pytorch.org/vision/stable/models/video_resnet.html) pre-trained on Kinetics-400 (Tran et al., 2018) and [MedicalNet](https://github.com/Tencent/MedicalNet) (Chen et al., 2019), encoder ablation
- [LUMIERE](https://doi.org/10.6084/m9.figshare.c.5904905.v1) dataset (Suter et al., 2022)
- [MU-Glioma-Post](https://doi.org/10.7937/7K9K-3C83) dataset, The Cancer Imaging Archive (Yaseen et al., 2025)
- [MONAI](https://github.com/Project-MONAI/MONAI), [Hugging Face Transformers](https://github.com/huggingface/transformers), [Optuna](https://optuna.org) and [CatBoost](https://github.com/catboost/catboost) libraries
