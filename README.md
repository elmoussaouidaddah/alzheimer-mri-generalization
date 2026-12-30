# Cross-Cohort Generalization of 3D Deep Learning Models for Alzheimer's Disease Classification from T1-Weighted MRI

This repository contains scripts for preparing T1-weighted MRI data, training
AD-versus-cognitively-normal (CN) classifiers on ADNI, and evaluating the
trained models on held-out ADNI subjects and external OASIS and NACC cohorts.
It includes a compact 3D ResNet, a MedicalNet 3D ResNet-18 option, preprocessing
pipelines, a PCA/logistic-regression baseline, and aggregate evaluation tools.

The scripts expect local data and write derived data and results to `DATA/` and
`ALZHEIMER_RESEARCH/`. Those directories and generated data files are excluded
from Git. Do not commit source data, subject-ID maps, individual predictions,
or model weights.

## Requirements and installation

### Tested environment

- Ubuntu 24.04.5 LTS
- Python 3.12.3
- PyTorch 2.8.0+cu128 (CUDA 12.8)
- NVIDIA RTX PRO 4000 Blackwell
- NVIDIA driver 595.112.07

This records the reported environment; it does not mean that every training
run was performed on this GPU.

[`requirements.txt`](requirements.txt) pins the direct dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The v2 preprocessing pipeline also needs HD-BET, which is installed separately
(its version is not pinned here):

```bash
python -m pip install hd-bet nnunetv2
```

HD-BET downloads its weights on first use. The runs in this project used the
`release_2.0.0` weights.

`preprocess_v2.py` defaults to HD-BET on CUDA; use `--device cpu` if running
without CUDA. The commands below assume they are run from the repository root.

## Dataset access

Obtain each dataset through its official source and follow its current
registration, application, and data-use terms:

- **ADNI:** [ADNI data access](https://adni.loni.usc.edu/data-samples/adni-data/#AccessData)
  (access through the Image and Data Archive, IDA).
- **NACC:** [NACC data request process](https://www.naccdata.org/data-request-process/).
- **OASIS-1:** [OASIS-1 dataset page](https://sites.wustl.edu/oasisbrains/home/oasis-1/)
  and [OASIS access request](https://sites.wustl.edu/oasisbrains/home/access/).

The preparation script expects files under `DATA/raw_zips/`:

- ADNI: a collection CSV matching `ADNI1_Complete*.csv` and a ZIP containing
  the selected `.nii` images, under `DATA/raw_zips/ADNI/`. The CSV must contain
  `Image Data ID`, `Subject`, `Group`, `Visit`, and `Description`. The script
  reads the first matching collection CSV and ZIP in alphabetical order, so
  keep only one of each in this folder.
- OASIS: an OASIS cross-sectional CSV and the `*disc*.tar.gz` image archives,
  under `DATA/raw_zips/oasis/`. The CSV filename must match
  `oasis_cross*sectional-*`, end in `.csv`, and not contain `reliab`; required
  columns are `ID` and `CDR`. `Age` and `M/F` are optional. The CSV is read
  with semicolon separators and comma decimals. The default AD threshold is
  `CDR >= 0.5` and can be changed with `--cdr-ad-min`.
- NACC: the MRI ZIP files under `DATA/raw_zips/nacc/mri/` and the candidate CSV
  used by the script (default name:
  `nacc_candidates_90d_AD_CN.csv`) under `DATA/raw_zips/nacc/`. Supply a
  different filename with `--nacc-csv` if needed. The CSV must contain
  `NACCID`, `MRI_DATE`, and `DIAGNOSIS`; `DIAGNOSIS` must identify `AD` or
  `CN`. MRI ZIP filenames must match the pattern implemented by the script:
  numeric prefix, NACC subject identifier, eight-digit date, then `ni.zip`.
  The optional `investigator_nacc75.csv` supplies age and sex when present.

ADNI images come from the standardized collection "ADNI1: Complete 1Yr 1.5T"
(LONI IDA). The final AD/CN cohort contains 328 subjects, with one image each.
These images were already preprocessed by ADNI (N3 and scaling and, for many
scans, GradWarp and B1 correction) before our own pipeline was applied. For
OASIS-1, the script extracts the first raw MPRAGE scan (`mpr-1` under `RAW`).

Clinical scripts also use `CDR_21Dec2026.csv`, `MMSE.csv`, and
`ADSP_PHC_ADNI_T1_1.0_MetaData.csv`.

The script creates pseudonymous subject IDs and local ID-map CSV files in
`DATA/manifests/`. The IDs are unsalted hashes of the original identifiers and
can be recomputed from them, so treat them as identifiers: never share the
mappings, split files, per-subject predictions, or QC images that contain them.

## Run order

### 1. Prepare cohort manifests and extract images

First check that the expected source files are detected without writing files:

```bash
python3 prepare_data.py --dry-run
```

Then prepare the cohorts for which the source files are available:

```bash
python3 prepare_data.py --cohorts ADNI OASIS NACC
```

The script skips cohorts whose inputs are absent. It writes the subject
manifests and local ID maps under `DATA/manifests/`, and extracts images under
`DATA/raw/`.

### 2. Preprocess MRI volumes

The lighter v1 pipeline has a documented small QC run and a full-cohort
command:

```bash
python3 preprocess.py --limit 5 --qc 2
python3 preprocess.py --workers 8
```

Alternatively, run v2 with HD-BET, N4 correction, and template registration.
Use a small run to inspect its QC before processing the full cohort:

```bash
python3 preprocess_v2.py --limit 2 --qc 2
python3 preprocess_v2.py --workers 8
```

The v2 outputs go under `DATA/processed_v2/`. The separate
`preprocess_v2_nobet.py` script writes `DATA/processed_v2_nobet/`.

### 3. Train and evaluate

For example, train the compact 3D ResNet with v2-preprocessed data, then
evaluate its saved predictions:

```bash
python3 train.py --exp v2_r18 --proc processed_v2
python3 evaluate.py --exp v2_r18
```

For a MedicalNet-initialized 3D ResNet-18, obtain the checkpoint described in
[MedicalNet's upstream repository](https://github.com/Tencent/MedicalNet) and
place `resnet_18_23dataset.pth` at
`pretrained/resnet_18_23dataset.pth` (or pass another path):

```bash
python3 train.py --exp v2_mednet --arch medicalnet18 \
  --pretrained pretrained/resnet_18_23dataset.pth --proc processed_v2
python3 evaluate.py --exp v2_mednet
```

To aggregate the five v2 compact-ResNet seeds, first run training for each
experiment, evaluate each one, and then aggregate:

```bash
python3 train.py --exp v2_r18 --seed 0 --proc processed_v2
python3 train.py --exp v2_r18_s1 --seed 1 --proc processed_v2
python3 train.py --exp v2_r18_s2 --seed 2 --proc processed_v2
python3 train.py --exp v2_r18_s3 --seed 3 --proc processed_v2
python3 train.py --exp v2_r18_s4 --seed 4 --proc processed_v2
for e in v2_r18 v2_r18_s1 v2_r18_s2 v2_r18_s3 v2_r18_s4; do
  python3 evaluate.py --exp "$e"
done
python3 aggregate.py --exps v2_r18 v2_r18_s1 v2_r18_s2 v2_r18_s3 v2_r18_s4 --out v2_5graines
```

`--seed` changes both the initialization and the ADNI split.

Other analyses are available as separate scripts, including calibration,
subgroup summaries, paired comparisons, and Grad-CAM group maps. They consume
the manifests, predictions, preprocessed volumes, or checkpoints produced by
the corresponding earlier stages.

The JSON files in `configs/` are configuration snapshots; `train.py` accepts
its run settings as command-line options and writes a run configuration when
training starts.

## MedicalNet reference

The MedicalNet implementation and checkpoint source are maintained by
[Tencent/MedicalNet](https://github.com/Tencent/MedicalNet). The upstream
project cites Chen, Ma, and Zheng, “Med3D: Transfer Learning for 3D Medical
Image Analysis” ([arXiv:1904.00625](https://arxiv.org/abs/1904.00625)).

### Pretrained weights

The `v2_mednet` experiments are initialized from the MedicalNet checkpoint
`resnet_18_23dataset.pth`. This file is not redistributed here. Download it
from the official repository (https://github.com/Tencent/MedicalNet) and
place it in `pretrained/`.

MedicalNet is released under the MIT License. The pretraining datasets are
not distributed here and remain subject to their own terms. The MIT License
of this repository covers only our code, not third-party weights or data.

If you use these weights, please cite:
Chen S, Ma K, Zheng Y. Med3D: Transfer Learning for 3D Medical Image
Analysis. arXiv:1904.00625, 2019.

### Citation

If you use this code, please cite this repository using the metadata in
`CITATION.cff`. The code is archived on Zenodo:
[10.5281/zenodo.25804865](https://doi.org/10.5281/zenodo.25804865).
The associated article is in preparation. Its reference will be added here
once available.

This release is version 1.0.0 and is licensed under the MIT
License; see [`LICENSE`](LICENSE). Dataset access and third-party checkpoint
terms are separate from this software license.
