# BrainMRI-CLIP

BrainMRI-CLIP learns brain MRI representations by aligning MRI studies with paired radiology reports. CL-only uses contrastive learning; Joint adds diagnostic supervision. Both support ViT and MedNeXt encoders. Evaluation covers cross-modal retrieval, abnormality classification, and transfer to ADNI and BraTS 2018.

## Setup

Use Python 3.10 and PyTorch 2.7.0 with a CUDA build compatible with your GPU driver. Dependencies are listed in [requirements.txt](requirements.txt).

```bash
conda create -n brainmri-clip python=3.10
conda activate brainmri-clip
pip install -r requirements.txt
pip install -e .
```

## Data Preparation

Prepare MRI volumes and data files for training, validation, and testing. Set the paths in the YAML configuration before running.

See [Data Preparation](docs/data.md) for file formats and [Preprocessing](docs/preprocessing.md) for image and model settings.

## Quick Start

Train a Joint MedNeXt model with contrastive and diagnostic supervision:

```bash
bash scripts/run_pretraining.sh config/pretrain_joint_mednext.yaml
```

Evaluate the trained model:

```bash
bash scripts/run_evaluation.sh config/pretrain_joint_mednext.yaml /path/to/model_best_metric.pt
```

Choose the configuration matching the method and encoder. Update data paths and training settings in YAML. See [Training](docs/training.md) for pretraining and linear probing.

## Documentation

| Guide | Contents |
|---|---|
| [Data Preparation](docs/data.md) | MRI volumes, reports, labels, and splits |
| [Preprocessing](docs/preprocessing.md) | Volume processing and encoder settings |
| [Training](docs/training.md) | Pretraining and linear probing |
| [Evaluation](docs/evaluation.md) | Retrieval and diagnosis |
| [Downstream Classification](docs/downstream.md) | ADNI and BraTS 2018 classifiers and five-fold evaluation |

## Code Layout

```text
config/           Experiment configurations
dataset/          MRI-report loading and collation
network/          Visual encoders and MRI-report model
trainer/          Pretraining, probing, and diagnostic evaluation
downstream/       Feature extraction and classifier training
utils/            Losses, metrics, and shared utilities
scripts/          Training and evaluation launchers
```

## Citing Us

If you find BrainMRI-CLIP useful in your research, please consider citing [our paper](https://papers.miccai.org/miccai-2026-sat/paper/BrainWorks_008.pdf).
```bibtex
@InProceedings{ZheQia_BrainMRICLIP_MICCAISAT2026,
  author    = {Zheng, Qiankun and Wu, Xintong and Wu, Yaping and Liu, Yuxiao and Qiu, Zhaoyu and He, Yichu and Shi, Feng and Wang, Meiyun and Shen, Dinggang},
  title     = {{BrainMRI-CLIP: Enhancing Brain MRI Representation Learning via Joint Vision-Language-Diagnosis Alignment}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  volume    = {LNCS 17254},
  month     = {pending},
  pages     = {pending}
}
```