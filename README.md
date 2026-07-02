# Dynamic Gate Transformer Architecture Search

## Inference / Evaluation Guide (Test Only)

This repository provides the **evaluation-only pipeline** for DG-TAS in few-shot image classification.👋

It supports loading pretrained models and performing episodic testing without training.

**The full training code will be released in a future update.**

------

## 1. Environment Setup

Same as training stage:

```bash
python == 3.8 / 3.9  
torch == 1.11.0 (cu113)  
timm == 0.9.8  
pyyaml == 6.0.1  
matplotlib == 3.8.1  
seaborn == 0.13.0  
yacs == 0.1.8  
termcolor
```

Install dependencies:

```bash
conda create -n dg-tas python=3.8
conda activate dg-tas

pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 \
  --extra-index-url https://download.pytorch.org/whl/cu113

pip install timm pyyaml yacs termcolor
conda install matplotlib seaborn
```

------

## 2. Dataset Preparation

Supported datasets:

- miniImageNet
- CUB-200-2011
- FC100

Directory structure:

```
dataset/
├── train/
├── val/
└── test/
```

👉 **Only `test/` is required for inference.**

------

## 3. Pretrained Model Structure

Pretrained models are organized by dataset and shot setting:

```
pretained_model/
├── miniImageNet/
│   ├── 1shot/
│   └── 5shot/
├── CUB/
│   ├── 1shot/
│   └── 5shot/
└── FC100/
    ├── 1shot/
    └── 5shot/
```

The pre-trained models can be downloaded via Google Drive: [Download link](https://drive.google.com/file/d/1NFtZl2SP-1-Lat0Or-hddBtirOTPpeNM/view?usp=share_link).

### PRETRAIN_PATH usage

In `testConfig.yaml`:

```
PRETRAIN_PATH: pretained_model/miniImageNet/1shot
```

| Dataset      | Shot   | Path                                 |
| ------------ | ------ | ------------------------------------ |
| miniImageNet | 1-shot | `pretained_model/miniImageNet/1shot` |
| miniImageNet | 5-shot | `pretained_model/miniImageNet/5shot` |
| CUB          | 1-shot | `pretained_model/CUB/1shot`          |
| FC100        | 5-shot | `pretained_model/FC100/5shot`        |

## 4. Configuration (testConfig.yaml)

Inference is controlled by a YAML config file:

```yaml
MODEL:
  LABEL: MiniImgNet_test
  NAME: DynamicGateSwin
  DROP_RATE: 0.1
  USE_PRETRAIN: True
  PRETRAIN_PATH: /pretained_model/miniImageNet/1shot
```

### 4.1 Model Settings

- `NAME`: model architecture (must match class name)
- `DROP_RATE`: dropout rate during inference
- `USE_PRETRAIN`: whether to load pretrained weights
- `PRETRAIN_PATH`: pretrained checkpoint root directory

------

### 4.2 Architecture Search Space (Example)

```yaml
ARCH:
  TYPE: Super
  PATCHSIM: True
  SELECT_TYPE: Gate
  ATTN_PRIMITIVES: ["attention_w7_h12","attention_w7_h24"]   # miniImageNet
  RESI_PRIMITIVES: ["RMR","MR"]    # miniImageNet
  #ATTN_PRIMITIVES: ["attention_w7_h3","attention_w7_h6"]  # CUB and FC100
  #RESI_PRIMITIVES: ["RM","M"]     # CUB and FC100

```

#### MiniImageNet:

```yaml
ATTN_PRIMITIVES: ["attention_w7_h12", "attention_w7_h24"]
RESI_PRIMITIVES: ["RMR", "MR"]
```

#### CUB / FC100 (alternative setting):

```yaml
ATTN_PRIMITIVES: ["attention_w7_h3", "attention_w7_h6"]
RESI_PRIMITIVES: ["RM", "M"]
```

- `ATTN_PRIMITIVES`: candidate attention blocks
- `RESI_PRIMITIVES`: candidate residual blocks
- `SELECT_TYPE=Gate`: dynamic gate selection mechanism

------

### 4.3 Dataset Configuration

```yaml
DATA:
  DATASET: ImageNet
  MANAGER: Set
  DATA_PATH: /path/to/dataset
  TRAIN_FOLDER: train
  VAL_FOLDER: test
  NUM_CLASSES: 16
  IMG_SIZE: 224
```

Key notes:

- `VAL_FOLDER: test` → inference uses test split
- `MANAGER: Set` → episodic sampling mode
- `NUM_CLASSES`: number of classes in dataset split

Few-shot configuration:

```yaml
N_SUPPORT: 1   # 1-shot or 5-shot
```

| Parameter | Meaning                   |
| --------- | ------------------------- |
| N_SUPPORT | support samples per class |

------

### 4.4 Evaluation Setting (Episodes)

```yaml
N_EPISODE_VAL: 300
```

- Each episode = one few-shot task
- Final accuracy = mean over episodes

------

### 4.5 Training Section (Not Used in Inference)

Even though config includes training fields, they are **ignored during inference**:

```yaml
TRAIN:
  STAGE: "FINETUNE"
  EPOCHS: 100
```

These are only required for compatibility with unified framework.

------

## 5. Running Inference

### 5.1 Standard Evaluation

```bash
python test.py --cfg testConfig.yaml
```

------

### 5.2 What Happens During Testing

The pipeline performs:

1. Load pretrained backbone from `PRETRAIN_PATH`
2. Build Dynamic Gate Swin architecture
3. Sample episodic tasks (N-Way / K-Shot)
4. Forward support + query sets
5. Compute classification accuracy per episode
6. Report mean accuracy over all episodes

------

## 6. Output Results

After evaluation:

```
output/
└── logs/
```

------

## 7. Quick Start

```bash
python test.py --cfg yaml/testConfig.yaml
```

------

## 8. Notes

- Ensure `PRETRAIN_PATH` matches dataset + shot setting
- No training is required for evaluation
- Keep dataset split consistent with training configuration
- Set `USE_PRETRAIN=True` for inference mode

------

