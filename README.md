# FillGauss

Fine-grained fill-aware impact sound generation for 3D Gaussian Splatting.

FillGauss takes three inputs and generates the corresponding impact sound:

1. a 3D Gaussian Splatting (3DGS) object
2. a 3D strike coordinate
3. a text prompt describing the striker and fill state

The released main model concatenates the 3DGS, text, and position features, and is trained with qualitative fill prompts.

This repository contains only the paper main experiment: training, inference, and evaluation of FillGauss.

## Setup

```bash
conda create -n fillgauss python=3.10
conda activate fillgauss

# Install a CUDA build of PyTorch that matches your machine, then:
pip install -r requirements.txt
pip install -e TangoFlux
pip install -e SplatFormer/Pointcept
```

Download the frozen backbones from Hugging Face into `./checkpoints`:
- fillgauss: https://huggingface.co/yangchen111/fillgauss
- FLAN-T5-Large: https://huggingface.co/google/flan-t5-large
- Stable Audio Open 1.0: https://huggingface.co/stabilityai/stable-audio-open-1.0

```bash
huggingface-cli download google/flan-t5-large --local-dir ./checkpoints/flan-t5-large
huggingface-cli download stabilityai/stable-audio-open-1.0 --local-dir ./checkpoints/stable-audio-open-1.0
```

This repository contains code only. Put the dataset and weights in the following directories before training or inference:

| Content | Place it at |
|---|---|
| FillImpact dataset | `fillgauss/data/` |
| FillGauss weights and frozen backbones | `fillgauss/checkpoints/` |

The training and inference scripts read:

- dataset split files from `./data/inside-fill/`
- model weights from `./checkpoints/`

Expected layout:

```text
fillgauss/
├── configs/fillgauss.yaml
├── stage4/train.py
├── stage4/infer.py
├── stage4/eval.py
├── data/                          # FillImpact dataset
│   └── inside-fill/
└── checkpoints/                   # trained weights and frozen backbones
    ├── fillgauss/epoch_80/
    ├── stage3_init/
    ├── flan-t5-large/
    └── stable-audio-open-1.0/
```
## Dataset
fillimpact :https://huggingface.co/datasets/yangchen111/fillimpact
## Inference

Run the main model on the object-held-out test split:

```bash
CUDA_VISIBLE_DEVICES=0 python stage4/infer.py \
  --model_path ./checkpoints/fillgauss/epoch_80 \
  --config ./configs/fillgauss.yaml \
  --input ./data/inside-fill/inside_val_object.json \
  --output_dir ./outputs/inference/fillgauss
```

Or generate one clip from a PLY file:

```bash
CUDA_VISIBLE_DEVICES=0 python stage4/infer.py \
  --model_path ./checkpoints/fillgauss/epoch_80 \
  --config ./configs/fillgauss.yaml \
  --input ./data/inside-fill/obj12/point_cloud_centered.ply \
  --position 0.0,0.0,0.0 \
  --striker wood \
  --fill_material water \
  --fill_level 2 \
  --output_dir ./outputs/demo
```

## Training

```bash
CUDA_VISIBLE_DEVICES=0 python stage4/train.py \
  --config ./configs/fillgauss.yaml \
  --stage3_checkpoint ./checkpoints/stage3_init
```

The main split files are:

- train: `./data/inside-fill/inside_train_object.json` (4338 clips, 71 objects)
- test: `./data/inside-fill/inside_val_object.json` (927 clips, 17 objects)

## Evaluation

Prepare a GT wav folder whose filenames match the generated files, then run:

```bash
python stage4/eval.py \
  --generated_dir ./outputs/inference/fillgauss \
  --gt_dir ./outputs/gt_wav \
  --output_dir ./outputs/eval/fillgauss
```

The main metrics are FAD, KL, IS, and MR-STFT.

## Checkpoints

| Path | Description |
|---|---|
| `checkpoints/fillgauss/epoch_80` | Main FillGauss model |
| `checkpoints/stage3_init` | Initialization used to start training |
| `checkpoints/flan-t5-large` | Frozen text encoder, from https://huggingface.co/google/flan-t5-large |
| `checkpoints/stable-audio-open-1.0` | Frozen audio VAE, from https://huggingface.co/stabilityai/stable-audio-open-1.0 |

## Acknowledgements

This code builds on [TangoFlux](https://github.com/declare-lab/TangoFlux), [SplatFormer](https://github.com/ChenYutongTHU/SplatFormer), and [SonicGauss](https://github.com/AiEson/SonicGauss). Follow their licenses when redistributing the corresponding source.
