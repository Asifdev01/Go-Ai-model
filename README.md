# Go-Ai-model

A production-ready PyTorch image classifier built with transfer learning.

## Features

- Transfer learning with pretrained torchvision backbones
- Configurable training and evaluation CLIs
- Train/validation/test splits with ImageFolder support
- Checkpointing, metrics, and optional TensorBoard logging
- Unit tests
- CPU and CUDA support
- Docker and docker-compose support

## Dataset layout

Use an ImageFolder-compatible directory:

```text
data/
├── train/
│   ├── class_a/
│   └── class_b/
├── val/
│   ├── class_a/
│   └── class_b/
└── test/
    ├── class_a/
    └── class_b/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Train

```bash
python -m image_classifier.train \
  --train-dir data/train --val-dir data/val \
  --model resnet18 --epochs 20 --batch-size 32
```

Resume training:

```bash
python -m image_classifier.train --train-dir data/train --val-dir data/val --resume checkpoints/best.pt
```

## Evaluate

```bash
python -m image_classifier.evaluate --data-dir data/test --checkpoint checkpoints/best.pt
```

## Test

```bash
pytest
```

## Docker

```bash
docker build -t go-ai-model .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/checkpoints:/app/checkpoints" go-ai-model \
  python -m image_classifier.train --train-dir /app/data/train --val-dir /app/data/val
```

## License

This project is provided as-is under the MIT License.
