import argparse
import json

import torch
from torch import nn

from image_classifier.data import build_dataloader
from image_classifier.model import build_model, load_checkpoint


def evaluate(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    classes = checkpoint["classes"]
    model = build_model(checkpoint["model_name"], len(classes), pretrained=False).to(device)
    load_checkpoint(args.checkpoint, model, device)
    model.eval()

    loader, dataset = build_dataloader(
        args.data_dir,
        args.batch_size,
        augment=False,
        image_size=args.image_size,
        shuffle=False,
        num_workers=args.workers,
    )

    if dataset.classes != classes:
        raise ValueError("Checkpoint classes do not match evaluation dataset classes")

    correct = 0
    total = 0
    loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss += criterion(outputs, labels).item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return {
        "accuracy": correct / total,
        "loss": loss / total,
        "samples": total,
        "classes": classes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an image classifier")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    args = parse_args().parse_args()
    print(json.dumps(evaluate(args), indent=2))
