import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from image_classifier.data import build_dataloader
from image_classifier.model import build_model


def accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    return (predictions.argmax(dim=1) == targets).float().mean().item()


def train(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_loader, train_dataset = build_dataloader(
        args.train_dir, args.batch_size, augment=True,
        image_size=args.image_size, shuffle=True, num_workers=args.workers,
    )
    val_loader, val_dataset = build_dataloader(
        args.val_dir, args.batch_size, augment=False,
        image_size=args.image_size, shuffle=False, num_workers=args.workers,
    )

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError("Training and validation class mappings do not match")

    model = build_model(args.model, len(train_dataset.classes), args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 1
    best_accuracy = 0.0
    checkpoint_dir = Path(args.output_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_accuracy = checkpoint["best_accuracy"]

    writer = SummaryWriter(args.log_dir)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_accuracy = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            train_accuracy += accuracy(outputs, labels) * images.size(0)

        model.eval()
        val_loss = 0.0
        val_accuracy = 0.0
        with torch.inference_mode():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [val]"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                val_accuracy += accuracy(outputs, labels) * images.size(0)

        train_loss /= len(train_dataset)
        train_accuracy /= len(train_dataset)
        val_loss /= len(val_dataset)
        val_accuracy /= len(val_dataset)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/validation", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_accuracy, epoch)
        writer.add_scalar("Accuracy/validation", val_accuracy, epoch)

        print(json.dumps({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_accuracy, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_accuracy, 6),
        }))

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                "epoch": epoch,
                "model_state": copy.deepcopy(model.state_dict()),
                "optimizer_state": copy.deepcopy(optimizer.state_dict()),
                "best_accuracy": best_accuracy,
                "classes": train_dataset.classes,
                "class_to_idx": train_dataset.class_to_idx,
                "model_name": args.model,
            }, checkpoint_dir / "best.pt")

        scheduler.step()

    torch.save({
        "epoch": args.epochs,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_accuracy": best_accuracy,
        "classes": train_dataset.classes,
        "class_to_idx": train_dataset.class_to_idx,
        "model_name": args.model,
    }, checkpoint_dir / "last.pt")
    writer.close()

    return {"best_accuracy": best_accuracy, "checkpoint": str(checkpoint_dir / "best.pt")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an image classifier")
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--val-dir", required=True)
    parser.add_argument("--model", choices=("resnet18", "resnet50", "efficientnet_b0"), default="resnet18")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--resume")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    args.pretrained = not args.no_pretrained
    return args


if __name__ == "__main__":
    train(parse_args())
