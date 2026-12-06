from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_transforms(image_size: int = 224, augment: bool = True):
    if augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_dataloader(data_dir: str | Path, batch_size: int, augment: bool = False,
                     image_size: int = 224, shuffle: bool = True,
                     num_workers: int = 4) -> tuple[DataLoader, datasets.ImageFolder]:
    transform = make_transforms(image_size=image_size, augment=augment)
    dataset = datasets.ImageFolder(str(data_dir), transform=transform)
    if len(dataset) == 0:
        raise ValueError(f"No images found in {data_dir}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader, dataset
