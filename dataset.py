"""PyTorch Dataset and Albumentations pipelines for SGAH medical image segmentation."""

import os

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset


class SGAHDataset(Dataset):
    """Dataset loader returning normalized RGB images, binary masks, and morphological boundary maps."""

    def __init__(self, root_dir: str, subset: str = "train", transform=None):
        self.root_dir = root_dir
        self.subset = subset
        self.transform = transform

        self.img_dir = os.path.join(root_dir, subset, "images")
        self.mask_dir = os.path.join(root_dir, subset, "masks")
        self.bound_dir = os.path.join(root_dir, subset, "boundaries")

        self.file_names = sorted(
            f for f in os.listdir(self.img_dir) if f.endswith((".png", ".jpg", ".jpeg"))
        )

    def __len__(self) -> int:
        return len(self.file_names)

    def __getitem__(self, idx: int):
        file_name = self.file_names[idx]

        img_path = os.path.join(self.img_dir, file_name)
        mask_name = os.path.splitext(file_name)[0] + ".png"
        mask_path = os.path.join(self.mask_dir, mask_name)
        bound_path = os.path.join(self.bound_dir, mask_name)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        boundary = cv2.imread(bound_path, cv2.IMREAD_GRAYSCALE)

        mask = (mask > 127).astype(np.float32)
        boundary = (boundary > 127).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image, masks=[mask, boundary])
            image = augmented["image"]
            mask, boundary = augmented["masks"]

        mask = mask.unsqueeze(0)
        boundary = boundary.unsqueeze(0)

        return image, mask, boundary


def get_transforms(subset: str, image_size: int = 256):
    """Build Albumentations transform pipelines for training or evaluation."""
    normalize = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    if subset == "train":
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=20, p=0.5),
            normalize,
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(image_size, image_size),
        normalize,
        ToTensorV2(),
    ])


def get_dataloaders(data_dir: str, batch_size: int = 8, num_workers: int = 4, image_size: int = 256):
    """Create standard train, validation, and test PyTorch DataLoaders."""
    train_dataset = SGAHDataset(data_dir, subset="train", transform=get_transforms("train", image_size))
    val_dataset = SGAHDataset(data_dir, subset="val", transform=get_transforms("val", image_size))
    test_dataset = SGAHDataset(data_dir, subset="test", transform=get_transforms("test", image_size))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader


SGDNetDataset = SGAHDataset
