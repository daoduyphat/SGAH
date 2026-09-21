import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


class SGDNetDataset(Dataset):
    def __init__(self, root_dir, subset='train', transform=None):
        self.root_dir = root_dir
        self.subset = subset
        self.transform = transform

        self.img_dir = os.path.join(root_dir, subset, 'images')
        self.mask_dir = os.path.join(root_dir, subset, 'masks')
        self.bound_dir = os.path.join(root_dir, subset, 'boundaries')

        self.file_names = [f for f in os.listdir(self.img_dir) if f.endswith(('.png', '.jpg'))]

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        file_name = self.file_names[idx]

        img_path = os.path.join(self.img_dir, file_name)
        # Hệ thống file mask/boundary dùng đuôi .png dù ảnh gốc là .jpg hay .png
        mask_name = file_name.split('.')[0] + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)
        bound_path = os.path.join(self.bound_dir, mask_name)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        boundary = cv2.imread(bound_path, cv2.IMREAD_GRAYSCALE)

        # Chuẩn hóa mask về [0, 1]
        mask = (mask > 127).astype(np.float32)
        boundary = (boundary > 127).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image, masks=[mask, boundary])
            image = augmented['image']
            mask, boundary = augmented['masks']

        # Thêm chiều channel cho mask để phù hợp với hàm Loss của PyTorch (B, 1, H, W)
        mask = mask.unsqueeze(0)
        boundary = boundary.unsqueeze(0)

        return image, mask, boundary


def get_transforms(subset):
    if subset == 'train':
        return A.Compose([
            A.Resize(256, 256),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=20, p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(256, 256),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])


def get_dataloaders(data_dir, batch_size=16):
    train_dataset = SGDNetDataset(data_dir, subset='train', transform=get_transforms('train'))
    val_dataset = SGDNetDataset(data_dir, subset='val', transform=get_transforms('val'))
    test_dataset = SGDNetDataset(data_dir, subset='test', transform=get_transforms('test'))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, test_loader