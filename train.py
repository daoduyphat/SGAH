"""
train.py - Training and evaluation script for SGAH using config.yaml.

Sibling files:
    ./train.py
    ./SGAH.py        (SGAH model definition)
    ./dataset.py     (SGAHDataset, get_transforms)
    ./config.yaml    (dataset and training configuration)
"""

import argparse
import json
import os
import random
import shutil
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from SGAH import SGAH                                  # noqa: E402
from dataset import SGAHDataset, get_transforms        # noqa: E402


def load_model_class(model_name: str = None):
    """Resolve the requested model class (defaults to SGAH from SGAH.py)."""
    if model_name is None or str(model_name).lower() in ("sgah", "default"):
        return SGAH, "SGAH"
    mod = __import__(model_name, fromlist=["SGAH", "SGDNet"])
    cls = getattr(mod, "SGAH", getattr(mod, "SGDNet", None))
    if cls is None:
        raise ImportError(f"Could not find SGAH or SGDNet in module '{model_name}'.")
    return cls, model_name


ModelClass, MODEL_SOURCE = load_model_class()


# Constants

DEFAULT_CONFIG = os.path.join(SCRIPT_DIR, "config.yaml")

# Dataset name in config -> corresponding key in data_dirs
DATASET_TO_DIR_KEY = {
    "conic": "conic",
    "isic2018": "isic2018",
    "cross_dataset": "isic2016_ph2",
}

# ImageNet normalization statistics used in dataset.get_transforms (for visualization denormalization)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Default k-fold cross-validation settings (5-fold CV for ISIC 2018)
PAPER_KFOLD = {"isic2018": 5}

# Validation split ratio (used for checkpoint selection when no val split is provided)
VAL_RATIO = 0.1

# Polynomial learning rate decay exponent: lr_t = lr * (1 - t / T)^power
POLY_POWER = 0.9


# Reproducibility

def set_seed(seed=42):
    """Fix random seeds for reproducible training and evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """Seed each DataLoader worker for deterministic data augmentation."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# Configuration Loading

def load_config(path):
    """Load config.yaml and record its parent directory to resolve relative paths."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["_base_dir"] = os.path.dirname(os.path.abspath(path))
    return cfg


def resolve_data_dir(cfg, dataset_name):
    """
    Resolve the dataset directory from config. Relative paths are resolved
    against the directory containing config.yaml.
    """
    key = DATASET_TO_DIR_KEY[dataset_name]
    path = cfg["data_dirs"].get(key, "")

    if not path:
        raise ValueError(f"data_dirs.{key} is empty in config.yaml.")

    if not os.path.isabs(path):
        path = os.path.join(cfg["_base_dir"], path)

    return os.path.normpath(path)


# Dataset helpers (using SGAHDataset from dataset.py)

def get_sized_transforms(subset, image_size):
    """
    Wrap dataset.get_transforms to respect training.image_size in config.yaml.
    Uses dataset.get_transforms directly when image_size == 256, otherwise
    reconstructs the same pipeline with the requested Resize dimensions.
    """
    if image_size == 256:
        return get_transforms(subset)

    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    norm = A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if subset == "train":
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=20, p=0.5),
            norm,
            ToTensorV2(),
        ])

    return A.Compose([A.Resize(image_size, image_size), norm, ToTensorV2()])


def build_sets(root, image_size):
    """
    Build two dataset views for each available subset (train/val/test):
        aug_sets : with training augmentations
        eval_sets: deterministic evaluation transforms only
    """
    aug_sets, eval_sets = {}, {}

    for subset in ("train", "val", "test"):
        sub_dir = os.path.join(root, subset)
        if not os.path.isdir(os.path.join(sub_dir, "images")):
            continue

        for need in ("masks", "boundaries"):
            if not os.path.isdir(os.path.join(sub_dir, need)):
                raise FileNotFoundError(f"Missing required directory: {os.path.join(sub_dir, need)}")

        a = SGAHDataset(root, subset=subset, transform=get_sized_transforms("train", image_size))
        e = SGAHDataset(root, subset=subset, transform=get_sized_transforms("val", image_size))

        # Sort file names for deterministic ordering across augmented and eval sets
        a.file_names.sort()
        e.file_names.sort()

        aug_sets[subset] = a
        eval_sets[subset] = e

    if not eval_sets:
        raise FileNotFoundError(f"No train/val/test images directory found under: {root}")

    return aug_sets, eval_sets


class PooledDataset(Dataset):
    """Pooled dataset indexing (subset, idx) entries across multiple SGAHDataset subsets for k-fold CV."""

    def __init__(self, entries, sets):
        self.entries = entries
        self.sets = sets

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        subset, i = self.entries[idx]
        return self.sets[subset][i]

    @property
    def file_names(self):
        return [f"{s}/{self.sets[s].file_names[i]}" for s, i in self.entries]


def entries_of(sets, subset):
    return [(subset, i) for i in range(len(sets[subset]))]


def make_standard_split(sets, seed):
    """Use predefined train/val/test splits, holding out VAL_RATIO from train if val is absent."""
    if "train" not in sets or "test" not in sets:
        raise FileNotFoundError("Dataset must contain at least 'train/' and 'test/' directories.")

    train_e = entries_of(sets, "train")
    test_e = entries_of(sets, "test")

    if "val" in sets:
        val_e = entries_of(sets, "val")
    else:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(train_e))
        n_val = max(1, int(len(train_e) * VAL_RATIO))
        val_e = [train_e[i] for i in perm[:n_val]]
        train_e = [train_e[i] for i in perm[n_val:]]
        print(f"[Split] No val/ directory found; holding out {n_val} training images for validation.")

    return [(train_e, val_e, test_e)]


def make_kfold_splits(sets, k, seed):
    """
    Create k-fold cross-validation splits over all available images (train+val+test).
    Each fold uses 1 partition for testing and splits the remainder 90/10 into train/val
    (val is used solely for checkpoint selection).
    """
    entries = []
    for subset in ("train", "val", "test"):
        if subset in sets:
            entries += entries_of(sets, subset)

    rng = np.random.RandomState(seed)
    folds = np.array_split(rng.permutation(len(entries)), k)

    splits = []
    for f in range(k):
        test_idx = folds[f]
        rest = np.concatenate([folds[j] for j in range(k) if j != f])
        rest = np.random.RandomState(seed + f).permutation(rest)

        n_val = max(1, int(len(rest) * VAL_RATIO))
        val_idx, train_idx = rest[:n_val], rest[n_val:]

        splits.append((
            [entries[i] for i in train_idx],
            [entries[i] for i in val_idx],
            [entries[i] for i in test_idx],
        ))

    return splits


# Model Complexity (Parameters and GFLOPs)

def count_params(model):
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_gflops(model, device, input_size):
    """
    Compute GFLOPs (FLOPs = 2 x MACs) for a single input image.

    Prefers torch.utils.flop_counter (aten-level counting) over thop, as thop only hooks
    nn.Module layers and misses functional ops such as F.conv2d (Sobel) and einsum.
    Falls back to thop on PyTorch < 2.1, or returns None if profiling fails.
    """
    model.eval()
    dummy = torch.randn(*input_size).to(device)

    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(dummy)
        return fc.get_total_flops() / 1e9
    except Exception as e:
        print(f"[GFLOPs] FlopCounterMode unavailable ({e}); falling back to thop...")

    try:
        from thop import profile

        with torch.no_grad():
            macs, _ = profile(model, inputs=(dummy,), verbose=False)
        return macs * 2 / 1e9
    except Exception as e:
        print(f"[GFLOPs] Failed to compute GFLOPs: {e}")
        return None


# Loss Functions: L_total = w_seg * L_seg + w_edge * L_edge
#   L_seg  = BCE + Dice (segmentation mask)
#   L_edge = Dice + 0.5 * BCE (SGE boundary map vs. ground-truth boundary)
# Weights are loaded from config.yaml -> loss_weights.

def dice_loss_from_logits(logits, targets, smooth=1.0):
    """Per-image Dice loss averaged over the batch. logits: (B, 1, H, W)."""
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + smooth) / (denom + smooth)
    return 1.0 - dice.mean()


def multi_scale_boundary_structure_loss(logits, masks):
    """Scale-adaptive multi-scale boundary structure IoU + BCE loss."""
    diff3 = torch.abs(F.avg_pool2d(masks, kernel_size=3, stride=1, padding=1) - masks)
    diff7 = torch.abs(F.avg_pool2d(masks, kernel_size=7, stride=1, padding=3) - masks)
    diff15 = torch.abs(F.avg_pool2d(masks, kernel_size=15, stride=1, padding=7) - masks)
    weit = 1.0 + 1.5 * diff3 + 1.5 * diff7 + 1.0 * diff15

    wbce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / (weit.sum(dim=(2, 3)) + 1e-7)

    probs = torch.sigmoid(logits)
    inter = ((probs * masks) * weit).sum(dim=(2, 3))
    union = ((probs + masks) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return (wbce + wiou).mean()


class SGAHLoss(nn.Module):
    """Composite segmentation (BCE + Dice) and HR-SGE boundary supervision loss with optional deep supervision."""

    def __init__(self, seg_weight=1.0, edge_weight=0.5, aux_weights=(0.3, 0.2), use_boundary_loss=False):
        super().__init__()
        self.seg_weight = seg_weight
        self.edge_weight = edge_weight
        self.aux_weights = aux_weights
        self.use_boundary_loss = use_boundary_loss
        self.bce = nn.BCEWithLogitsLoss()

    def _calc_main_seg(self, logits, masks):
        if self.use_boundary_loss:
            return 0.5 * multi_scale_boundary_structure_loss(logits, masks) + dice_loss_from_logits(logits, masks)
        return self.bce(logits, masks) + dice_loss_from_logits(logits, masks)

    def _calc_aux_seg(self, logits, masks):
        return 0.5 * self.bce(logits, masks) + dice_loss_from_logits(logits, masks)

    def forward(self, seg_logits, edge_logits, masks, boundaries):
        if isinstance(seg_logits, (tuple, list)):
            main_out = seg_logits[0]
            l_seg = self._calc_main_seg(main_out, masks)
            for aux_log, w in zip(seg_logits[1:], self.aux_weights):
                l_seg = l_seg + w * self._calc_aux_seg(aux_log, masks)
        else:
            l_seg = self._calc_main_seg(seg_logits, masks)

        l_edge = dice_loss_from_logits(edge_logits, boundaries) + 0.5 * self.bce(edge_logits, boundaries)

        total = self.seg_weight * l_seg + self.edge_weight * l_edge
        return total, l_seg.detach(), l_edge.detach()


# Evaluation Metrics: Dice, IoU, Pixel Accuracy, HD95, and PQ

@torch.no_grad()
def batch_dice_iou(logits, targets, thr=0.5, eps=1e-6):
    """Compute per-image Dice, IoU, and pixel accuracy for a batch. Returns three (B,) tensors."""
    preds = (torch.sigmoid(logits) > thr).float()
    targets_bin = (targets > 0.5).float()

    inter = (preds * targets_bin).sum(dim=(1, 2, 3))
    p_sum = preds.sum(dim=(1, 2, 3))
    t_sum = targets_bin.sum(dim=(1, 2, 3))

    dice = (2.0 * inter + eps) / (p_sum + t_sum + eps)
    iou = (inter + eps) / (p_sum + t_sum - inter + eps)
    acc = (preds == targets_bin).float().mean(dim=(1, 2, 3))
    return dice, iou, acc


def hd95_single(pred, gt, max_dist):
    """
    Compute 95th-percentile Hausdorff Distance (HD95, in pixels) for a binary mask pair.

    Extracts surface pixels of pred and gt, computes symmetric nearest-surface distances,
    and returns the 95th percentile (matching MedPy).

    Edge cases:
        - Both pred and gt are empty -> 0.0
        - Only one is empty          -> max_dist (image diagonal) penalty
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float(max_dist)

    pred_border = pred ^ binary_erosion(pred)
    gt_border = gt ^ binary_erosion(gt)

    dist_to_gt = distance_transform_edt(~gt_border)
    dist_to_pred = distance_transform_edt(~pred_border)

    d = np.concatenate([dist_to_gt[pred_border], dist_to_pred[gt_border]])
    return float(np.percentile(d, 95))


def pq_single(pred, gt, edge=None):
    """
    Compute Panoptic Quality (PQ) for a single image (used on CoNIC).
    Uses the SGE boundary map with watershed post-processing to separate touching instances.
    """
    pred_mask = pred.astype(bool)
    gt_lab, n_g = label(gt.astype(bool))

    if edge is not None:
        # Boundary threshold (0.80) preserves nucleus center markers while separating touching cells
        inner = pred_mask & (edge < 0.80)
        markers, n_markers = label(inner)
        if n_markers == 0:
            inner = pred_mask & (edge < 0.90)
            markers, n_markers = label(inner)
        if n_markers > 0:
            dist = distance_transform_edt(pred_mask)
            try:
                from skimage.segmentation import watershed
                pred_lab = watershed(-dist, markers, mask=pred_mask)
                n_p = int(pred_lab.max())
            except Exception:
                pred_lab, n_p = label(inner)
        else:
            pred_lab, n_p = label(pred_mask)
    else:
        pred_lab, n_p = label(pred_mask)

    if n_p == 0 and n_g == 0:
        return float("nan")
    if n_p == 0 or n_g == 0:
        return 0.0

    # Pixel overlap matrix between each (GT instance, predicted instance) pair
    pairs = gt_lab.astype(np.int64) * (n_p + 1) + pred_lab.astype(np.int64)
    counts = np.bincount(pairs.ravel(), minlength=(n_g + 1) * (n_p + 1))
    counts = counts.reshape(n_g + 1, n_p + 1)

    gt_area = counts.sum(axis=1)
    pred_area = counts.sum(axis=0)

    inter = counts[1:, 1:]
    union = gt_area[1:, None] + pred_area[None, 1:] - inter
    iou = inter / np.maximum(union, 1)

    matched = iou > 0.5
    tp = int(matched.sum())
    fp = n_p - tp
    fn = n_g - tp

    denom = tp + 0.5 * fp + 0.5 * fn
    return float(iou[matched].sum() / denom) if denom > 0 else float("nan")


# Evaluation (Validation and Test)

@torch.no_grad()
def evaluate(model, loader, criterion, device, compute_hd95=False, compute_pq=False, use_tta=False, thr=0.5):
    """
    Evaluate the model on a DataLoader and return a dictionary containing:
        loss      : mean sample loss
        dice, iou : per-image segmentation Dice and IoU
        acc       : per-image pixel accuracy
        edge_dice : per-image SGE boundary Dice
        hd95, pq  : per-image HD95 and PQ (when enabled)
    """
    model.eval()

    total_loss, n_samples = 0.0, 0
    out = {"dice": [], "iou": [], "acc": [], "edge_dice": [], "hd95": [], "pq": []}

    for imgs, masks, bounds in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        bounds = bounds.to(device, non_blocking=True)

        if use_tta and hasattr(model, "forward_tta"):
            seg_logits, edge_logits = model.forward_tta(imgs)
        else:
            seg_logits, edge_logits = model(imgs)

        loss, _, _ = criterion(seg_logits, edge_logits, masks, bounds)

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        n_samples += bs

        d, i, a = batch_dice_iou(seg_logits, masks, thr=thr)
        ed, _, _ = batch_dice_iou(edge_logits, bounds, thr=0.5)

        out["dice"].extend(d.cpu().tolist())
        out["iou"].extend(i.cpu().tolist())
        out["acc"].extend(a.cpu().tolist())
        out["edge_dice"].extend(ed.cpu().tolist())

        if compute_hd95 or compute_pq:
            pred_np = (torch.sigmoid(seg_logits) > thr).cpu().numpy()[:, 0]
            gt_np = (masks > 0.5).cpu().numpy()[:, 0]
            max_dist = float(np.sqrt(pred_np.shape[1] ** 2 + pred_np.shape[2] ** 2))

            edge_np = torch.sigmoid(edge_logits).cpu().numpy()[:, 0]
            for p, g, e in zip(pred_np, gt_np, edge_np):
                if compute_hd95:
                    out["hd95"].append(hd95_single(p, g, max_dist))
                if compute_pq:
                    out["pq"].append(pq_single(p, g, edge=e))

    out["loss"] = total_loss / max(n_samples, 1)
    return out


# Training Loop

def train_one_epoch(model, loader, criterion, optimizer, scheduler,
                    device, epoch, epochs, tag):
    model.train()

    running = {"loss": 0.0, "seg": 0.0, "edge": 0.0}
    loop = tqdm(loader, desc=f"{tag} Epoch {epoch}/{epochs}")

    for imgs, masks, bounds in loop:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        bounds = bounds.to(device, non_blocking=True)

        # SGAH returns (segmentation logits, boundary logits)
        seg_logits, edge_logits = model(imgs)

        loss, l_seg, l_edge = criterion(seg_logits, edge_logits, masks, bounds)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # Update polynomial LR schedule per iteration
        scheduler.step()

        running["loss"] += loss.item()
        running["seg"] += l_seg.item()
        running["edge"] += l_edge.item()

        loop.set_postfix(loss=f"{loss.item():.4f}",
                         seg=f"{l_seg.item():.4f}",
                         edge=f"{l_edge.item():.4f}")

    n = len(loader)
    return running["loss"] / max(n, 1), running["seg"] / max(n, 1), running["edge"] / max(n, 1)


def parse_training_log(log_path):
    """Parse training_log.txt to restore training history when resuming."""
    if not os.path.exists(log_path):
        return None
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) <= 1:
            return None
        history = {k: [] for k in ["train_loss", "train_seg", "train_edge", "val_loss", "dice", "iou", "acc", "edge_dice", "lr"]}
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) >= 8:
                history["train_loss"].append(float(parts[1]))
                history["train_seg"].append(float(parts[1]))
                history["train_edge"].append(float(parts[1]))
                history["val_loss"].append(float(parts[2]))
                history["dice"].append(float(parts[3]))
                history["iou"].append(float(parts[4]))
                history["acc"].append(float(parts[5]))
                history["edge_dice"].append(float(parts[6]))
                history["lr"].append(float(parts[7]))
            elif len(parts) >= 7:
                history["train_loss"].append(float(parts[1]))
                history["train_seg"].append(float(parts[1]))
                history["train_edge"].append(float(parts[1]))
                history["val_loss"].append(float(parts[2]))
                history["dice"].append(float(parts[3]))
                history["iou"].append(float(parts[4]))
                history["acc"].append(0.0)
                history["edge_dice"].append(float(parts[5]))
                history["lr"].append(float(parts[6]))
        return history
    except Exception as e:
        print(f"[Warning] Failed to parse log {log_path}: {e}")
        return None


def train_model(model, train_loader, val_loader, device, hp, out_dir, tag,
                resume_ckpt=None, start_epoch=1, prev_history=None):
    """
    Train with Adam and polynomial LR decay, selecting the best checkpoint
    by validation Dice. Supports resuming from a checkpoint and start epoch.
    """
    epochs = hp["epochs"]
    model.to(device)

    best_path = os.path.join(out_dir, "SGAH_best.pth")
    if resume_ckpt and os.path.exists(resume_ckpt):
        model.load_state_dict(torch.load(resume_ckpt, map_location=device))
        print(f"[{tag}] Loaded resume checkpoint from: {resume_ckpt}")
        if os.path.abspath(resume_ckpt) != os.path.abspath(best_path):
            shutil.copy(resume_ckpt, best_path)

    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    optimizer.param_groups[0]["initial_lr"] = hp["lr"]

    total_steps = epochs * len(train_loader)
    if start_epoch > 1:
        start_step = (start_epoch - 1) * len(train_loader)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: max(0.0, 1.0 - step / max(1, total_steps)) ** POLY_POWER,
            last_epoch=start_step - 1,
        )
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: max(0.0, 1.0 - step / max(1, total_steps)) ** POLY_POWER,
        )

    criterion = SGAHLoss(hp["seg_weight"], hp["edge_weight"],
                         use_boundary_loss=hp.get("use_boundary_loss", False))

    if prev_history:
        history = {k: list(v) for k, v in prev_history.items()}
        if "acc" not in history:
            history["acc"] = [0.0] * len(history["dice"])
        best_dice = max(history["dice"]) if history["dice"] else -1.0
        best_epoch = history["dice"].index(best_dice) + 1 if history["dice"] else 0
    else:
        history = {k: [] for k in
                   ["train_loss", "train_seg", "train_edge", "val_loss", "dice", "iou", "acc", "edge_dice", "lr"]}
        best_dice, best_epoch = -1.0, 0

    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_txt = os.path.join(log_dir, "training_log.txt")

    if start_epoch == 1 or not os.path.exists(log_txt):
        with open(log_txt, "w", encoding="utf-8") as f:
            f.write("Epoch\tTrainLoss\tValLoss\tDice\tIoU\tAcc\tEdgeDice\tLR\n")

    start_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        tr_loss, tr_seg, tr_edge = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, epoch, epochs, tag)

        # Validation: defer HD95/PQ to final test evaluation for speed
        val = evaluate(model, val_loader, criterion, device)

        val_dice = float(np.mean(val["dice"]))
        val_iou = float(np.mean(val["iou"]))
        val_acc = float(np.mean(val["acc"]))
        val_edge = float(np.mean(val["edge_dice"]))
        cur_lr = optimizer.param_groups[0]["lr"]

        print(f"\n[{tag}] Epoch {epoch}/{epochs} | Train Loss: {tr_loss:.4f} | "
              f"Val Loss: {val['loss']:.4f} | Dice: {val_dice:.4f} | IoU: {val_iou:.4f} | "
              f"Acc: {val_acc:.4f} | Edge Dice: {val_edge:.4f} | LR: {cur_lr:.2e}")

        for k, v in zip(["train_loss", "train_seg", "train_edge", "val_loss", "dice", "iou", "acc", "edge_dice", "lr"],
                        [tr_loss, tr_seg, tr_edge, val["loss"], val_dice, val_iou, val_acc, val_edge, cur_lr]):
            history[k].append(v)

        with open(log_txt, "a", encoding="utf-8") as f:
            f.write(f"{epoch}\t{tr_loss:.4f}\t{val['loss']:.4f}\t{val_dice:.4f}\t"
                    f"{val_iou:.4f}\t{val_acc:.4f}\t{val_edge:.4f}\t{cur_lr:.2e}\n")

        if val_dice > best_dice:
            best_dice, best_epoch = val_dice, epoch
            torch.save(model.state_dict(), best_path)
            print(f"✓ Best model saved: {best_path} (Val Dice: {best_dice:.4f})")

    history["time"] = time.time() - start_time
    history["best_dice"] = best_dice
    history["best_epoch"] = best_epoch
    history["best_path"] = best_path

    # Export training log to Excel
    pd.DataFrame({
        "Epoch": range(1, len(history["dice"]) + 1),
        "Train Loss": history["train_loss"],
        "Train Seg Loss": history["train_seg"],
        "Train Edge Loss": history["train_edge"],
        "Val Loss": history["val_loss"],
        "Dice": history["dice"],
        "IoU": history["iou"],
        "Acc": history["acc"],
        "Edge Dice": history["edge_dice"],
        "LR": history["lr"],
    }).to_excel(os.path.join(log_dir, "training_log.xlsx"), index=False)

    return history


def plot_training_curves(history, out_path, title=""):
    """Plot training curves: Train Loss, Val Loss, Val Dice, Val IoU, and Val Acc."""
    xs = list(range(1, len(history["train_loss"]) + 1))
    curves = [("Train Loss", history["train_loss"]), ("Val Loss", history["val_loss"]),
              ("Val Dice", history["dice"]), ("Val IoU", history["iou"])]
    if "acc" in history and any(v > 0 for v in history["acc"]):
        curves.append(("Val Acc", history["acc"]))

    n_plots = len(curves)
    plt.figure(figsize=(4.5 * n_plots, 4.5))
    for i, (name, values) in enumerate(curves):
        plt.subplot(1, n_plots, i + 1)
        plt.plot(xs, values, marker="o")
        plt.xlabel("Epoch")
        plt.title(f"{name} {title}".strip())
        plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# Qualitative Visualization
# Panels: Original Image | Ground Truth | Ours | Structural Guidance Map | SGE Edge Map

class GuidanceHook:
    """Capture the 16-channel HR-SGE guidance tensor via a forward hook without modifying SGAH.py."""

    def __init__(self, model):
        self.feat = None
        sge_module = getattr(model, "sge", None)
        target = getattr(sge_module, "out_guidance", getattr(sge_module, "guidance_head", None))
        if target is not None:
            self.handle = target.register_forward_hook(self._hook)
        else:
            self.handle = None

    def _hook(self, module, inputs, output):
        self.feat = output.detach()

    def remove(self):
        if self.handle is not None:
            self.handle.remove()


def denormalize(img_tensor):
    """Convert an ImageNet-normalized (3, H, W) tensor to an (H, W, 3) numpy array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (img_tensor.cpu() * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).numpy()


def guidance_to_map(guidance, size):
    """
    Compress the 16-channel structural guidance tensor into a single grayscale map
    by bilinear upsampling, channel-wise mean absolute magnitude, and min-max normalization.
    """
    if guidance is None:
        return np.zeros(size, dtype=np.float32)
    g = F.interpolate(guidance, size=size, mode="bilinear", align_corners=False)
    g = g.abs().mean(dim=1)[0]
    return ((g - g.min()) / (g.max() - g.min() + 1e-8)).cpu().numpy()


@torch.no_grad()
def save_qualitative(model, dataset, device, out_dir, num_samples, thr=0.5):
    """Save qualitative comparison grids and individual panels for selected test samples."""
    if num_samples <= 0 or len(dataset) == 0:
        return

    ind_dir = os.path.join(out_dir, "qualitative")
    os.makedirs(ind_dir, exist_ok=True)

    model.eval()
    hook = GuidanceHook(model)

    n = min(num_samples, len(dataset))
    idxs = np.unique(np.linspace(0, len(dataset) - 1, n).astype(int))
    names = dataset.file_names

    titles = ["Original Image", "Ground Truth", "Ours",
              "Structural Guidance Map (Proposed)", "SGE Edge Map"]

    fig, axes = plt.subplots(len(idxs), 5, figsize=(16, 3.2 * len(idxs)))
    if len(idxs) == 1:
        axes = axes[None, :]

    try:
        for row, idx in enumerate(idxs):
            img, mask, _ = dataset[int(idx)]

            seg_logits, edge_logits = model(img.unsqueeze(0).to(device))

            pred = (torch.sigmoid(seg_logits)[0, 0] > thr).cpu().numpy().astype(np.float32)
            edge = torch.sigmoid(edge_logits)[0, 0].cpu().numpy()
            gmap = guidance_to_map(hook.feat, seg_logits.shape[2:])

            panels = [denormalize(img), mask[0].numpy(), pred, gmap, edge]
            suffixes = ["image", "gt", "pred", "guidance", "edge"]

            stem = os.path.splitext(os.path.basename(names[int(idx)]))[0]

            for col, (panel, suf) in enumerate(zip(panels, suffixes)):
                ax = axes[row, col]
                if col == 0:
                    ax.imshow(panel)
                    plt.imsave(os.path.join(ind_dir, f"{stem}_{suf}.png"), panel)
                else:
                    ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
                    plt.imsave(os.path.join(ind_dir, f"{stem}_{suf}.png"),
                               panel, cmap="gray", vmin=0, vmax=1)
                ax.axis("off")
                if row == 0:
                    ax.set_title(titles[col], fontsize=11)
    finally:
        hook.remove()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "qualitative_comparison.png"), dpi=200)
    plt.close()


@torch.no_grad()
def save_all_predictions(model, loader, names, device, out_dir, thr=0.5):
    """Save binary prediction masks for all test images."""
    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    k = 0
    for imgs, _, _ in loader:
        preds = (torch.sigmoid(model(imgs.to(device))[0]) > thr).cpu().numpy()[:, 0]
        for p in preds:
            stem = os.path.splitext(os.path.basename(names[k]))[0]
            plt.imsave(os.path.join(out_dir, f"{stem}_pred.png"),
                       p.astype(np.float32), cmap="gray", vmin=0, vmax=1)
            k += 1


# Single Fold / Split Execution

def run_one(hp, train_e, val_e, test_e, aug_sets, eval_sets, device, out_dir, seed, tag, compute_pq,
            resume_fold_dir=None):
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)

    train_ds = PooledDataset(train_e, aug_sets)
    val_ds = PooledDataset(val_e, eval_sets)
    test_ds = PooledDataset(test_e, eval_sets)

    print(f"\n[{tag}] Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    for name, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        with open(os.path.join(out_dir, f"{name}_files.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(ds.file_names))

    pin = torch.cuda.is_available()
    nw = hp["num_workers"]
    g = torch.Generator()
    g.manual_seed(seed)

    common = dict(batch_size=hp["batch_size"], num_workers=nw, pin_memory=pin,
                  worker_init_fn=seed_worker, persistent_workers=nw > 0)

    train_loader = DataLoader(train_ds, shuffle=True, generator=g, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    model_kwargs = dict(num_classes=hp["num_classes"],
                        input_channels=hp["input_channels"],
                        pretrained=hp["pretrained"])
    deep_sup = hp.get("deep_supervision", False)
    try:
        model = ModelClass(deep_supervision=deep_sup, **model_kwargs).to(device)
    except TypeError:
        model = ModelClass(**model_kwargs).to(device)

    criterion = SGAHLoss(hp["seg_weight"], hp["edge_weight"],
                         use_boundary_loss=hp.get("use_boundary_loss", False))

    resume_ckpt = None
    start_epoch = 1
    prev_history = None

    if resume_fold_dir and os.path.isdir(resume_fold_dir):
        prev_best = os.path.join(resume_fold_dir, "SGAH_best.pth")
        if not os.path.exists(prev_best):
            prev_best = os.path.join(resume_fold_dir, "SGDNet_best.pth")
        prev_log = os.path.join(resume_fold_dir, "logs", "training_log.txt")
        if os.path.exists(prev_best) and os.path.exists(prev_log):
            prev_history = parse_training_log(prev_log)
            completed_epochs = len(prev_history["dice"]) if prev_history else 0

            if completed_epochs >= hp["epochs"]:
                print(f"[{tag}] Fold already completed {completed_epochs}/{hp['epochs']} epochs.")
                best_path = os.path.join(out_dir, "SGAH_best.pth")
                if os.path.abspath(resume_fold_dir) != os.path.abspath(out_dir):
                    shutil.copy(prev_best, best_path)
                    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
                    shutil.copy(prev_log, os.path.join(out_dir, "logs", "training_log.txt"))

                print(f"[{tag}] Evaluating test split using completed checkpoint...")
                model.load_state_dict(torch.load(best_path, map_location=device))
                res = evaluate(model, test_loader, criterion, device, compute_hd95=True, compute_pq=compute_pq,
                               use_tta=hp.get("tta", False), thr=hp.get("threshold", 0.5))

                test = {
                    "dice": np.array(res["dice"]) * 100,
                    "iou": np.array(res["iou"]) * 100,
                    "acc": np.array(res["acc"]) * 100,
                    "edge_dice": np.array(res["edge_dice"]) * 100,
                    "hd95": np.array(res["hd95"]),
                }
                if compute_pq:
                    test["pq"] = np.array(res["pq"]) * 100

                best_dice = max(prev_history["dice"])
                best_epoch = prev_history["dice"].index(best_dice) + 1
                history = {
                    "best_epoch": best_epoch,
                    "best_dice": best_dice,
                    "best_path": best_path,
                    "time": 0.0,
                    "train_loss": prev_history["train_loss"],
                    "val_loss": prev_history["val_loss"]
                }
                save_qualitative(model, test_ds, device, out_dir, hp["num_vis"],
                                 thr=hp.get("threshold", 0.5))
                if hp["save_all_preds"]:
                    save_all_predictions(model, test_loader, test_ds.file_names, device,
                                         os.path.join(out_dir, "predictions"),
                                         thr=hp.get("threshold", 0.5))
                return {"history": history, "test": test, "files": test_ds.file_names}

            elif completed_epochs > 0:
                # Resume partially completed fold
                start_epoch = completed_epochs + 1
                resume_ckpt = prev_best
                print(f"[{tag}] Found interrupted run ({completed_epochs}/{hp['epochs']} epochs). Resuming from epoch {start_epoch}.")
                os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
                shutil.copy(prev_log, os.path.join(out_dir, "logs", "training_log.txt"))

    history = train_model(model, train_loader, val_loader, device, hp, out_dir, tag,
                          resume_ckpt=resume_ckpt, start_epoch=start_epoch, prev_history=prev_history)
    plot_training_curves(history, os.path.join(out_dir, "training_curves.png"))

    # Evaluate test split using the best validation checkpoint
    print(f"\n[{tag}] Evaluating test split with checkpoint from epoch {history['best_epoch']}...")
    model.load_state_dict(torch.load(history["best_path"], map_location=device))

    res = evaluate(model, test_loader, criterion, device, compute_hd95=True, compute_pq=compute_pq,
                   use_tta=hp.get("tta", False), thr=hp.get("threshold", 0.5))

    # Report Dice/IoU/Acc/PQ as percentages; keep HD95 in pixels
    test = {
        "dice": np.array(res["dice"]) * 100,
        "iou": np.array(res["iou"]) * 100,
        "acc": np.array(res["acc"]) * 100,
        "edge_dice": np.array(res["edge_dice"]) * 100,
        "hd95": np.array(res["hd95"]),
    }
    if compute_pq:
        test["pq"] = np.array(res["pq"]) * 100

    # Save qualitative comparison panels
    save_qualitative(model, test_ds, device, out_dir, hp["num_vis"],
                     thr=hp.get("threshold", 0.5))

    if hp["save_all_preds"]:
        save_all_predictions(model, test_loader, test_ds.file_names, device,
                             os.path.join(out_dir, "predictions"),
                             thr=hp.get("threshold", 0.5))

    return {"history": history, "test": test, "files": test_ds.file_names}


# Result Aggregation and Table Export

def summarize(fold_results, metrics):
    """
    Aggregate metrics across folds (or test images for single-split runs):
        mean     : mean across folds (or across test images for single split)
        std_fold : standard deviation across folds (None for single split)
        std_img  : standard deviation across all pooled test images
    """
    out = {}
    for m in metrics:
        fold_means = [float(np.nanmean(r["test"][m])) for r in fold_results]
        pooled = np.concatenate([r["test"][m] for r in fold_results])
        out[m] = {
            "mean": float(np.mean(fold_means)),
            "std_fold": float(np.std(fold_means)) if len(fold_means) > 1 else None,
            "std_img": float(np.nanstd(pooled)),
        }
    return out


def fmt(stat, use_fold_std, nd=2):
    """Format metric as 'mean ± std' across folds when applicable, otherwise 'mean'."""
    if use_fold_std and stat["std_fold"] is not None:
        return f"{stat['mean']:.{nd}f} ± {stat['std_fold']:.{nd}f}"
    return f"{stat['mean']:.{nd}f}"


def df_to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build_paper_table(dataset_name, run_name, summ, use_fold_std, params_m, gflops):
    """Build benchmark summary table with Dice, IoU, Acc, PQ (if enabled), and HD95."""
    has_pq = "pq" in summ
    if dataset_name == "isic2018":
        caption = "Table 2: Performance on ISIC 2018 (5-Fold CV)"
        row = {
            "Methods": run_name,
            "Params (M)": f"{params_m:.2f}",
            "GFLOPs": f"{gflops:.2f}" if gflops is not None else "N/A",
            "Dice ↑": fmt(summ["dice"], use_fold_std),
            "IoU ↑": fmt(summ["iou"], use_fold_std),
            "Acc ↑": fmt(summ["acc"], use_fold_std),
        }
        if has_pq:
            row["PQ ↑"] = fmt(summ["pq"], use_fold_std)
        row["HD95 ↓"] = fmt(summ["hd95"], use_fold_std)
    elif dataset_name == "cross_dataset":
        caption = "Table 1: Performance on ISIC 2016 -> PH2"
        row = {
            "Methods": run_name,
            "Dice ↑": fmt(summ["dice"], False),
            "IoU ↑": fmt(summ["iou"], False),
            "Acc ↑": fmt(summ["acc"], False),
        }
        if has_pq:
            row["PQ ↑"] = fmt(summ["pq"], False)
        row["HD95 ↓"] = fmt(summ["hd95"], False)
    else:  # conic
        caption = "Table 3: Performance on CoNIC"
        row = {
            "Methods": run_name,
            "Dice ↑": fmt(summ["dice"], False),
            "IoU ↑": fmt(summ["iou"], False),
            "Acc ↑": fmt(summ["acc"], False),
            "PQ ↑": fmt(summ["pq"], False),
            "HD95 ↓": fmt(summ["hd95"], False),
        }

    return caption, pd.DataFrame([row])


def write_results(out_dir, dataset_name, run_name, fold_results, hp, kfold, params_m, gflops, compute_pq):
    metrics = ["dice", "iou", "acc", "hd95", "edge_dice"] + (["pq"] if compute_pq else [])
    summ = summarize(fold_results, metrics)
    use_fold_std = kfold > 1

    caption, paper_df = build_paper_table(dataset_name, run_name, summ, use_fold_std, params_m, gflops)

    # Ablation summary row: Method | lambda | Dice | IoU | Acc | HD95
    ablation_df = pd.DataFrame([{
        "Method": run_name,
        "λ (edge_weight)": hp["edge_weight"],
        "Dice ↑": fmt(summ["dice"], use_fold_std),
        "IoU ↑": fmt(summ["iou"], use_fold_std),
        "Acc ↑": fmt(summ["acc"], use_fold_std),
        "HD95 ↓": fmt(summ["hd95"], use_fold_std),
    }])

    display = {"dice": "Dice (%)", "iou": "IoU (%)", "acc": "Acc (%)", "hd95": "HD95 (px)",
               "edge_dice": "Edge Dice (%)", "pq": "PQ (%)"}
    extra_rows = [{
        "Metric": display[m],
        "Mean": round(summ[m]["mean"], 4),
        "Std (between folds)": None if summ[m]["std_fold"] is None else round(summ[m]["std_fold"], 4),
        "Std (between images)": round(summ[m]["std_img"], 4),
    } for m in metrics]
    extra_rows.append({"Metric": "Params (M)", "Mean": round(params_m, 4)})
    if gflops is not None:
        extra_rows.append({"Metric": "GFLOPs", "Mean": round(gflops, 4)})
    extra_df = pd.DataFrame(extra_rows)

    # Per-image results across folds
    per_img = []
    for f, r in enumerate(fold_results):
        d = {"Fold": f + 1, "File": r["files"]}
        d.update({display[m]: r["test"][m] for m in metrics})
        per_img.append(pd.DataFrame(d))
    per_img_df = pd.concat(per_img, ignore_index=True)

    # Per-fold summary
    per_fold_df = pd.DataFrame([{
        "Fold": f + 1,
        "Best_Epoch": r["history"]["best_epoch"],
        "Val_Dice (best, %)": round(r["history"]["best_dice"] * 100, 2),
        "Train_Time(s)": round(r["history"]["time"], 1),
        **{display[m]: round(float(np.nanmean(r["test"][m])), 2) for m in metrics},
    } for f, r in enumerate(fold_results)])

    with pd.ExcelWriter(os.path.join(out_dir, "paper_results.xlsx")) as writer:
        paper_df.to_excel(writer, sheet_name="Paper_Table", index=False)
        ablation_df.to_excel(writer, sheet_name="Ablation_Row", index=False)
        extra_df.to_excel(writer, sheet_name="Extra_Metrics", index=False)
        per_fold_df.to_excel(writer, sheet_name="Per_Fold", index=False)
        per_img_df.to_excel(writer, sheet_name="Per_Image", index=False)

    with open(os.path.join(out_dir, "paper_table.md"), "w", encoding="utf-8") as f:
        f.write(f"**{caption}**\n\n{df_to_markdown(paper_df)}\n\n")
        f.write(f"**Ablation row (Table 4/5/7 format)**\n\n{df_to_markdown(ablation_df)}\n\n")
        f.write(f"**Extra metrics**\n\n{df_to_markdown(extra_df.fillna(''))}\n")

    return caption, paper_df, ablation_df, summ


# Command-Line Arguments

def parse_args():
    p = argparse.ArgumentParser(description="Train and evaluate SGAH using config.yaml")

    p.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Path to config.yaml")
    p.add_argument("--output", type=str, default="outputs", help="Output directory")

    # Config overrides
    p.add_argument("--dataset", type=str, default=None, choices=list(DATASET_TO_DIR_KEY),
                   help="Dataset name override")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--edge-weight", type=float, default=None,
                   help="Auxiliary boundary loss weight (lambda) override")

    # Evaluation and logging options
    p.add_argument("--kfold", type=int, default=None,
                   help="K-fold CV (5 for isic2018, 0 for standard split)")
    p.add_argument("--run-name", type=str, default="SGAH (Ours)",
                   help="Method name displayed in results tables")
    p.add_argument("--num-vis", type=int, default=8, help="Number of qualitative samples to save")
    p.add_argument("--save-all-preds", action="store_true", help="Save predictions for all test images")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume-dir", type=str, default=None,
                   help="Path to a previous run directory to resume interrupted or remaining folds")
    p.add_argument("--model", type=str, default=None,
                   help="Model module override (default: SGAH)")
    p.add_argument("--tta", action="store_true",
                   help="Enable 4-view flip Test-Time Augmentation (TTA) during test evaluation")
    p.add_argument("--deep-supervision", action="store_true",
                   help="Enable multi-level auxiliary deep supervision (disabled by default)")
    p.add_argument("--no-deep-supervision", action="store_true",
                   help="Disable multi-level auxiliary deep supervision")
    p.add_argument("--use-boundary-loss", action="store_true",
                   help="Enable scale-adaptive boundary structure loss (default: BCE + Dice)")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Segmentation probability threshold (default: 0.5)")
    p.add_argument("--compute-pq", action="store_true",
                   help="Compute Panoptic Quality (PQ) on test splits (enabled automatically for CoNIC)")

    return p.parse_args()


# Main Entry Point

def main():
    args = parse_args()
    cfg = load_config(args.config)

    dataset_name = args.dataset or cfg["dataset_name"]
    if dataset_name not in DATASET_TO_DIR_KEY:
        raise ValueError(f"Invalid dataset_name '{dataset_name}'. Choose from: {list(DATASET_TO_DIR_KEY)}")

    tr, lw = cfg["training"], cfg["loss_weights"]

    # Deep supervision is disabled by default for unified single-head evaluation
    deep_sup = False
    if args.deep_supervision:
        deep_sup = True
    elif args.no_deep_supervision:
        deep_sup = False
    elif "deep_supervision" in tr:
        deep_sup = bool(tr["deep_supervision"])

    hp = {
        "epochs": args.epochs if args.epochs is not None else int(tr["epochs"]),
        "batch_size": args.batch_size if args.batch_size is not None else int(tr["batch_size"]),
        "lr": args.lr if args.lr is not None else float(tr["lr"]),
        "num_workers": int(tr["num_workers"]),
        "image_size": int(tr["image_size"]),
        "input_channels": int(tr["input_channels"]),
        "num_classes": int(tr["num_classes"]),
        "pretrained": bool(tr["pretrained"]),
        "seg_weight": float(lw["seg_weight"]),
        "edge_weight": args.edge_weight if args.edge_weight is not None else float(lw["edge_weight"]),
        "num_vis": args.num_vis,
        "save_all_preds": args.save_all_preds,
        "tta": args.tta,
        "deep_supervision": deep_sup,
        "use_boundary_loss": args.use_boundary_loss,
        "threshold": float(args.threshold),
    }

    # Allow overriding the model architecture from CLI
    global ModelClass, MODEL_SOURCE
    if args.model:
        ModelClass, MODEL_SOURCE = load_model_class(args.model)
    hp["model"] = MODEL_SOURCE

    # Sync hyperparameters from the previous run's config_used.json when resuming
    if args.resume_dir and os.path.isdir(args.resume_dir):
        prev_cfg_path = os.path.join(args.resume_dir, "config_used.json")
        if os.path.exists(prev_cfg_path):
            try:
                with open(prev_cfg_path, "r", encoding="utf-8") as f:
                    prev_cfg = json.load(f)
                prev_hp = prev_cfg.get("hyperparameters", {})
                for k in ["epochs", "lr", "edge_weight", "seg_weight", "batch_size"]:
                    if k in prev_hp and getattr(args, k, None) is None:
                        hp[k] = prev_hp[k]
                if "seed" in prev_cfg and args.seed == 42:
                    args.seed = prev_cfg["seed"]
                print(f"[Resume] Synchronized configuration from: {prev_cfg_path}")
            except Exception as e:
                print(f"[Warning] Failed to read {prev_cfg_path}: {e}")

    if hp["num_classes"] != 1:
        raise ValueError("train.py currently supports only num_classes=1 (binary segmentation).")

    # K-fold default: 5-fold CV for ISIC 2018; disabled for cross_dataset (ISIC 2016 -> PH2)
    kfold = args.kfold if args.kfold is not None else PAPER_KFOLD.get(dataset_name, 0)
    if dataset_name == "cross_dataset" and kfold > 1:
        print("[Warning] cross_dataset (ISIC2016 -> PH2) does not use k-fold; setting kfold=0.")
        kfold = 0
    if kfold == 1:
        kfold = 0

    compute_pq = (dataset_name == "conic") or args.compute_pq

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_data_dir(cfg, dataset_name)

    print("\n" + "=" * 70)
    print(f"SGAH Architecture: {MODEL_SOURCE}")
    print("=" * 70)
    print(f"Dataset     : {dataset_name}")
    print(f"Data dir    : {root}")
    print(f"Device      : {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"Epochs/BS/LR: {hp['epochs']} / {hp['batch_size']} / {hp['lr']}")
    print(f"Loss weights: seg={hp['seg_weight']}, edge={hp['edge_weight']}")
    print(f"Threshold   : {hp['threshold']}")
    print(f"Deep Sup    : {hp['deep_supervision']}")
    print(f"TTA Test    : {hp['tta']}")
    print(f"K-fold      : {kfold if kfold else 'None (standard split)'}")
    if args.resume_dir:
        print(f"Resume dir : {args.resume_dir}")
    print("=" * 70)

    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset directory not found: {root}\n"
                                f"Check data_dirs in {args.config}")

    # Output directory
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(args.output, dataset_name, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": dataset_name, "data_dir": root, "kfold": kfold,
                   "hyperparameters": hp, "seed": args.seed}, f, indent=2, ensure_ascii=False)

    # Params & GFLOPs (no pretrained weights required for profiling)
    size = hp["image_size"]
    tmp = ModelClass(num_classes=1, input_channels=hp["input_channels"], pretrained=False).to(device)
    total_params, trainable_params = count_params(tmp)
    gflops = count_gflops(tmp, device, (1, hp["input_channels"], size, size))
    del tmp
    params_m = total_params / 1e6

    gflops_txt = f"{gflops:.2f}" if gflops is not None else "N/A"
    print(f"Params: {params_m:.2f} M (trainable {trainable_params / 1e6:.2f} M) | "
          f"GFLOPs ({size}x{size}): {gflops_txt}")

    # Datasets and splits
    aug_sets, eval_sets = build_sets(root, size)

    if kfold:
        splits = make_kfold_splits(eval_sets, kfold, args.seed)
    else:
        splits = make_standard_split(eval_sets, args.seed)

    # Run folds / splits
    fold_results = []
    for f, (tr_e, va_e, te_e) in enumerate(splits):
        tag = f"Fold {f + 1}/{len(splits)}" if kfold else "Run"
        out_dir = os.path.join(run_dir, f"fold_{f + 1}") if kfold else run_dir

        resume_fold_dir = None
        if args.resume_dir and os.path.isdir(args.resume_dir):
            candidate = os.path.join(args.resume_dir, f"fold_{f + 1}") if kfold else args.resume_dir
            if os.path.isdir(candidate):
                resume_fold_dir = candidate

        fold_results.append(
            run_one(hp, tr_e, va_e, te_e, aug_sets, eval_sets, device, out_dir,
                    seed=args.seed + f, tag=tag, compute_pq=compute_pq,
                    resume_fold_dir=resume_fold_dir))

    # Aggregate and export results
    caption, paper_df, ablation_df, summ = write_results(
        run_dir, dataset_name, args.run_name, fold_results, hp, kfold, params_m, gflops, compute_pq)

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)
    print(caption)
    print(paper_df.to_string(index=False))
    print("\nAblation row (Dice / IoU / HD95):")
    print(ablation_df.to_string(index=False))
    if kfold:
        print(f"\n(± = standard deviation across {kfold} folds)")
    print(f"\nResults saved to:\n{run_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()