"""
train.py - Huấn luyện & đánh giá SGD-Net theo config.yaml

Các file cùng cấp:
    ./train.py
    ./SRNet.py       (định nghĩa SGDNet)
    ./dataset.py     (SGDNetDataset, get_transforms)
    ./config.yaml    (cấu hình dữ liệu + huấn luyện)
"""

import os
import sys
import time
import json
import random
import argparse

import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use("Agg")  # backend không cần màn hình, chỉ lưu ảnh ra file
import matplotlib.pyplot as plt

from scipy.ndimage import binary_erosion, distance_transform_edt, label

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Đảm bảo import được SRNet.py và dataset.py (cùng cấp với train.py)
# dù người dùng chạy script từ thư mục nào.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

def load_model_class(model_name: str = None):
    if model_name:
        m_lower = str(model_name).lower()
        if m_lower in ["seg_former_8", "v8", "8", "pa12", "pa_12", "pa-12", "12", "seg_former_final", "final", "seg_former_unified", "unified"]:
            try:
                from seg_former_8 import SGDNet
                return SGDNet, "seg_former_8"
            except ImportError:
                from seg_former_unified import SGDNet
                return SGDNet, "seg_former_unified"
        elif m_lower in ["seg_former_5", "v5", "5"]:
            from seg_former_5 import SGDNet
            return SGDNet, "seg_former_5"
        elif m_lower in ["seg_former_4", "v4", "4"]:
            from seg_former_4 import SGDNet
            return SGDNet, "seg_former_4"
        elif m_lower in ["srnet", "v1", "1"]:
            from SRNet import SGDNet
            return SGDNet, "SRNet"

    # Auto-detect theo độ ưu tiên seg_former_8 > seg_former_unified > seg_former_5 > seg_former_4 > SRNet
    for mod_name in ["seg_former_8", "seg_former_unified", "seg_former_5", "seg_former_4", "SRNet"]:
        try:
            mod = __import__(mod_name, fromlist=["SGDNet"])
            return getattr(mod, "SGDNet"), mod_name
        except ImportError:
            continue
    raise ImportError("Không tìm thấy file mô hình nào trong [seg_former_8.py, seg_former_unified.py, seg_former_5.py, seg_former_4.py, SRNet.py]!")

SGDNet, MODEL_SOURCE = load_model_class()
from dataset import SGDNetDataset, get_transforms     # noqa: E402


# ============================================================
# HẰNG SỐ
# ============================================================

DEFAULT_CONFIG = os.path.join(SCRIPT_DIR, "config.yaml")

# Tên dataset trong config -> khoá tương ứng trong data_dirs
DATASET_TO_DIR_KEY = {
    "conic": "conic",
    "isic2018": "isic2018",
    "cross_dataset": "isic2016_ph2",
}

# Mean/std dùng trong dataset.get_transforms -> dùng để "denormalize" khi vẽ ảnh
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Bài báo: 5-fold CV cho ISIC 2018
PAPER_KFOLD = {"isic2018": 5}

# Tỉ lệ tách validation (dùng để chọn checkpoint) khi cần tự tách
VAL_RATIO = 0.1

# Polynomial LR decay: lr_t = lr * (1 - t/T) ^ power (bài báo dùng poly decay)
POLY_POWER = 0.9


# ============================================================
# SEED
# ============================================================

def set_seed(seed=42):
    """Cố định seed để kết quả có thể tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    """Seed cho từng worker của DataLoader để augmentation (albumentations) tái lập được."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ============================================================
# ĐỌC CONFIG
# ============================================================

def load_config(path):
    """Đọc config.yaml, ghi nhớ thư mục chứa config để phân giải đường dẫn tương đối."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Không tìm thấy file config: {path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["_base_dir"] = os.path.dirname(os.path.abspath(path))
    return cfg


def resolve_data_dir(cfg, dataset_name):
    """
    Lấy đường dẫn dataset từ config. Đường dẫn tương đối được tính
    so với thư mục chứa config.yaml (không phụ thuộc nơi chạy lệnh).
    """
    key = DATASET_TO_DIR_KEY[dataset_name]
    path = cfg["data_dirs"].get(key, "")

    if not path:
        raise ValueError(f"data_dirs.{key} trong config.yaml đang để trống.")

    if not os.path.isabs(path):
        path = os.path.join(cfg["_base_dir"], path)

    return os.path.normpath(path)


# ============================================================
# DATASET (dùng SGDNetDataset của dataset.py)
# ============================================================

def get_sized_transforms(subset, image_size):
    """
    Bọc dataset.get_transforms để tôn trọng training.image_size trong config.
    Nếu image_size == 256 thì dùng nguyên get_transforms của dataset.py;
    nếu khác thì dựng lại pipeline giống hệt nhưng đổi kích thước Resize.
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
    Với mỗi subset có sẵn (train/val/test) tạo 2 phiên bản:
        aug_sets : có augmentation (dùng để train)
        eval_sets: không augmentation (dùng để val/test)
    """
    aug_sets, eval_sets = {}, {}

    for subset in ("train", "val", "test"):
        sub_dir = os.path.join(root, subset)
        if not os.path.isdir(os.path.join(sub_dir, "images")):
            continue

        for need in ("masks", "boundaries"):
            if not os.path.isdir(os.path.join(sub_dir, need)):
                raise FileNotFoundError(f"Thiếu thư mục: {os.path.join(sub_dir, need)}")

        a = SGDNetDataset(root, subset=subset, transform=get_sized_transforms("train", image_size))
        e = SGDNetDataset(root, subset=subset, transform=get_sized_transforms("val", image_size))

        # os.listdir không đảm bảo thứ tự -> sắp xếp để tái lập được (2 bản phải cùng thứ tự)
        a.file_names.sort()
        e.file_names.sort()

        aug_sets[subset] = a
        eval_sets[subset] = e

    if not eval_sets:
        raise FileNotFoundError(f"Không tìm thấy train/val/test/images trong: {root}")

    return aug_sets, eval_sets


class PooledDataset(Dataset):
    """
    Dataset "gộp": danh sách entries = [(subset, idx), ...] trỏ vào các SGDNetDataset gốc.
    Nhờ vậy có thể trộn ảnh từ train/val/test để chia k-fold mà không cần sửa dataset.py.
    """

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
    """Split có sẵn train/val/test. Nếu thiếu val thì tách VAL_RATIO từ train."""
    if "train" not in sets or "test" not in sets:
        raise FileNotFoundError("Cần tối thiểu thư mục train/ và test/ trong dataset.")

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
        print(f"[Split] Không có val/ -> tách {n_val} ảnh từ train làm validation.")

    return [(train_e, val_e, test_e)]


def make_kfold_splits(sets, k, seed):
    """
    K-fold CV trên toàn bộ ảnh (gộp train+val+test).
    Mỗi fold: 1 phần làm test, phần còn lại chia 90% train / 10% val (val chỉ để chọn checkpoint).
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


# ============================================================
# ĐỘ PHỨC TẠP MÔ HÌNH (Params, GFLOPs) - cột của Table 2
# ============================================================

def count_params(model):
    """Trả về (tổng số tham số, số tham số huấn luyện được)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_gflops(model, device, input_size):
    """
    Tính GFLOPs (FLOPs = 2 x MACs) cho 1 ảnh.

    Dùng torch.utils.flop_counter (đếm ở mức phép toán aten) thay cho thop, vì thop chỉ
    đếm các nn.Module nên BỎ SÓT F.conv2d (Sobel trong SGE) và einsum (SGDC).
    Nếu PyTorch < 2.1 thì dùng thop (số liệu thấp hơn thực tế). Trả về None nếu không tính được.
    """
    model.eval()
    dummy = torch.randn(*input_size).to(device)

    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(dummy)
        return fc.get_total_flops() / 1e9
    except Exception as e:
        print(f"[GFLOPs] FlopCounterMode không dùng được ({e}), thử thop...")

    try:
        from thop import profile

        with torch.no_grad():
            macs, _ = profile(model, inputs=(dummy,), verbose=False)
        return macs * 2 / 1e9
    except Exception as e:
        print(f"[GFLOPs] Không tính được GFLOPs: {e}")
        return None


# ============================================================
# LOSS (Eq. 5): L_total = w_seg * L_seg + w_edge * L_edge
#   L_seg  = BCE + Dice   (mask phân vùng)
#   L_edge = Dice         (bản đồ viền của SGE vs mask viền chuẩn)
# Trọng số lấy từ config.yaml -> loss_weights.
# ============================================================

def dice_loss_from_logits(logits, targets, smooth=1.0):
    """Dice loss tính theo từng ảnh rồi lấy trung bình. logits: (B,1,H,W)."""
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + smooth) / (denom + smooth)
    return 1.0 - dice.mean()


def multi_scale_boundary_structure_loss(logits, masks):
    """
    Scale-Adaptive Multi-Scale Structure IoU Loss (Bản 10):
    Giải quyết triệt để xung đột kích thước giữa tế bào vi mô CoNIC (8-15px)
    và khối u da ISIC (100-200px).
    - diff3: kernel 3x3 bắt trọn 1-pixel ranh giới ngăn cách giữa các tế bào CoNIC mà không làm dính chùm.
    - diff7: kernel 7x7 bắt vùng chuyển tiếp trung gian.
    - diff15: kernel 15x15 bao bọc vùng rìa mờ của khối u da ISIC.
    Tổng hệ số biên đạt tối đa 5.0 (1.0 + 1.5 + 1.5 + 1.0) bảo toàn sức mạnh tối ưu ranh giới của Bản 9.
    """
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


class SGDNetLoss(nn.Module):
    """
    Hàm mất mát chính thức Bản 8 (BCE + Dice kết hợp Decoupled Deep Supervision):
    1. Đầu ra chính (out): BCE + Dice chuẩn mực (nnU-Net & bài báo gốc shi26a)
       đã được kiểm chứng thực nghiệm đạt 82.98% Dice trên CoNIC và 90.53% trên ISIC 2018.
    2. Các nhánh phụ (aux3, aux2): Giám sát sâu đa tầng với trọng số (0.3, 0.2)
       giúp gradient truyền thẳng vào các tầng giải mã sâu, tăng cường khả năng tổng quát hóa.
    3. SGE Edge Loss: Dice + 0.5 * BCE.
    """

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


# ============================================================
# CÁC CHỈ SỐ ĐÁNH GIÁ: Dice, IoU, HD95, PQ
# ============================================================

@torch.no_grad()
def batch_dice_iou(logits, targets, thr=0.5, eps=1e-6):
    """Dice, IoU và Pixel Accuracy tính riêng cho TỪNG ẢNH trong batch. Trả về 3 tensor shape (B,)."""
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
    HD95 (95th-percentile Hausdorff Distance, đơn vị pixel) cho 1 cặp mask nhị phân.

    Lấy tập điểm biên của pred và gt, tính khoảng cách từ mỗi điểm biên của mask này
    tới biên gần nhất của mask kia (2 chiều), gộp lại rồi lấy phân vị 95 (giống MedPy).

    Trường hợp đặc biệt:
        - cả pred và gt đều rỗng  -> 0
        - chỉ một trong hai rỗng  -> max_dist (đường chéo ảnh) làm mức phạt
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
    Panoptic Quality (PQ) cho 1 anh, dung cho CoNIC (Table 3).
    Cai tien SOTA: Tan dung ban do vien tu SGE ket hop Watershed
    de tach roi cac te bao bi dinh chum!
    """
    pred_mask = pred.astype(bool)
    gt_lab, n_g = label(gt.astype(bool))

    if edge is not None:
        # Ngưỡng tách biên tối ưu: 0.80 bảo toàn marker tâm tế bào và tách rời triệt để tế bào dính chùm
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

    # Ma trận đếm số pixel giao nhau giữa từng cặp (GT instance, pred instance)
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


# ============================================================
# ĐÁNH GIÁ (validation và test)
# ============================================================

@torch.no_grad()
def evaluate(model, loader, criterion, device, compute_hd95=False, compute_pq=False, use_tta=False, thr=0.5):
    """
    Chạy mô hình trên 1 loader, trả về dict gồm:
        loss       : loss trung bình theo ảnh
        dice, iou  : list theo từng ảnh (đánh giá trên mask phân vùng)
        edge_dice  : list Dice của bản đồ viền SGE so với mask viền chuẩn
        hd95, pq   : list theo từng ảnh (chỉ khi bật cờ tương ứng)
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


# ============================================================
# TRAIN
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, scheduler,
                    device, epoch, epochs, tag):
    model.train()

    running = {"loss": 0.0, "seg": 0.0, "edge": 0.0}
    loop = tqdm(loader, desc=f"{tag} Epoch {epoch}/{epochs}")

    for imgs, masks, bounds in loop:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        bounds = bounds.to(device, non_blocking=True)

        # SGDNet trả về (mask phân vùng, bản đồ viền) đều ở dạng logits
        seg_logits, edge_logits = model(imgs)

        loss, l_seg, l_edge = criterion(seg_logits, edge_logits, masks, bounds)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # Poly LR cập nhật theo từng iteration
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
    """Đọc file training_log.txt để phục hồi lịch sử huấn luyện khi resume."""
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
        print(f"[Cảnh báo] Lỗi khi đọc log {log_path}: {e}")
        return None


def train_model(model, train_loader, val_loader, device, hp, out_dir, tag,
                resume_ckpt=None, start_epoch=1, prev_history=None):
    """
    Huấn luyện theo bài báo: Adam + polynomial LR decay.
    Checkpoint tốt nhất được chọn theo Dice trên tập validation.
    Hỗ trợ resume từ checkpoint và epoch chỉ định.
    """
    epochs = hp["epochs"]
    model.to(device)

    best_path = os.path.join(out_dir, "SGDNet_best.pth")
    if resume_ckpt and os.path.exists(resume_ckpt):
        model.load_state_dict(torch.load(resume_ckpt, map_location=device))
        print(f"[{tag}] Đã nạp checkpoint resume từ: {resume_ckpt}")
        if os.path.abspath(resume_ckpt) != os.path.abspath(best_path):
            import shutil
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

    criterion = SGDNetLoss(hp["seg_weight"], hp["edge_weight"],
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

        # Validation: HD95/PQ chỉ tính ở bước test cuối để tiết kiệm thời gian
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

    # Log dạng Excel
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
    """Đường cong huấn luyện: Train Loss | Val Loss | Val Dice | Val IoU | Val Acc."""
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


# ============================================================
# HÌNH ĐỊNH TÍNH (giống Fig. 2 của bài báo)
# Cột: Original Image | Ground Truth | Ours | Structural Guidance Map | SGE Edge Map
# (Các cột baseline CTO trong bài báo không tái tạo được vì không có mô hình CTO.)
# ============================================================

class GuidanceHook:
    """
    Bắt đầu ra của SGE.out_guidance (bản đồ hướng dẫn cấu trúc đa kênh, 16 kênh) bằng
    forward hook, để không phải sửa SRNet.py.
    """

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
    """Tensor (3,H,W) đã Normalize ImageNet -> ndarray (H,W,3) trong [0,1] để hiển thị."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (img_tensor.cpu() * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).numpy()


def guidance_to_map(guidance, size):
    """
    Nén bản đồ hướng dẫn 16 kênh thành 1 ảnh xám để hiển thị: phóng về kích thước ảnh,
    lấy trung bình trị tuyệt đối theo kênh, chuẩn hoá min-max về [0,1].
    (Bài báo không nói cách vẽ chính xác cột "Structural Guidance Map" nên đây là cách gần đúng.)
    """
    if guidance is None:
        return np.zeros(size, dtype=np.float32)
    g = F.interpolate(guidance, size=size, mode="bilinear", align_corners=False)
    g = g.abs().mean(dim=1)[0]
    return ((g - g.min()) / (g.max() - g.min() + 1e-8)).cpu().numpy()


@torch.no_grad()
def save_qualitative(model, dataset, device, out_dir, num_samples, thr=0.5):
    """
    Lưu (1) hình ghép kiểu Fig. 2 và (2) từng ảnh riêng lẻ của các mẫu được chọn (đều trên tập test).
    """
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
    """Lưu mask dự đoán (0/255) của TOÀN BỘ ảnh test."""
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


# ============================================================
# CHẠY 1 LẦN HUẤN LUYỆN + ĐÁNH GIÁ (1 fold, hoặc split có sẵn)
# ============================================================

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
    deep_sup = hp.get("deep_supervision", True)
    try:
        model = SGDNet(deep_supervision=deep_sup, **model_kwargs).to(device)
    except TypeError:
        model = SGDNet(**model_kwargs).to(device)

    criterion = SGDNetLoss(hp["seg_weight"], hp["edge_weight"],
                           use_boundary_loss=hp.get("use_boundary_loss", False))

    resume_ckpt = None
    start_epoch = 1
    prev_history = None

    if resume_fold_dir and os.path.isdir(resume_fold_dir):
        prev_best = os.path.join(resume_fold_dir, "SGDNet_best.pth")
        prev_log = os.path.join(resume_fold_dir, "logs", "training_log.txt")
        if os.path.exists(prev_best) and os.path.exists(prev_log):
            prev_history = parse_training_log(prev_log)
            completed_epochs = len(prev_history["dice"]) if prev_history else 0

            if completed_epochs >= hp["epochs"]:
                # Fold đã hoàn thành đầy đủ từ trước
                print(f"[{tag}] Fold đã hoàn thành đầy đủ {completed_epochs}/{hp['epochs']} epochs từ trước!")
                best_path = os.path.join(out_dir, "SGDNet_best.pth")
                if os.path.abspath(resume_fold_dir) != os.path.abspath(out_dir):
                    import shutil
                    shutil.copy(prev_best, best_path)
                    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
                    shutil.copy(prev_log, os.path.join(out_dir, "logs", "training_log.txt"))

                print(f"[{tag}] Đang đánh giá TEST bằng checkpoint hoàn thành...")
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
                # Fold đang chạy dở
                start_epoch = completed_epochs + 1
                resume_ckpt = prev_best
                print(f"[{tag}] Phát hiện chạy dở {completed_epochs}/{hp['epochs']} epochs. RESUME từ epoch {start_epoch}!")
                import shutil
                os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
                shutil.copy(prev_log, os.path.join(out_dir, "logs", "training_log.txt"))

    history = train_model(model, train_loader, val_loader, device, hp, out_dir, tag,
                          resume_ckpt=resume_ckpt, start_epoch=start_epoch, prev_history=prev_history)
    plot_training_curves(history, os.path.join(out_dir, "training_curves.png"))

    # ---- Đánh giá test bằng checkpoint tốt nhất (theo val Dice) ----
    print(f"\n[{tag}] Đánh giá TEST bằng checkpoint epoch {history['best_epoch']}...")
    model.load_state_dict(torch.load(history["best_path"], map_location=device))

    res = evaluate(model, test_loader, criterion, device, compute_hd95=True, compute_pq=compute_pq,
                   use_tta=hp.get("tta", False), thr=hp.get("threshold", 0.5))

    # Dice/IoU/Acc/PQ đổi sang %, HD95 giữ đơn vị pixel (như bài báo)
    test = {
        "dice": np.array(res["dice"]) * 100,
        "iou": np.array(res["iou"]) * 100,
        "acc": np.array(res["acc"]) * 100,
        "edge_dice": np.array(res["edge_dice"]) * 100,
        "hd95": np.array(res["hd95"]),
    }
    if compute_pq:
        test["pq"] = np.array(res["pq"]) * 100

    # ---- Hình định tính kiểu Fig. 2 ----
    save_qualitative(model, test_ds, device, out_dir, hp["num_vis"],
                     thr=hp.get("threshold", 0.5))

    if hp["save_all_preds"]:
        save_all_predictions(model, test_loader, test_ds.file_names, device,
                             os.path.join(out_dir, "predictions"),
                             thr=hp.get("threshold", 0.5))

    return {"history": history, "test": test, "files": test_ds.file_names}


# ============================================================
# TỔNG HỢP KẾT QUẢ & XUẤT BẢNG GIỐNG BÀI BÁO
# ============================================================

def summarize(fold_results, metrics):
    """
    Với mỗi chỉ số trả về:
        mean     : trung bình (qua các fold nếu có k-fold, ngược lại qua các ảnh test)
        std_fold : độ lệch chuẩn giữa các fold (None nếu chỉ có 1 lần chạy)
        std_img  : độ lệch chuẩn giữa các ảnh test (gộp mọi fold)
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
    """'91.41 ± 0.24' khi có std giữa các fold (như Table 2), ngược lại chỉ in mean."""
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
    """Bảng đúng cột của bài báo kèm đầy đủ các chỉ số: Acc, PQ, HD95."""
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

    # Hàng ablation kiểu Table 4/5/7: Method | Dice | IoU | Acc | HD95 (+ λ)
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

    # Kết quả từng ảnh (kèm fold)
    per_img = []
    for f, r in enumerate(fold_results):
        d = {"Fold": f + 1, "File": r["files"]}
        d.update({display[m]: r["test"][m] for m in metrics})
        per_img.append(pd.DataFrame(d))
    per_img_df = pd.concat(per_img, ignore_index=True)

    # Kết quả từng fold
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


# ============================================================
# THAM SỐ DÒNG LỆNH
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(description="Train SGD-Net theo config.yaml")

    p.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Path to config.yaml")
    p.add_argument("--output", type=str, default="outputs", help="Output directory")

    # Ghi de config
    p.add_argument("--dataset", type=str, default=None, choices=list(DATASET_TO_DIR_KEY),
                   help="Dataset name override")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--edge-weight", type=float, default=None,
                   help="Edge loss weight override")

    # Danh gia / xuat ket qua
    p.add_argument("--kfold", type=int, default=None,
                   help="K-fold CV (5 for isic2018, 0 for standard split)")
    p.add_argument("--run-name", type=str, default="SGD-Net (Proposed)",
                   help="Method name displayed in results table")
    p.add_argument("--num-vis", type=int, default=8, help="Number of qualitative samples")
    p.add_argument("--save-all-preds", action="store_true", help="Save predictions for all test images")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume-dir", type=str, default=None,
                   help="Path to previous run directory to resume interrupted or remaining folds")
    p.add_argument("--model", type=str, default=None,
                   help="Model version override: '8', 'PA12', 'seg_former_8', 'seg_former_5', 'seg_former_4', 'SRNet'")
    p.add_argument("--tta", action="store_true",
                   help="Enable Test-Time Augmentation (TTA) during test evaluation")
    p.add_argument("--deep-supervision", action="store_true",
                   help="Enable multi-level Deep Supervision (mặc định TẮT cho Bản 8 để đạt Dice tối đa)")
    p.add_argument("--no-deep-supervision", action="store_true",
                   help="Disable multi-level Deep Supervision")
    p.add_argument("--use-boundary-loss", action="store_true",
                   help="Enable Scale-Adaptive Boundary Structure Loss (mặc định dùng BCE + Dice)")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Segmentation probability threshold (default: 0.5)")
    p.add_argument("--compute-pq", action="store_true",
                   help="Tính toán Panoptic Quality (PQ) cho toàn bộ dataset (mặc định luôn tự bật cho CoNIC)")

    return p.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()
    cfg = load_config(args.config)

    dataset_name = args.dataset or cfg["dataset_name"]
    if dataset_name not in DATASET_TO_DIR_KEY:
        raise ValueError(f"dataset_name '{dataset_name}' không hợp lệ. Chọn: {list(DATASET_TO_DIR_KEY)}")

    tr, lw = cfg["training"], cfg["loss_weights"]

    # Deep supervision: mặc định TẮT theo Bản 8 nguyên gốc để đạt Dice tối đa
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

    # Cho phép ghi đè kiến trúc mô hình từ dòng lệnh
    global SGDNet, MODEL_SOURCE
    if args.model:
        SGDNet, MODEL_SOURCE = load_model_class(args.model)
    hp["model"] = MODEL_SOURCE

    # Tự động đồng bộ hyperparameters từ config_used.json của run trước nếu có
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
                print(f"[RESUME] Đã đồng bộ cấu hình từ: {prev_cfg_path}")
            except Exception as e:
                print(f"[Cảnh báo] Không thể đọc {prev_cfg_path}: {e}")

    if hp["num_classes"] != 1:
        raise ValueError("train.py hiện chỉ hỗ trợ num_classes=1 (phân vùng nhị phân).")

    # Số fold: ISIC2018 mặc định 5-fold theo bài báo; cross_dataset không dùng k-fold (train ISIC2016, test PH2)
    kfold = args.kfold if args.kfold is not None else PAPER_KFOLD.get(dataset_name, 0)
    if dataset_name == "cross_dataset" and kfold > 1:
        print("[Cảnh báo] cross_dataset (ISIC2016 -> PH2) không dùng k-fold, đặt kfold=0.")
        kfold = 0
    if kfold == 1:
        kfold = 0

    compute_pq = (dataset_name == "conic") or args.compute_pq

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_data_dir(cfg, dataset_name)

    print("\n" + "=" * 70)
    print(f"SGD-Net Architecture: {MODEL_SOURCE}")
    print("=" * 70)
    print(f"Dataset     : {dataset_name}")
    print(f"Data dir    : {root}")
    print(f"Device      : {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"Epochs/BS/LR: {hp['epochs']} / {hp['batch_size']} / {hp['lr']}")
    print(f"Loss weights: seg={hp['seg_weight']}, edge={hp['edge_weight']}")
    print(f"Threshold   : {hp['threshold']}")
    print(f"Deep Sup    : {hp['deep_supervision']} (TẮT cho Bản 8 để đạt Dice tối đa)" if not hp['deep_supervision'] else f"Deep Sup    : {hp['deep_supervision']} (BẬT)")
    print(f"TTA Test    : {hp['tta']}")
    print(f"K-fold      : {kfold if kfold else 'không (dùng split có sẵn)'}")
    if args.resume_dir:
        print(f"Resume dir : {args.resume_dir}")
    print("=" * 70)

    if not os.path.isdir(root):
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {root}\n"
                                f"Kiểm tra lại data_dirs trong {args.config}")

    # ---- Thư mục output ----
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(args.output, dataset_name, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": dataset_name, "data_dir": root, "kfold": kfold,
                   "hyperparameters": hp, "seed": args.seed}, f, indent=2, ensure_ascii=False)

    # ---- Params & GFLOPs (không cần tải trọng số pretrained để đếm) ----
    size = hp["image_size"]
    tmp = SGDNet(num_classes=1, input_channels=hp["input_channels"], pretrained=False).to(device)
    total_params, trainable_params = count_params(tmp)
    gflops = count_gflops(tmp, device, (1, hp["input_channels"], size, size))
    del tmp
    params_m = total_params / 1e6

    gflops_txt = f"{gflops:.2f}" if gflops is not None else "N/A"
    print(f"Params: {params_m:.2f} M (trainable {trainable_params / 1e6:.2f} M) | "
          f"GFLOPs ({size}x{size}): {gflops_txt}")

    # ---- Dữ liệu & các split ----
    aug_sets, eval_sets = build_sets(root, size)

    if kfold:
        splits = make_kfold_splits(eval_sets, kfold, args.seed)
    else:
        splits = make_standard_split(eval_sets, args.seed)

    # ---- Chạy từng fold / từng split ----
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

    # ---- Tổng hợp & xuất bảng giống bài báo ----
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
        print(f"\n(± = độ lệch chuẩn giữa {kfold} fold)")
    print(f"\nKết quả đã lưu tại:\n{run_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()