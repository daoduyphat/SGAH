import os
import shutil
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import StratifiedShuffleSplit

DATA_DIR = 'E:/SGDNET/datasets/CoNIC/CoNIC Challenge Train'
OUT_DIR = 'E:/SGDNET/datasets/CoNIC/SGDNet_Data'


def rm_n_mkdir(dir_path):
    if os.path.isdir(dir_path):
        shutil.rmtree(dir_path)
    os.makedirs(dir_path)


print("1. Đọc thông tin nguồn gốc để tránh Data Leakage...")
info = pd.read_csv(f'{DATA_DIR}/patch_info.csv')
file_names = np.squeeze(info.to_numpy()).tolist()

img_sources = np.unique([v.split('-')[0] for v in file_names])
cohort_sources = np.unique([v.split('_')[0] for v in img_sources], return_inverse=True)[1]

print("2. Phân chia tỷ lệ 7:1:2 (Train/Val/Test)...")
split_test = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_val_idx_rel, test_idx_rel = next(split_test.split(img_sources, cohort_sources))

train_val_sources = img_sources[train_val_idx_rel]
train_val_cohorts = cohort_sources[train_val_idx_rel]
test_sources = img_sources[test_idx_rel]

split_val = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42)
train_idx_rel, val_idx_rel = next(split_val.split(train_val_sources, train_val_cohorts))

train_sources = train_val_sources[train_idx_rel]
val_sources = train_val_sources[val_idx_rel]


def get_patch_indices(sources):
    names = [f for f in file_names if f.split('-')[0] in sources]
    return [file_names.index(n) for n in names]


train_indices = get_patch_indices(train_sources)
val_indices = get_patch_indices(val_sources)
test_indices = get_patch_indices(test_sources)

print("3. Trích xuất ảnh, nhãn vùng và tạo nhãn biên...")
imgs = np.load(f'{DATA_DIR}/images.npy')
labels = np.load(f'{DATA_DIR}/labels.npy')


def generate_sgdnet_boundary(mask):
    kernel = np.ones((3, 3), np.uint8)
    boundary = cv2.dilate(mask, kernel, iterations=1) - cv2.erode(mask, kernel, iterations=1)
    return boundary


def process_and_save(indices, subset):
    rm_n_mkdir(f'{OUT_DIR}/{subset}/images')
    rm_n_mkdir(f'{OUT_DIR}/{subset}/masks')
    rm_n_mkdir(f'{OUT_DIR}/{subset}/boundaries')

    for idx in tqdm(indices, desc=f"Lưu tập {subset}"):
        img = cv2.cvtColor(imgs[idx], cv2.COLOR_RGB2BGR)
        cv2.imwrite(f'{OUT_DIR}/{subset}/images/{idx:04d}.png', img)

        inst_map = labels[idx, :, :, 0]
        mask_binary = np.where(inst_map > 0, 255, 0).astype(np.uint8)
        boundary_mask = generate_sgdnet_boundary(mask_binary)

        cv2.imwrite(f'{OUT_DIR}/{subset}/masks/{idx:04d}.png', mask_binary)
        cv2.imwrite(f'{OUT_DIR}/{subset}/boundaries/{idx:04d}.png', boundary_mask)


process_and_save(train_indices, 'train')
process_and_save(val_indices, 'val')
process_and_save(test_indices, 'test')

print("Hoàn tất chuẩn bị dữ liệu SGD-Net!")