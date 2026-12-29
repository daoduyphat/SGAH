"""Prepare the CoNIC dataset (images, binary masks, and 2-pixel boundaries) for SGAH."""

import argparse
import os
import shutil

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm


def rm_n_mkdir(dir_path: str) -> None:
    if os.path.isdir(dir_path):
        shutil.rmtree(dir_path)
    os.makedirs(dir_path)


def generate_sgah_boundary(mask: np.ndarray) -> np.ndarray:
    """Generate a 2-pixel morphological gradient boundary (1 outer + 1 inner pixel via 3x3 dilation minus erosion)."""
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1) - cv2.erode(mask, kernel, iterations=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CoNIC dataset for SGAH.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data/CoNIC/CoNIC_Challenge_Train",
        help="Path to raw CoNIC dataset directory containing patch_info.csv, images.npy, and labels.npy.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./data/CoNIC_SGAH",
        help="Output directory for prepared train/val/test splits.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    out_dir = args.out_dir

    print("1. Reading patch provenance metadata to prevent data leakage...")
    info = pd.read_csv(os.path.join(data_dir, "patch_info.csv"))
    file_names = np.squeeze(info.to_numpy()).tolist()

    img_sources = np.unique([v.split("-")[0] for v in file_names])
    cohort_sources = np.unique([v.split("_")[0] for v in img_sources], return_inverse=True)[1]

    print("2. Splitting sources into 7:1:2 (Train/Val/Test) stratified by cohort...")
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
        names = [f for f in file_names if f.split("-")[0] in sources]
        return [file_names.index(n) for n in names]

    train_indices = get_patch_indices(train_sources)
    val_indices = get_patch_indices(val_sources)
    test_indices = get_patch_indices(test_sources)

    print("3. Extracting images, binary region masks, and boundary masks...")
    imgs = np.load(os.path.join(data_dir, "images.npy"))
    labels = np.load(os.path.join(data_dir, "labels.npy"))

    def process_and_save(indices, subset: str) -> None:
        rm_n_mkdir(os.path.join(out_dir, subset, "images"))
        rm_n_mkdir(os.path.join(out_dir, subset, "masks"))
        rm_n_mkdir(os.path.join(out_dir, subset, "boundaries"))

        for idx in tqdm(indices, desc=f"Saving {subset} split"):
            img = cv2.cvtColor(imgs[idx], cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(out_dir, subset, "images", f"{idx:04d}.png"), img)

            inst_map = labels[idx, :, :, 0]
            mask_binary = np.where(inst_map > 0, 255, 0).astype(np.uint8)
            boundary_mask = generate_sgah_boundary(mask_binary)

            cv2.imwrite(os.path.join(out_dir, subset, "masks", f"{idx:04d}.png"), mask_binary)
            cv2.imwrite(os.path.join(out_dir, subset, "boundaries", f"{idx:04d}.png"), boundary_mask)

    process_and_save(train_indices, "train")
    process_and_save(val_indices, "val")
    process_and_save(test_indices, "test")

    print(f"Done! SGAH CoNIC dataset prepared at: {out_dir}")


if __name__ == "__main__":
    main()
