"""Prepare the ISIC 2018 dataset (images, binary masks, and 2-pixel boundaries) for SGAH."""

import argparse
import os
import shutil
from glob import glob

import cv2
import numpy as np
from tqdm import tqdm

# Mapping between input image folders and ground-truth mask folders
SETS_MAPPING = {
    "train": {
        "img": "ISIC2018_Task1-2_Training_Input",
        "mask": "ISIC2018_Task1_Training_GroundTruth",
    },
    "val": {
        "img": "ISIC2018_Task1-2_Validation_Input",
        "mask": "ISIC2018_Task1_Validation_GroundTruth",
    },
    "test": {
        "img": "ISIC2018_Task1-2_Test_Input",
        "mask": "ISIC2018_Task1_Test_GroundTruth",
    },
}


def rm_n_mkdir(dir_path: str) -> None:
    if os.path.exists(dir_path):
        shutil.rmtree(dir_path)
    os.makedirs(dir_path)


def generate_sgah_boundary(mask: np.ndarray) -> np.ndarray:
    """Generate a 2-pixel morphological gradient boundary (1 outer + 1 inner pixel via 3x3 dilation minus erosion)."""
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1) - cv2.erode(mask, kernel, iterations=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare ISIC 2018 dataset for SGAH.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data/ISIC2018",
        help="Path to raw ISIC 2018 root directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./data/ISIC2018_SGAH",
        help="Output directory for prepared train/val/test splits.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=256,
        help="Target square image resolution (default: 256).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_dir = args.data_dir
    out_dir = args.out_dir
    img_size = (args.img_size, args.img_size)

    print("Preparing ISIC 2018 dataset for SGAH...")

    for subset, folders in SETS_MAPPING.items():
        print(f"\n--- Processing {subset.upper()} split ---")

        out_img_dir = os.path.join(out_dir, subset, "images")
        out_mask_dir = os.path.join(out_dir, subset, "masks")
        out_bound_dir = os.path.join(out_dir, subset, "boundaries")

        rm_n_mkdir(out_img_dir)
        rm_n_mkdir(out_mask_dir)
        rm_n_mkdir(out_bound_dir)

        src_img_dir = os.path.join(src_dir, folders["img"])
        src_mask_dir = os.path.join(src_dir, folders["mask"])

        img_paths = glob(os.path.join(src_img_dir, "*.jpg"))

        for img_path in tqdm(img_paths, desc=f"Processing {subset}"):
            filename = os.path.basename(img_path)
            img_id = filename.split(".")[0]

            mask_filename = f"{img_id}_segmentation.png"
            mask_path = os.path.join(src_mask_dir, mask_filename)

            if not os.path.exists(mask_path):
                continue

            img = cv2.imread(img_path)
            img = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, img_size, interpolation=cv2.INTER_NEAREST)

            _, mask_binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            boundary_mask = generate_sgah_boundary(mask_binary)

            cv2.imwrite(os.path.join(out_img_dir, f"{img_id}.jpg"), img)
            cv2.imwrite(os.path.join(out_mask_dir, f"{img_id}.png"), mask_binary)
            cv2.imwrite(os.path.join(out_bound_dir, f"{img_id}.png"), boundary_mask)

    print(f"\nDone! ISIC 2018 dataset prepared for SGAH at: {out_dir}")


if __name__ == "__main__":
    main()
