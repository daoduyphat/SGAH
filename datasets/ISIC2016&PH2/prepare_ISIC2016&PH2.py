"""Prepare the ISIC 2016 + PH2 cross-dataset benchmark for SGAH."""

import argparse
import os
import shutil
from glob import glob

import cv2
import numpy as np
from tqdm import tqdm


def rm_n_mkdir(dir_path: str) -> None:
    if os.path.exists(dir_path):
        shutil.rmtree(dir_path)
    os.makedirs(dir_path)


def generate_sgah_boundary(mask: np.ndarray) -> np.ndarray:
    """Generate a 2-pixel morphological gradient boundary (1 outer + 1 inner pixel via 3x3 dilation minus erosion)."""
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1) - cv2.erode(mask, kernel, iterations=1)


def process_image_mask(
    img_path: str,
    mask_path: str,
    out_img_path: str,
    out_mask_path: str,
    out_bound_path: str,
    img_size: tuple[int, int],
) -> bool:
    img = cv2.imread(img_path)
    if img is None:
        return False
    img = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return False
    mask = cv2.resize(mask, img_size, interpolation=cv2.INTER_NEAREST)

    _, mask_binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    boundary_mask = generate_sgah_boundary(mask_binary)

    cv2.imwrite(out_img_path, img)
    cv2.imwrite(out_mask_path, mask_binary)
    cv2.imwrite(out_bound_path, boundary_mask)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare ISIC 2016 and PH2 cross-dataset benchmark for SGAH.")
    parser.add_argument(
        "--isic-dir",
        type=str,
        default="./data/ISIC2016",
        help="Path to raw ISIC 2016 root directory containing ISBI2016_ISIC_Part1_* folders.",
    )
    parser.add_argument(
        "--ph2-dir",
        type=str,
        default="./data/PH2",
        help="Path to raw PH2 directory (either the PH2 root or 'PH2 Dataset images').",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./data/ISIC2016_PH2_SGAH",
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
    isic_dir = args.isic_dir
    out_dir = args.out_dir
    img_size = (args.img_size, args.img_size)

    isic_train_img = os.path.join(isic_dir, "ISBI2016_ISIC_Part1_Training_Data")
    isic_train_mask = os.path.join(isic_dir, "ISBI2016_ISIC_Part1_Training_GroundTruth")
    isic_test_img = os.path.join(isic_dir, "ISBI2016_ISIC_Part1_Test_Data")
    isic_test_mask = os.path.join(isic_dir, "ISBI2016_ISIC_Part1_Test_GroundTruth")

    nested_ph2 = os.path.join(args.ph2_dir, "PH2Dataset", "PH2 Dataset images")
    ph2_root = nested_ph2 if os.path.isdir(nested_ph2) else args.ph2_dir

    for subset in ("train", "val", "test"):
        rm_n_mkdir(os.path.join(out_dir, subset, "images"))
        rm_n_mkdir(os.path.join(out_dir, subset, "masks"))
        rm_n_mkdir(os.path.join(out_dir, subset, "boundaries"))

    print("1. Processing ISIC 2016 Train -> train split")
    train_imgs = glob(os.path.join(isic_train_img, "*.jpg"))
    for img_path in tqdm(train_imgs, desc="Processing train"):
        img_id = os.path.basename(img_path).split(".")[0]
        mask_path = os.path.join(isic_train_mask, f"{img_id}_Segmentation.png")
        process_image_mask(
            img_path,
            mask_path,
            os.path.join(out_dir, "train", "images", f"{img_id}.jpg"),
            os.path.join(out_dir, "train", "masks", f"{img_id}.png"),
            os.path.join(out_dir, "train", "boundaries", f"{img_id}.png"),
            img_size,
        )

    print("2. Processing ISIC 2016 Test -> val split")
    val_imgs = glob(os.path.join(isic_test_img, "*.jpg"))
    for img_path in tqdm(val_imgs, desc="Processing val"):
        img_id = os.path.basename(img_path).split(".")[0]
        mask_path = os.path.join(isic_test_mask, f"{img_id}_Segmentation.png")
        process_image_mask(
            img_path,
            mask_path,
            os.path.join(out_dir, "val", "images", f"{img_id}.jpg"),
            os.path.join(out_dir, "val", "masks", f"{img_id}.png"),
            os.path.join(out_dir, "val", "boundaries", f"{img_id}.png"),
            img_size,
        )

    print("3. Processing PH2 -> test split (cross-dataset evaluation)")
    ph2_folders = [f for f in os.listdir(ph2_root) if os.path.isdir(os.path.join(ph2_root, f))]
    for imd_folder in tqdm(ph2_folders, desc="Processing test (PH2)"):
        img_path = os.path.join(ph2_root, imd_folder, f"{imd_folder}_Dermoscopic_Image", f"{imd_folder}.bmp")
        mask_path = os.path.join(ph2_root, imd_folder, f"{imd_folder}_lesion", f"{imd_folder}_lesion.bmp")
        process_image_mask(
            img_path,
            mask_path,
            os.path.join(out_dir, "test", "images", f"{imd_folder}.jpg"),
            os.path.join(out_dir, "test", "masks", f"{imd_folder}.png"),
            os.path.join(out_dir, "test", "boundaries", f"{imd_folder}.png"),
            img_size,
        )

    print(f"\nDone! Cross-dataset benchmark prepared for SGAH at: {out_dir}")


if __name__ == "__main__":
    main()
