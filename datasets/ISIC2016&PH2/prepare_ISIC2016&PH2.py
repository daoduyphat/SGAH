import os
import shutil
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

# ================= CẤU HÌNH ĐƯỜNG DẪN =================
BASE_DIR = r'/datasets/ISIC2016&PH2'
OUT_DIR = r'E:\SGDNET\datasets\Cross_Dataset_SGDNet'
IMG_SIZE = (256, 256)

ISIC_TRAIN_IMG = os.path.join(BASE_DIR, 'ISIC 2016', 'ISBI2016_ISIC_Part1_Training_Data')
ISIC_TRAIN_MASK = os.path.join(BASE_DIR, 'ISIC 2016', 'ISBI2016_ISIC_Part1_Training_GroundTruth')

ISIC_TEST_IMG = os.path.join(BASE_DIR, 'ISIC 2016', 'ISBI2016_ISIC_Part1_Test_Data')
ISIC_TEST_MASK = os.path.join(BASE_DIR, 'ISIC 2016', 'ISBI2016_ISIC_Part1_Test_GroundTruth')

PH2_ROOT = os.path.join(BASE_DIR, 'PH2', 'PH2Dataset', 'PH2 Dataset images')


# ================= HÀM HỖ TRỢ =================
def rm_n_mkdir(dir_path):
    if os.path.exists(dir_path):
        shutil.rmtree(dir_path)
    os.makedirs(dir_path)


def generate_sgdnet_boundary(mask):
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1) - cv2.erode(mask, kernel, iterations=1)


def process_image_mask(img_path, mask_path, out_img_path, out_mask_path, out_bound_path):
    # Đọc và resize ảnh (giữ màu)
    img = cv2.imread(img_path)
    if img is None: return False
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)

    # Đọc và resize mask (grayscale)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None: return False
    mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)

    # Chuẩn hóa mask nhị phân và tạo đường biên
    _, mask_binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    boundary_mask = generate_sgdnet_boundary(mask_binary)

    # Lưu file
    cv2.imwrite(out_img_path, img)
    cv2.imwrite(out_mask_path, mask_binary)
    cv2.imwrite(out_bound_path, boundary_mask)
    return True


# ================= TẠO THƯ MỤC ĐÍCH =================
for subset in ['train', 'val', 'test']:
    rm_n_mkdir(os.path.join(OUT_DIR, subset, 'images'))
    rm_n_mkdir(os.path.join(OUT_DIR, subset, 'masks'))
    rm_n_mkdir(os.path.join(OUT_DIR, subset, 'boundaries'))

print("1. Xử lý tập ISIC 2016 Train -> Train Dataset")
train_imgs = glob(os.path.join(ISIC_TRAIN_IMG, '*.jpg'))
for img_path in tqdm(train_imgs):
    img_id = os.path.basename(img_path).split('.')[0]
    mask_path = os.path.join(ISIC_TRAIN_MASK, f"{img_id}_Segmentation.png")

    process_image_mask(
        img_path, mask_path,
        os.path.join(OUT_DIR, 'train', 'images', f"{img_id}.jpg"),
        os.path.join(OUT_DIR, 'train', 'masks', f"{img_id}.png"),
        os.path.join(OUT_DIR, 'train', 'boundaries', f"{img_id}.png")
    )

print("2. Xử lý tập ISIC 2016 Test -> Validation Dataset")
val_imgs = glob(os.path.join(ISIC_TEST_IMG, '*.jpg'))
for img_path in tqdm(val_imgs):
    img_id = os.path.basename(img_path).split('.')[0]
    mask_path = os.path.join(ISIC_TEST_MASK, f"{img_id}_Segmentation.png")

    process_image_mask(
        img_path, mask_path,
        os.path.join(OUT_DIR, 'val', 'images', f"{img_id}.jpg"),
        os.path.join(OUT_DIR, 'val', 'masks', f"{img_id}.png"),
        os.path.join(OUT_DIR, 'val', 'boundaries', f"{img_id}.png")
    )

print("3. Xử lý toàn bộ PH2 -> Test Dataset (Cross-dataset evaluation)")
ph2_folders = [f for f in os.listdir(PH2_ROOT) if os.path.isdir(os.path.join(PH2_ROOT, f))]
for imd_folder in tqdm(ph2_folders):
    # Đường dẫn lồng ghép đặc thù của PH2
    img_path = os.path.join(PH2_ROOT, imd_folder, f"{imd_folder}_Dermoscopic_Image", f"{imd_folder}.bmp")
    mask_path = os.path.join(PH2_ROOT, imd_folder, f"{imd_folder}_lesion", f"{imd_folder}_lesion.bmp")

    process_image_mask(
        img_path, mask_path,
        os.path.join(OUT_DIR, 'test', 'images', f"{imd_folder}.jpg"),
        os.path.join(OUT_DIR, 'test', 'masks', f"{imd_folder}.png"),
        os.path.join(OUT_DIR, 'test', 'boundaries', f"{imd_folder}.png")
    )

print(f"\nHoàn tất! Cấu trúc dữ liệu tổng quát hóa chéo đã sẵn sàng tại: {OUT_DIR}")