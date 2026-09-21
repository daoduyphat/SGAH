import os
import shutil
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

# Cấu hình đường dẫn
SRC_DIR = r'E:\SGDNET\datasets\ISIC 2018'
OUT_DIR = r'E:\SGDNET\datasets\ISIC2018_SGDNet_Data'

# Đưa tất cả về chung một kích thước để train mô hình (chuẩn 256x256)
IMG_SIZE = (256, 256)

# Bản đồ thư mục (Mapping) giữa tập đầu vào và tập Ground Truth
SETS_MAPPING = {
    'train': {
        'img': 'ISIC2018_Task1-2_Training_Input',
        'mask': 'ISIC2018_Task1_Training_GroundTruth'
    },
    'val': {
        'img': 'ISIC2018_Task1-2_Validation_Input',
        'mask': 'ISIC2018_Task1_Validation_GroundTruth'
    },
    'test': {
        'img': 'ISIC2018_Task1-2_Test_Input',
        'mask': 'ISIC2018_Task1_Test_GroundTruth'
    }
}


def rm_n_mkdir(dir_path):
    if os.path.exists(dir_path):
        shutil.rmtree(dir_path)
    os.makedirs(dir_path)


def generate_sgdnet_boundary(mask):
    """
    Tạo Ground Truth đường biên cố định 3-pixel (Dilation - Erosion)
    """
    kernel = np.ones((3, 3), np.uint8)
    boundary = cv2.dilate(mask, kernel, iterations=1) - cv2.erode(mask, kernel, iterations=1)
    return boundary


print("Bắt đầu cấu trúc lại dữ liệu ISIC 2018 cho SGD-Net...")

# Duyệt qua từng tập: train, val, test
for subset, folders in SETS_MAPPING.items():
    print(f"\n--- Đang xử lý tập {subset.upper()} ---")

    # Tạo cây thư mục đích
    out_img_dir = os.path.join(OUT_DIR, subset, 'images')
    out_mask_dir = os.path.join(OUT_DIR, subset, 'masks')
    out_bound_dir = os.path.join(OUT_DIR, subset, 'boundaries')

    rm_n_mkdir(out_img_dir)
    rm_n_mkdir(out_mask_dir)
    rm_n_mkdir(out_bound_dir)

    # Đường dẫn thư mục nguồn
    src_img_dir = os.path.join(SRC_DIR, folders['img'])
    src_mask_dir = os.path.join(SRC_DIR, folders['mask'])

    # Lấy danh sách tất cả các ảnh .jpg trong thư mục input
    img_paths = glob(os.path.join(src_img_dir, '*.jpg'))

    for img_path in tqdm(img_paths, desc=f"Đang xử lý"):
        # Lấy tên file gốc (VD: ISIC_0000000.jpg -> ISIC_0000000)
        filename = os.path.basename(img_path)
        img_id = filename.split('.')[0]

        # Tìm tệp mask tương ứng (ISIC 2018 thêm đuôi '_segmentation.png')
        mask_filename = f"{img_id}_segmentation.png"
        mask_path = os.path.join(src_mask_dir, mask_filename)

        if not os.path.exists(mask_path):
            continue  # Bỏ qua nếu không tìm thấy mask

        # 1. Đọc và Resize ảnh gốc
        img = cv2.imread(img_path)
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)

        # 2. Đọc và Resize Mask (đọc dưới dạng Grayscale)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)

        # Tiền xử lý mask: Đảm bảo nhị phân tuyệt đối (0 và 255)
        _, mask_binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # 3. Tạo Mask đường biên (Boundaries)
        boundary_mask = generate_sgdnet_boundary(mask_binary)

        # 4. Lưu ra thư mục mới (Đồng bộ tên file thành .png cho dễ quản lý mask)
        cv2.imwrite(os.path.join(out_img_dir, f"{img_id}.jpg"), img)
        cv2.imwrite(os.path.join(out_mask_dir, f"{img_id}.png"), mask_binary)
        cv2.imwrite(os.path.join(out_bound_dir, f"{img_id}.png"), boundary_mask)

print(f"\nHoàn tất! Dữ liệu ISIC 2018 đã được quy chuẩn tại: {OUT_DIR}")