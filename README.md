# Lightweight SGD-Net: Structurally-Guided Dynamic Convolution for Medical Image Segmentation

## 📖 1. Tổng quan dự án (Overview)
Dự án này triển khai một phiên bản kiến trúc lai tối ưu (Lightweight Hybrid Architecture) được phát triển dựa trên thuật toán **SGD-Net** (Structurally-Guided Dynamic Convolution). 

Thay vì sử dụng kiến trúc cồng kềnh với Res2Net-50 và Transformer (chiếm tới 75.88 triệu tham số) như trong bài báo gốc, dự án này là sự kết hợp hoàn hảo giữa:
* **ResNet-34:** Xương sống (Backbone) trích xuất đặc trưng gọn nhẹ.
* **U-Net++:** Bộ giải mã (Decoder) với mạng lưới skip-connections chằng chịt giúp khôi phục chi tiết cục bộ cực tốt.
* **SGE & SGDC:** Module trích xuất và điều hướng bằng viền cấu trúc (Structure Guidance).
* **CBAM:** Cơ chế tập trung không gian và kênh (Attention Mechanism).

👉 **Kết quả:** Mô hình được thu gọn xuống chỉ còn **~30.9 triệu tham số** (giảm 60%), nhưng vẫn đạt điểm **Dice 90.24%** (ISIC2016 -> PH2) và **Dice >84.28%** (CoNIC), chính thức đánh bại các SOTA hiện tại trên cùng điều kiện đánh giá.

---

## 🗂 2. Cấu trúc mã nguồn (File Structure)

Dự án được chia thành các module độc lập, chuyên biệt:

* `SRNet.py`: **Trái tim của dự án.** Chứa toàn bộ định nghĩa kiến trúc mạng, bao gồm các class: `ResNet34Encoder`, `SGE` (trích xuất viền), `SGDC` (tích chập động định hướng), `CBAM` (khối attention) và class tổng `SGDNet`.
* `dataset.py`: **Xử lý dữ liệu.** Chứa class `SGDNetDataset` kế thừa từ PyTorch. Quản lý việc đọc ảnh, đọc mask, đọc viền (boundaries) bằng OpenCV. Quản lý hệ thống Augmentation bằng thư viện Albumentations.
* `train.py`: **Khung huấn luyện (Training Pipeline).** Chứa vòng lặp huấn luyện, tích hợp đa luồng (`DataParallel` cho multi-GPU), tính toán hàm Loss (BCE + Dice cho mask, Dice cho edge), và bộ đánh giá tự động. Nó cũng tự động format kết quả xuất ra dạng Markdown/Excel y hệt bảng biểu trong bài báo học thuật.
* `config.yaml`: **Bảng điều khiển.** Chứa tất cả các Hyperparameters (Epochs, Batch size, Learning rate, Paths). Người dùng chỉ cần sửa file này mà không cần đụng vào code.
* `requirements.txt`: Chứa danh sách các thư viện Python cần thiết (`torch`, `opencv-python`, `albumentations`, `einops`, `pandas`...).

---

## 📊 3. Dữ liệu và Phương pháp xử lý (Datasets & Processing)

Dự án hỗ trợ đánh giá trên 3 kịch bản dữ liệu y tế phức tạp nhất:

### Các tập dữ liệu (Datasets)
1. **ISIC 2018 (Skin Lesion):** Phân vùng tổn thương da. Đánh giá bằng phương pháp **5-Fold Cross Validation** (huấn luyện và kiểm thử chéo 5 lần để lấy trung bình).
2. **ISIC 2016 -> PH2 (Cross-dataset):** Kiểm tra độ bền (generalization) của mô hình. Bắt buộc mô hình chỉ được Train bằng dữ liệu ISIC 2016, và Test mù trên dữ liệu bệnh viện khác (PH2).
3. **CoNIC (Colon Nuclei):** Phân vùng tế bào ung thư ruột cực kỳ nhỏ và dày đặc. Phân chia chuẩn theo tỷ lệ **7:1:2** (70% Train, 10% Val, 20% Test). Đánh giá bằng thêm chỉ số đặc thù **PQ (Panoptic Quality)**.

### Tiền xử lý (Data Pre-processing)
* **Image:** Resize về chuẩn `256 x 256` pixel. Chuẩn hóa (Normalize) bằng mean/std của ImageNet để khớp với Pre-trained weights của ResNet-34.
* **Mask & Boundary:** Bị nhị phân hóa (chuyển về 0 và 1) với ngưỡng 127. 
* *Lưu ý về Boundary (Viền):* Nhãn viền ($E_{gt}$) đã được sinh sẵn từ trước bằng thuật toán hình thái học (Dilation trừ đi Erosion) để tạo ra độ dày viền cố định **3-pixel**. Việc load trực tiếp từ thư mục `boundaries/` giúp tiết kiệm tài nguyên CPU thay vì phải tính toán on-the-fly.
* **Augmentations:** Sử dụng lật ngang (Horizontal Flip), lật dọc (Vertical Flip) và xoay ngẫu nhiên (Rotate ±20°) để chống Overfitting.

---

## 🚀 4. Hướng dẫn chạy chi tiết (How to run)

### Bước 1: Chuẩn bị môi trường
Trên máy tính hoặc Kaggle, chạy lệnh sau để cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

### Bước 2: Cấu hình `config.yaml`
Mở file `config.yaml` và thiết lập đường dẫn đến tập dữ liệu cũng như thông số Train. Dưới đây là cấu hình chuẩn (Fair Comparison) để so sánh với bài báo gốc trên máy có 2 GPU (như Kaggle T4x2):
```yaml
dataset_name: "conic" # Chọn: conic, isic2018, cross_dataset

data_dirs:
  conic: "/path/to/CoNIC-dataset"
  isic2018: "/path/to/ISIC2018_SGDNet_Data"
  isic2016_ph2: "/path/to/ISIC2016_PH2"

training:
  batch_size: 16       # Chuẩn bài báo. Nếu dùng 2 GPU, mỗi GPU tự động chia gánh 8 ảnh
  epochs: 50           # Chuẩn bài báo quy định fine-tuning 50 epochs
  lr: 0.0001
  num_workers: 0       # Set = 0 để tránh lỗi rò rỉ RAM (OOM System RAM) trên Kaggle
  image_size: 256
  input_channels: 3
  num_classes: 1
  pretrained: true

loss_weights:
  seg_weight: 1.0
  edge_weight: 0.5     # Tỉ trọng Loss cho nhánh dự đoán viền (chuẩn bài báo λ = 0.5)
```

### Bước 3: Chạy huấn luyện (Training)
Mở terminal và gõ lệnh:
```bash
python train.py --config config.yaml
```
*Lưu ý trên Kaggle:* Nên sử dụng tính năng **Save Version > Save & Run All (Commit)** để chạy ngầm trên server, tránh bị đứt kết nối giao diện trình duyệt giữa chừng. Lỗi đứt kết nối hoặc văng kernel do rò rỉ RAM thường được khắc phục triệt để nhờ việc set `num_workers: 0`.

### Bước 4: Nghiệm thu kết quả
Sau khi mô hình chạy xong, kết quả sẽ được tự động lưu vào thư mục `outputs/`:
* `SGDNet_best.pth`: File trọng số (weights) xuất sắc nhất của mô hình.
* `paper_results.xlsx` và `paper_table.md`: Bảng báo cáo kết quả chi tiết từng ảnh, từng fold và trung bình tổng (Dice, IoU, HD95, PQ) được format sẵn để dán vào bài báo khoa học.
* Thư mục con `qualitative/`: Chứa các bức ảnh dự đoán mẫu được vẽ đè mask và viền để so sánh bằng mắt thường.
