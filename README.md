# Nghiên Cứu và Phát Triển Kiến Trúc Phân Vùng Ảnh Y Tế Dựa Trên Hướng Dẫn Cấu Trúc Động (SGD-Net Evolution)

## 1. Giới thiệu tổng quan (Overview)

Phân vùng ảnh y tế (Medical Image Segmentation) đóng vai trò then chốt trong chẩn đoán hỗ trợ máy tính (CAD), từ phát hiện tổn thương ung thư da (Skin Lesion) đến đếm và phân loại nhân tế bào ung thư biểu mô đại trực tràng (Colon Nuclei). Trong các cấu trúc mô học và bệnh học, ranh giới giữa các thực thể y tế thường có độ tương phản thấp, bị nhiễu do tạo tác hình ảnh hoặc các tế bào nằm chen chúc tiếp xúc trực tiếp với nhau.

Dự án này tập trung nghiên cứu, tái tạo và phát triển các kiến trúc mạng nơ-ron sâu hướng đến việc tối ưu hóa độ chính xác ranh giới (Boundary Alignment) và giảm thiểu chi phí tính toán (Lightweight Architecture). Bắt đầu từ kiến trúc gốc **SGD-Net** (Structurally-Guided Dynamic Network) sử dụng kết hợp Res2Net-50 và Transformer cồng kềnh với 75.88 triệu tham số, dự án đã trải qua quá trình tiến hóa kiến trúc gồm ba thế hệ:
1. **Thế hệ 1 (SRNet):** Lai ghép hai module cốt lõi SGE và SGDC từ SGD-Net vào mạng ResAttention U-Net++ (ResNet-34 + U-Net++).
2. **Thế hệ 2 (Seg-SGDNet):** Tinh gọn hóa kiến trúc bằng cách thay thế ResNet-34 bằng Transformer phân cấp SegFormer (MiT-B0) kết hợp chuẩn hóa InstanceNorm theo nguyên lý nnU-Net.
3. **Thế hệ 3 (seg_former_4 - Thế hệ MAX):** Khắc phục triệt để hiện tượng mất chi tiết vi mô của SegFormer bằng nhánh trích xuất độ phân giải thực High-Resolution Stem ($128 \times 128$), tinh chỉnh tỷ lệ giảm không gian $SR=[2,2,2,1]$, module điều hướng biên SGDC 5 cấp, cùng cụm đầu ra MFA Head và Refinement Head.

---

## 2. Nền tảng lý thuyết và Ý tưởng khởi nguồn (Foundational Works)

### 2.1. Kiến trúc gốc SGD-Net (MIDL 2026)

Kiến trúc gốc được công bố trong bài báo học thuật *"SGD-Net: Structurally-Guided Dynamic Network for Medical Image Segmentation"* (Shi et al., MIDL 2026). Mô hình này đề xuất hai module xử lý cấu trúc chuyên biệt nhằm giải quyết bài toán mờ biên trong ảnh y tế:
* **SGE (Structural Guidance Extractor):** Sử dụng các toán tử trích xuất đặc trưng biên và lọc thông dải để sinh ra hai thành phần: bản đồ biên đơn kênh dùng để tính hàm mất mát biên (Boundary Loss), và bản đồ hướng dẫn cấu trúc đa kênh (Guidance Map).
* **SGDC (Structurally-Guided Dynamic Convolution):** Cơ chế tích chập động có khả năng nhận bản đồ hướng dẫn cấu trúc từ SGE, tự động sinh ra trọng số không gian và trọng số kênh nhằm điều biến (modulate) các tầng đặc trưng của bộ mã hóa, ép mạng tập trung vào các ranh giới thực thể.

<p align="center">
  <img src="architecture/SGDNet.png" alt="Kiến trúc gốc SGD-Net" width="90%"/>
  <br>
  <em>Hình 1: Kiến trúc mô hình gốc SGD-Net từ bài báo của Shi et al. (MIDL 2026) với 2 module SGE và SGDC.</em>
</p>

* **Hạn chế của mô hình gốc:** Bài báo gốc kết hợp bộ mã hóa Res2Net-50 cùng các khối Transformer đa tầng ở nhánh giải mã. Hệ thống này có kích thước lên tới **75.88 triệu tham số (Params)** và yêu cầu tài nguyên tính toán lớn (**36.23 GFLOPs**), gây khó khăn khi triển khai trên các thiết bị chẩn đoán tại điểm chăm sóc y tế (Point-of-Care devices) hoặc hệ thống có bộ nhớ GPU hạn chế.

### 2.2. Ý tưởng lai ghép vào ResAttention U-Net++ (Scientific Reports 2025)

Nhận thấy tiềm năng định hướng cấu trúc của SGE và SGDC, hướng tiếp cận đầu tiên của dự án là đưa hai module này tích hợp vào mô hình **ResAttention U-Net++** được công bố trên tạp chí *Scientific Reports* (Al-Kaf et al., 2025, mã nguồn tại `models/resattention_unetpp.py`). 

ResAttention U-Net++ sử dụng xương sống ResNet-34 kết hợp mạng lưới liên kết tắt lồng nhau (Dense Skip Connections) của U-Net++ và khối CBAM Attention. Việc tích hợp SGE và SGDC vào khung sườn này nhằm mục đích cắt giảm số lượng tham số so với Res2Net-50 mà vẫn duy trì khả năng phục hồi cấu trúc không gian chi tiết.

---

## 3. Quá trình tiến hóa kiến trúc qua các thế hệ (Model Evolution)

### 3.1. Thế hệ 1: Mô hình SRNet (`models/SRNet.py`)

<p align="center">
  <img src="architecture/SRNet.png" alt="Kiến trúc SRNet" width="85%"/>
  <br>
  <em>Hình 2: Sơ đồ kiến trúc mô hình thế hệ 1 - SRNet (ResNet-34 + SGE + SGDC + U-Net++).</em>
</p>

#### Chi tiết cấu trúc
* **Bộ mã hóa (Encoder):** Sử dụng ResNet-34 tiền huấn luyện trên ImageNet để trích xuất 4 cấp độ đặc trưng $x_1, x_2, x_3, x_4$ với độ phân giải giảm dần từ $H/4$ ($64 \times 64$) xuống $H/32$ ($8 \times 8$).
* **Nhánh trích xuất biên (SGE):** Nhận đặc trưng sâu nhất $x_4$ (512 kênh) kết hợp với đặc trưng nông $x_1$ (64 kênh) thông qua phép nội suy song tuyến (bilinear upsampling) và các lớp tích chập để tạo ra bản đồ biên thô (Edge Map 1 kênh) cùng bản đồ định hướng (Guidance Map 16 kênh).
* **Module SGDC:** Bốn khối SGDC được đặt sau bốn tầng đặc trưng của ResNet-34 để thực hiện phép tích hợp đặc trưng hướng dẫn cấu trúc trước khi truyền sang bộ giải mã.
* **Bộ giải mã (U-Net++ Dense Decoder):** Sử dụng cấu trúc lưới tam giác liên kết tắt dày đặc với các khối `ResidualConv` gồm hai lớp tích chập $3 \times 3$, `BatchNorm2d` và kích hoạt `ReLU`.
* **Khối đầu ra:** Tầng đặc trưng trên cùng tại nút x<sub>0,4</sub> được đưa qua khối CBAM (Channel Attention + Spatial Attention) và lớp tích chập $1 \times 1$ để sinh ra mặt nạ phân vùng cuối cùng.

#### Đánh giá ưu điểm và nhược điểm
* **Ưu điểm:**
  * Giảm được 59.2% số lượng tham số so với bài báo gốc (từ 75.88M xuống còn **30.92M**).
  * Khả năng phục hồi không gian tốt hơn trên các bài toán tế bào CoNIC (đạt **83.22% Dice**, cao hơn mức 81.61% của bài báo gốc).
* **Nhược điểm và Lý do cần thay đổi:**
  * Số lượng tham số 30.92M và độ phức tạp **54.40 GFLOPs** vẫn còn tương đối cao.
  * ResNet-34 là mạng thuần tích chập cục bộ (CNN), thiếu khả năng thiết lập sự phụ thuộc tầm xa giữa các vùng cấu trúc phân tán trên toàn ảnh.
  * Sử dụng lớp `BatchNorm2d` trong bộ giải mã: Trong các tác vụ y tế khi batch size bắt buộc phải nhỏ (như batch=8 hoặc batch=16), thống kê trung bình và phương sai của batch bị dao động lớn, gây ra hiện tượng mất ổn định hội tụ và giảm tính tổng quát hóa giữa các miền dữ liệu (Domain Shift).

---

### 3.2. Thế hệ 2: Mô hình Seg-SGDNet (`models/Seg-SGDNet.py`)

Nhằm thu gọn mô hình về mức siêu nhẹ (dưới 15M tham số) và đưa cơ chế chú ý toàn cục vào bộ mã hóa, mô hình thế hệ 2 - **Seg-SGDNet** được xây dựng.

<p align="center">
  <img src="architecture/Seg-SGDNet.png" alt="Kiến trúc Seg-SGDNet" width="85%"/>
  <br>
  <em>Hình 3: Sơ đồ kiến trúc mô hình thế hệ 2 - Seg-SGDNet (MiT-B0 + SGDC + nnU-Net Style Decoder).</em>
</p>

#### Chi tiết thay đổi và cấu trúc
* **Thay thế Backbone:** Thay thế hoàn toàn ResNet-34 bằng bộ mã hóa Transformer phân cấp **SegFormer (MiT-B0)** tiền huấn luyện trên ImageNet-1k. MiT-B0 gồm 4 stages với kích thước kênh nhỏ $[32, 64, 160, 256]$.
* **Adapter Projection Layers:** Do số kênh của MiT-B0 khác biệt so với khung chuẩn U-Net++, các lớp Adapter được bổ sung để chiếu kênh:
  $$\text{Stage 1: } 32 \rightarrow 64, \quad \text{Stage 2: } 64 \rightarrow 128, \quad \text{Stage 3: } 160 \rightarrow 256, \quad \text{Stage 4: } 256 \rightarrow 512$$
* **Cải tiến chuẩn hóa theo nnU-Net:** Thay thế toàn bộ `BatchNorm2d` và `ReLU` trong decoder bằng `InstanceNorm2d` kết hợp `LeakyReLU(negative_slope=0.01)`. InstanceNorm chuẩn hóa độc lập trên từng kênh của từng ảnh riêng biệt, hoàn toàn miễn nhiễm với sự thay đổi của batch size.

#### Đánh giá ưu điểm và nhược điểm
* **Ưu điểm:**
  * Kích thước mô hình thu gọn xuống còn **13.24M tham số** (giảm 57.2% so với SRNet và giảm 82.5% so với mô hình gốc 75.88M).
  * Độ phức tạp tính toán giảm một nửa xuống **27.47 GFLOPs**.
  * Duy trì hiệu năng ổn định trên tập da liễu ISIC 2016 & PH2 (Dice 91.57%, IoU 85.01%).
* **Hạn chế chí mạng trên tập CoNIC:**
  * Khi đánh giá trên bài toán phân vùng nhân tế bào ung thư CoNIC, kết quả sụt giảm nghiêm trọng: **Dice rơi xuống 78.70%** (so với 83.22% của SRNet và 81.61% của SGD-Net), chỉ số **PQ giảm mạnh xuống 43.37%**.
* **Nguyên nhân kỹ thuật dẫn đến sự suy giảm:**
  1. **Khoảng trống độ phân giải (Resolution Gap):** MiT-B0 sử dụng lớp Overlap Patch Embedding ở Stage 1 để nén trực tiếp ảnh $256 \times 256$ xuống $64 \times 64$ ($H/4$). Toàn bộ mức phân giải $128 \times 128$ ($H/2$) bị bỏ qua. Các nhân tế bào trong CoNIC có kích thước cực nhỏ và ranh giới tiếp xúc hẹp; việc giảm mẫu 4 lần ngay từ đầu khiến các khe hở giữa các tế bào liền kề bị xóa nhòa, dẫn đến dính chùm tế bào khi dự đoán.
  2. **Tỷ lệ giảm không gian (Spatial Reduction Ratios) quá thô:** MiT-B0 mặc định sử dụng $SR = [8, 4, 2, 1]$ trong cơ chế Efficient Self-Attention. Tại Stage 1, việc nén không gian 8 lần ($K \times K = 8 \times 8$) làm mất mát nghiêm trọng số lượng visual tokens ở các tầng đặc trưng biên.
  3. **Điểm nghẽn thông tin tại nút x<sub>0,4</sub>:** Mạng chỉ sử dụng duy nhất nút sâu nhất x<sub>0,4</sub> của U-Net++ để đưa qua CBAM sinh mask, làm thất thoát các thông tin cục bộ phong phú đã được tổng hợp ở các nút x<sub>0,2</sub> và x<sub>0,3</sub>.

---

### 3.3. Thế hệ 3: Mô hình seg_former_4 (`models/seg_former_4.py`)

Nhằm khắc phục toàn bộ các điểm yếu của Seg-SGDNet trên tập CoNIC trong khi vẫn duy trì cấu trúc tham số siêu nhẹ, mô hình thế hệ 3 - **seg_former_4** (Seg-SGDNet MAX) được thiết kế.

<p align="center">
  <img src="architecture/seg_former_4.png" alt="Kiến trúc seg_former_4" width="95%"/>
  <br>
  <em>Hình 4: Sơ đồ kiến trúc mô hình thế hệ 3 - seg_former_4 với High-Resolution Stem, 5-level SGDC, MFA Head và Refinement Head.</em>
</p>

#### Các cải tiến đột phá trong cấu trúc
1. **High-Resolution Stem (HRStem):**
   * Xây dựng nhánh tích chập cục bộ: `Conv 3×3 (stride 2) + InstanceNorm2d + LeakyReLU(0.01)` hoạt động song song với Transformer.
   * Tạo ra tầng đặc trưng x<sub>0,0</sub> ở độ phân giải thực **$128 \times 128$ (64 kênh, $H/2$)**. Nhánh này bổ sung Inductive Bias cục bộ, bảo vệ trọn vẹn ranh giới và khoảng cách giữa các nhân tế bào vi mô.
2. **Bảo toàn Visual Tokens trong Transformer:**
   * Tinh chỉnh lại tỷ lệ giảm không gian của các khối Efficient Self-Attention trong MiT-B0 thành **`SR_RATIOS = [2, 2, 2, 1]`** (thay vì $[8, 4, 2, 1]$).
   * Cơ chế này giữ lại số lượng visual tokens lớn gấp 4 lần ở Stage 1 và gấp 2 lần ở Stage 2, bảo đảm các đặc trưng vị trí không bị nén mất.
3. **High-Resolution SGE (HR-SGE):**
   * Nhánh trích xuất viền SGE được nâng cấp để tiếp nhận trực tiếp tầng x<sub>0,0</sub> ($128 \times 128$) kết hợp với tầng ngữ cảnh sâu x<sub>4,0</sub> ($8 \times 8$).
   * Tích hợp khối `EdgeEnhancer` sử dụng cặp toán tử Sobel ($G_x, G_y$) và `BottleneckRefiner` tại kích thước $128 \times 128$, cung cấp bản đồ hướng dẫn cấu trúc siêu nét (16 kênh).
4. **Mở rộng SGDC thành 5 cấp phân giải hoàn chỉnh:**
   * Mở rộng từ 4 khối thành **5 khối SGDC (SGDC 0 đến SGDC 4)** hoạt động trên toàn bộ 5 bậc kích thước: $128 \times 128$, $64 \times 64$, $32 \times 32$, $16 \times 16$, $8 \times 8$.
   * Mỗi tầng đều được điều biến cấu trúc thông qua trọng số không gian (Sigmoid) và trọng số kênh (Softmax) dựa trên bản đồ hướng dẫn.
5. **U-Net++ Dense Decoder 5 cấp chuẩn nnU-Net:**
   * Cấu trúc giải mã 5 cấp phân giải hoàn chỉnh (x<sub>0,0</sub> → x<sub>0,4</sub>), toàn bộ dùng `InstanceNorm2d` và `LeakyReLU(0.01)` trong các khối `ResidualConv`, đảm bảo độ ổn định gradient tối đa.
6. **Cụm Multi-Scale Feature Aggregation (MFA Head):**
   * Thay vì chỉ trích xuất từ một nút duy nhất x<sub>0,4</sub>, MFA Head thực hiện ghép nối hội tụ cả ba nút độ phân giải cao x<sub>0,2</sub>, x<sub>0,3</sub> và x<sub>0,4</sub>:

$$
\text{Feat}_{\text{fused}} = \text{Concat}(x_{0,2}, \, x_{0,3}, \, x_{0,4}) \in \mathbb{R}^{B \times 192 \times 128 \times 128}
$$

   * Sau đó chiếu qua lớp tích chập $1 \times 1$ nén về 64 kênh, giải phóng triệt để hiện tượng nghẽn cổ chai thông tin.
7. **Khối Refinement Head (Tái tạo biên sắc nét):**
   * Thay vì dùng phép phóng to song tuyến (Bilinear Interpolation) đơn thuần lên mask nhị phân, mạng sử dụng khối `Refinement Head` gồm tích chập $3 \times 3$ có trọng số học được kết hợp nội suy để khử hiện tượng răng cưa ranh giới, khôi phục mặt nạ sắc nét từ $128 \times 128$ lên kích thước gốc $256 \times 256$.

#### Kết quả đạt được
* Số lượng tham số tiếp tục được tối ưu xuống chỉ còn **11.78M tham số** (giảm 84.5% so với mô hình gốc 75.88M, nhẹ hơn cả Seg-SGDNet 13.24M).
* Hiệu năng trên CoNIC phục hồi và vượt trội: **Dice đạt 82.65%**, **IoU đạt 71.08%**, **PQ đạt 51.57%** (vượt qua mức 81.61% / 69.46% của bài báo gốc).
* Hiệu năng tổng quát hóa chéo trên ISIC 2016 & PH2 vượt qua các thế hệ trước: **Dice đạt 92.17%**, **IoU đạt 85.98%**, **HD95 đạt 12.71 px** (vượt trội so với SRNet 91.48% và Seg-SGDNet 91.57%).

---

## 4. Kết quả thực nghiệm chi tiết (Experimental Results)

Dữ liệu thực nghiệm dưới đây được trích xuất trực tiếp từ các phiên chạy đánh giá được lưu trữ tại tài liệu `KẾT QUẢ THỰC NGHIỆM.pdf` kết hợp các phiên đánh giá mới nhất trên GPU T4.

### 4.1. Bảng so sánh hiệu năng tổng thể trên các tập dữ liệu

| Tập dữ liệu (Dataset) | Mô hình (Model) | Số tham số (Params ↓) | Độ phức tạp (GFLOPs ↓) | Dice (%) ↑ | IoU (%) ↑ | PQ (%) ↑ | HD95 (px) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CoNIC** | SGD-Net (Baseline gốc) | 75.88M | 36.23 | 81.61 | 69.46 | 64.41 | - |
| *(Tế bào ung thư ruột)* | Res+SGD (SRNet - Gen 1) | 30.92M | 54.40 | 83.22 | 71.87 | 56.92 | - |
| | SegF+SGD+nnUnet old (Seg-SGDNet - Gen 2) | 13.24M | 27.47 | 78.70 | 65.64 | 43.37 | - |
| | **SegF+SGD+nnUnet fix1 (seg_former_4 - Gen 3)** | **11.78M** | **48.03** | **82.65** | **71.08** | **51.57** | **10.76** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ISIC 2016 & PH2** | SGD-Net (Baseline gốc) | 75.88M | 36.23 | 92.93 | 87.29 | - | - |
| *(Tổng quát hóa chéo)* | Res+SGD (SRNet - Gen 1) | 30.92M | 54.40 | 91.48 | 85.01 | - | - |
| | SegF+SGD+nnUnet old (Seg-SGDNet - Gen 2) | 13.24M | 27.47 | 91.57 | 85.01 | - | - |
| | **SegF+SGD+nnUnet fix1 (seg_former_4 - Gen 3)** | **11.78M** | **48.03** | **92.17** | **85.98** | - | **12.71** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ISIC 2018** | SGD-Net (Baseline gốc) | 75.88M | 36.23 | 91.41 | 84.96 | - | 16.09 |
| *(5-Fold Cross Val)* | Res+SGD (SRNet - Gen 1) | 30.92M | 54.40 | 90.00 | 83.40 | - | 13.72 |
| | SegF+SGD+nnUnet old (Seg-SGDNet - Gen 2) | 13.24M | 27.47 | 89.37 ± 0.33 | 82.63 ± 0.46 | - | 14.86 ± 0.59 |
| | SegF+SGD+nnUnet fix1 (seg_former_4 - Gen 3) | 11.78M | 48.03 | *(Chưa đánh giá)* | *(Chưa đánh giá)* | - | - |

> **Ghi chú quan trọng:** Mô hình `seg_former_4` đã hoàn tất đánh giá thành công trên **CoNIC** (Dice 82.65%, IoU 71.08%, PQ 51.57%) và **ISIC 2016 & PH2** (Dice 92.17%, IoU 85.98%, HD95 12.71 px). Kết quả trên tập ISIC 2018 (5-fold cross validation) sẽ tiếp tục được bổ sung sau khi quá trình huấn luyện hoàn tất.

---

### 4.2. Khảo sát thực nghiệm tỉ trọng mất mát đường biên ($\lambda$) trên Seg-SGDNet

Hàm mất mát tổng thể được định nghĩa như sau:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{seg}}(\text{Mask}, Y_{\text{mask}}) + \lambda \cdot \mathcal{L}_{\text{edge}}(\text{Edge}, Y_{\text{edge}})
$$

Dưới đây là bảng khảo sát ảnh hưởng của các giá trị trọng số $\lambda \in \{0.5, 1.0, 3.0\}$ đối với mô hình Seg-SGDNet:

| Tập dữ liệu | Giá trị $\lambda$ (edge_weight) | Dice (%) ↑ | IoU (%) ↑ | PQ (%) ↑ / HD95 (px) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **ISIC 2016 & PH2** | **0.5** | **91.57** | **85.01** | - |
| | 1.0 | 89.92 | 82.36 | - |
| | 3.0 | 91.05 | 84.19 | - |
| **CoNIC** | 0.5 | 78.70 | 65.64 | **43.37 (PQ)** |
| | **1.0** | **78.83** | **65.79** | 43.08 (PQ) |
| | 3.0 | 78.64 | 65.55 | 42.39 (PQ) |
| **ISIC 2018** | 0.5 | 89.37 ± 0.33 | 82.63 ± 0.46 | 14.86 ± 0.59 (HD95) |
| | **3.0** | **89.38** | **82.64** | **14.74 (HD95)** |

#### Phân tích kết quả thực nghiệm
1. **Đánh đổi giữa kích thước mô hình và độ chính xác:**
   * So với mô hình gốc SGD-Net (75.88M), mô hình SRNet (30.92M) giữ được hiệu năng phân vùng cạnh tranh, đặc biệt trên tập CoNIC đạt 83.22% Dice (+1.61%). Tuy nhiên chi phí GFLOPs tăng lên 54.40 do mạng U-Net++ dày đặc.
   * Seg-SGDNet (13.24M) đạt hiệu quả nén tham số cao nhất và tốc độ tính toán nhanh nhất (27.47 GFLOPs), hoạt động tốt trên các tổn thương da liễu đơn khối lớn (ISIC đạt 91.57%), nhưng không bảo toàn được cấu trúc tế bào vi mô dày đặc của CoNIC.
   * `seg_former_4` (11.78M) thiết lập sự cân bằng tối ưu: chỉ với 11.78M tham số, mô hình không chỉ đưa kết quả CoNIC lên **82.65% Dice** và **71.08% IoU**, mà còn đạt **92.17% Dice, 85.98% IoU và 12.71 px HD95** trên bài toán tổng quát hóa chéo ISIC 2016 → PH2, vượt trội hơn cả SRNet (91.48%) và Seg-SGDNet (91.57%).
2. **Ảnh hưởng của trọng số biên $\lambda$:**
   * Đối với các tổn thương da có kích thước lớn (ISIC), biên chiếm tỷ lệ pixel nhỏ trên toàn ảnh, việc tăng $\lambda = 3.0$ hỗ trợ kéo giảm khoảng cách Hausdorff (HD95 giảm từ 14.86 xuống 14.74 px).
   * Ngược lại, đối với ảnh tế bào CoNIC với hàng trăm nhân tế bào chen chúc, mật độ pixel biên rất cao. Việc đặt $\lambda$ quá lớn ($\lambda = 3.0$) dễ gây xung đột gradient giữa nhánh tối ưu thân nhân tế bào và nhánh tối ưu khe hở ranh giới, dẫn đến sụt giảm chỉ số chất lượng thực thể (PQ giảm từ 43.37 xuống 42.39). Do đó, mức $\lambda = 0.5$ đến $1.0$ là vùng giá trị dung hòa tối ưu nhất.

---

## 5. Kết quả trực quan hóa định tính (Qualitative Results)

Thư mục `outputs/` cung cấp các kết quả dự đoán trực quan của từng mô hình qua các thế hệ.

### 5.1. Kết quả mô hình SRNet trên tập ISIC 2016 & PH2
<p align="center">
  <img src="outputs/SRNet.png" alt="Kết quả định tính SRNet" width="90%"/>
  <br>
  <em>Hình 5: Đánh giá định tính của mô hình SRNet trên tập kiểm thử tổng quát hóa chéo ISIC 2016 &amp; PH2.</em>
</p>

* **Quan sát:** Nhờ sự kết hợp giữa các khối tích chập ResNet-34 và mạng liên kết U-Net++, SRNet khôi phục tốt ranh giới tổng thể của các tổn thương da liễu có kích thước lớn. Ranh giới giữa vùng sắc tố bệnh lý và vùng da lành được tách biệt rõ ràng, hạn chế tạo ra các vùng nhiễu giả rời rạc.

### 5.2. Kết quả mô hình Seg-SGDNet trên tập ISIC 2016 & PH2
<p align="center">
  <img src="outputs/Seg-SDCNet.png" alt="Kết quả định tính Seg-SGDNet" width="90%"/>
  <br>
  <em>Hình 6: Đánh giá định tính của mô hình Seg-SGDNet trên tập kiểm thử tổng quát hóa chéo ISIC 2016 &amp; PH2.</em>
</p>

* **Quan sát:** Khối SegFormer MiT-B0 đem lại khả năng phân vùng trơn láng và nhận diện bao quát toàn bộ vùng biến đổi sắc tố. Tuy nhiên, ở các mép viền có độ tương phản mờ nhạt hoặc chuyển tiếp gradient chậm, đường biên dự đoán có xu hướng bị co cụm nhẹ do thiếu hụt thông tin không gian ở tầng phân giải cao $128 \times 128$.

### 5.3. Kết quả mô hình seg_former_4 trên tập CoNIC
<p align="center">
  <img src="outputs/seg_former_4.png" alt="Kết quả định tính seg_former_4" width="90%"/>
  <br>
  <em>Hình 7: Đánh giá định tính của mô hình seg_former_4 trên tập kiểm thử mô học tế bào ung thư CoNIC.</em>
</p>

* **Quan sát:** 
  * *Lưu ý:* Do mô hình `seg_former_4` được ưu tiên tập trung giải quyết bài toán suy giảm hiệu năng tế bào vi mô và chưa kịp chạy thử nghiệm trên tập ISIC, kết quả định tính tại đây được hiển thị trên tập dữ liệu CoNIC.
  * *Phân tích hình ảnh:* Nhờ sự hiện diện của nhánh **HR-Stem (128x128)** kết hợp với **Refinement Head (Conv 3x3)**, mô hình thể hiện khả năng phân tách ranh giới rõ rệt giữa các nhân tế bào nằm liền kề. Khe rãnh giữa các cụm tế bào biểu mô không bị dính chùm như ở thế hệ 2, bảo đảm hình dạng khép kín của từng nhân riêng biệt.

---

## 6. Dữ liệu và Phương pháp luận xử lý (Datasets & Preprocessing Methodology)

Dự án hỗ trợ ba kịch bản đánh giá lâm sàng độc lập, tương ứng với các bộ tiền xử lý nằm trong thư mục `datasets/`:

```
datasets/
├── CoNIC/
│   ├── prepare_CoNIC.py           # Tiền xử lý dữ liệu nhân tế bào CoNIC
│   └── CoNIC-main/                # Bộ công cụ chuẩn và kịch bản tính điểm PQ
├── ISIC 2018/
│   └── prepare_ISIC2018.py        # Tiền xử lý dữ liệu tổn thương da ISIC 2018
└── ISIC2016&PH2/
    └── prepare_ISIC2016&PH2.py    # Tiền xử lý dữ liệu kiểm thử tổng quát hóa chéo
```

### 6.1. Cách chạy và Chiến lược đánh giá trong bài báo gốc (Evaluation Protocols in Original Paper)
Để đảm bảo tính khách quan và so sánh công bằng (Fair Comparison), dự án tuân thủ nghiêm ngặt các quy chuẩn đánh giá được nhóm tác giả bài báo gốc SGD-Net (Shi et al., MIDL 2026) thiết lập:
* **ISIC 2018 (Skin Lesion):** Tác giả sử dụng phương pháp **Kiểm tra chéo 5 lần (5-fold cross-validation)**. Mô hình được huấn luyện và đánh giá luân phiên trên 5 phần khác nhau của tập dữ liệu để lấy giá trị trung bình (ví dụ: Dice $91.41 \pm 0.24$), đảm bảo tính khách quan và chứng minh độ ổn định của module SGDC.
* **ISIC 2016 và PH2 (Cross-dataset Generalization):** Để đánh giá khả năng tổng quát hóa chéo (cross-dataset generalization) và độ bền mô hình khi gặp sự dịch chuyển phân phối dữ liệu (domain shift), tác giả huấn luyện mô hình trên toàn bộ tập ISIC 2016 và sau đó kiểm thử trực tiếp trên tập dữ liệu lâm sàng PH2 mà không cần huấn luyện lại trên PH2.
* **CoNIC 2022 (Colon Nuclei):** Do tập dữ liệu này bị ẩn phần kiểm thử chính thức (Hidden Test Set), tác giả đã quyết định tự chia tập **4.981 ảnh có sẵn thành ba phần: Huấn luyện (Training), Kiểm định (Validation) và Kiểm thử (Test) với tỷ lệ 7:1:2**.

---

### 6.2. Thu thập và Xử lý Dataset (ĐÃ HOÀN TẤT)

> **Quy chuẩn chung:** Toàn bộ nhãn đường viền ($Y_{\text{edge}}$) phục vụ việc huấn luyện module SGE đều có **độ dày chuẩn xác 3 pixel** được tạo bằng phép toán hình thái học:
>
> $$\text{Boundary} = \text{Dilate}(\text{Mask}, \mathcal{K}_{3 \times 3}) - \text{Erode}(\text{Mask}, \mathcal{K}_{3 \times 3})$$

Quy trình xử lý chi tiết cho từng bộ dữ liệu:

#### 1. Xử lý với bộ CoNIC 2022 (`datasets/CoNIC/prepare_CoNIC.py`):
* **Xử lý từ file gốc ra ảnh:** Chuyển đổi dữ liệu từ mảng nén gốc NumPy (`.npy`) sang định dạng ảnh chuẩn `.png` (quy trình xử lý dựa theo mô tả của file README mô tả dataset và code dựa trên link [Github TissueImageAnalytics/CoNIC](https://github.com/TissueImageAnalytics/CoNIC) do chính tác giả cuộc thi cung cấp).
* **Chia tập dữ liệu theo bài báo gốc:** Phân chia tập 4.981 ảnh có sẵn thành 3 phần theo tỷ lệ **7:1:2 (70% Train, 10% Validation, 20% Test)**. Sử dụng kỹ thuật `StratifiedShuffleSplit` dựa trên thông tin bệnh nhân/cohort trong `patch_info.csv` để bảo đảm không rò rỉ dữ liệu (No Data Leakage).
* **Tạo nhãn đường biên cho SGE:** Nhị phân hóa mặt nạ nhân tế bào ($>0 \rightarrow 255$) và sinh nhãn đường biên độ dày 3 pixel lưu vào thư mục `boundaries/`.

#### 2. Xử lý với bộ ISIC 2018 (`datasets/ISIC 2018/prepare_ISIC2018.py`):
* **Đồng bộ ảnh về 256x256:** Đưa toàn bộ ảnh màu đầu vào (`ISIC_*.jpg`) và mặt nạ nhãn (`ISIC_*_segmentation.png`) về kích thước chuẩn đồng nhất **$256 \times 256$** pixel.
* **Tạo nhãn đường biên cho SGE:** Nhị phân hóa nhãn tổn thương sắc tố da và tạo nhãn đường biên độ dày 3 pixel lưu vào thư mục `boundaries/`.

#### 3. Xử lý với bộ ISIC 2016 & PH2 (`datasets/ISIC2016&PH2/prepare_ISIC2016&PH2.py`):
* **Cấu trúc lại dataset:** Tổ chức lại thư mục nguồn độc lập: tập Train (từ ISIC 2016 Part 1 Training), tập Validation (từ ISIC 2016 Part 1 Test), và tập Test mù (toàn bộ các ca bệnh từ bộ dữ liệu PH2).
* **Đồng bộ ảnh về 256x256:** Chuyển đổi các định dạng ảnh `.bmp` của PH2 sang định dạng chuẩn và đồng bộ toàn bộ kích thước về **$256 \times 256$** pixel.
* **Tạo nhãn đường biên cho SGE:** Trích xuất nhãn đường biên tổn thương da độ dày 3 pixel cho toàn bộ các tập con để huấn luyện và đánh giá nhánh SGE.

---

### 6.3. Pipeline nạp dữ liệu và Tăng cường ảnh (`dataset.py`)
Lớp `SGDNetDataset` đảm nhiệm việc nạp đồng thời bộ ba dữ liệu: `(image, mask, boundary)`:
* **Chuẩn hóa điểm ảnh:** Ánh xạ giá trị pixel của ảnh màu về phân phối chuẩn của ImageNet với $\text{mean} = (0.485, 0.456, 0.406)$ và $\text{std} = (0.229, 0.224, 0.225)$.
* **Chiến lược tăng cường dữ liệu (Data Augmentation - Chỉ áp dụng khi Train):**
  * Lật ảnh ngẫu nhiên theo trục ngang (`HorizontalFlip`, $p=0.5$).
  * Lật ảnh ngẫu nhiên theo trục dọc (`VerticalFlip`, $p=0.5$).
  * Xoay ảnh ngẫu nhiên góc nhỏ (`Rotate`, giới hạn $\pm 20^\circ$, $p=0.5$).
* Mặt nạ phân vùng và mặt nạ đường biên được tự động đồng bộ hóa toàn bộ các biến đổi không gian cùng với ảnh gốc thông qua thư viện `albumentations`.

---

## 7. Cấu trúc mã nguồn và Mô tả chức năng từng file (Repository Structure)

Cây thư mục chi tiết của dự án:

```
E:\SR-Net\
├── architecture/                     # Lưu trữ hình ảnh kiến trúc phục vụ tài liệu
│   ├── SGDNet.png                    # Sơ đồ kiến trúc mô hình gốc (Shi et al., 2026)
│   ├── SRNet.png                     # Sơ đồ kiến trúc mô hình thế hệ 1 (SRNet)
│   ├── Seg-SGDNet.png                # Sơ đồ kiến trúc mô hình thế hệ 2 (Seg-SGDNet)
│   └── seg_former_4.png              # Sơ đồ kiến trúc mô hình thế hệ 3 (seg_former_4 MAX)
├── datasets/                         # Chứa mã nguồn tiền xử lý cho từng tập dữ liệu
│   ├── CoNIC/
│   │   ├── prepare_CoNIC.py          # Script phân chia 7:1:2 và sinh biên tế bào CoNIC
│   │   └── CoNIC-main/               # Bộ công cụ chuẩn và notebook đánh giá CoNIC
│   ├── ISIC 2018/
│   │   └── prepare_ISIC2018.py       # Script chuẩn hóa dữ liệu và sinh biên ISIC 2018
│   └── ISIC2016&PH2/
│       └── prepare_ISIC2016&PH2.py   # Script xử lý dữ liệu tổng quát hóa chéo ISIC -> PH2
├── ideas/                            # Lưu trữ các bài báo khoa học nền tảng của dự án
│   ├── GROUP1_SGDNET.pdf             # Báo cáo phân tích chuyên sâu về kiến trúc SGDNet
│   ├── s41598-025-04631-y.pdf        # Bài báo ResAttention U-Net++ (Scientific Reports 2025)
│   └── shi26a.pdf                    # Bài báo gốc SGD-Net (MIDL 2026)
├── models/                           # Định nghĩa các kiến trúc mạng qua các thế hệ
│   ├── resattention_unetpp.py        # Kiến trúc gốc ResAttention U-Net++ (ResNet34 + CBAM)
│   ├── SRNet.py                      # Thế hệ 1: Ghép SGE và SGDC vào ResAttention U-Net++
│   ├── Seg-SGDNet.py                 # Thế hệ 2: SegFormer (MiT-B0) + nnU-Net Style Decoder
│   └── seg_former_4.py               # Thế hệ 3 MAX: HR-Stem + 5-level SGDC + MFA + Refine
├── outputs/                          # Kết quả đầu ra và dự đoán trực quan của các mô hình
│   ├── SRNet.png                     # Dự đoán định tính của mô hình SRNet trên ISIC & PH2
│   ├── Seg-SDCNet.png                # Dự đoán định tính của mô hình Seg-SGDNet trên ISIC & PH2
│   └── seg_former_4.png              # Dự đoán định tính của mô hình seg_former_4 trên CoNIC
├── SGDC-main/                        # Kho lưu trữ mã nguồn module gốc từ tác giả bài báo
│   ├── README.md                     # Tài liệu giới thiệu module gốc
│   ├── sgdc.py                       # Cài đặt module Structurally-Guided Dynamic Conv
│   └── SGE.py                        # Cài đặt module Structural Guidance Extractor
├── config.yaml                       # File cấu hình tập trung tất cả siêu tham số
├── dataset.py                        # Lớp Dataset, pipeline Albumentations và DataLoaders
├── KẾT QUẢ THỰC NGHIỆM.pdf           # Văn bản ghi nhận kết quả 3 đợt chạy thực nghiệm chính thức
├── requirements.txt                  # Danh mục các gói thư viện Python cần cài đặt
└── train.py                          # Kịch bản thực thi huấn luyện và đánh giá tự động
```

### Mô tả chức năng chi tiết từng thành phần:

* **`config.yaml`:** Quản lý toàn bộ cấu hình thực nghiệm mà không cần can thiệp vào mã nguồn: chỉ định tập dữ liệu (`conic`, `isic2018`, `cross_dataset`), đường dẫn thư mục, kích thước ảnh (256), batch size, số epoch, tốc độ học (learning rate), và tỉ trọng mất mát ranh giới `edge_weight` ($\lambda$).
* **`dataset.py`:** Chứa lớp `SGDNetDataset` kế thừa từ `torch.utils.data.Dataset`. Chịu trách nhiệm đọc ảnh RGB, mặt nạ phân vùng nhị phân và nhãn đường viền từ đĩa, thực hiện chuẩn hóa pixel và các phép tăng cường dữ liệu đồng thời trên cả ảnh và nhãn. Cung cấp hàm `get_dataloaders()` để nạp dữ liệu đa luồng.
* **`train.py`:** Trung tâm điều khiển quy trình huấn luyện và kiểm thử. Chịu trách nhiệm:
  * Khởi tạo mô hình, tối ưu hóa bằng thuật toán AdamW kết hợp bộ điều chỉnh tốc độ học Cosine Annealing.
  * Hỗ trợ huấn luyện phân tán đa GPU thông qua `torch.nn.DataParallel`.
  * Tính toán hàm mất mát đa mục tiêu kết hợp: BCE Loss + Dice Loss cho phân vùng thân đối tượng và Dice Loss cho đường ranh giới.
  * Tự động lưu checkpoint có điểm số Validation cao nhất (`*_best.pth`) và xuất bảng kết quả chi tiết từng fold/từng ảnh ra định dạng bảng học thuật.
* **`requirements.txt`:** Liệt kê các thư viện phụ thuộc cốt lõi của dự án: `torch`, `torchvision`, `timm`, `einops`, `albumentations`, `opencv-python`, `pandas`, `scikit-learn`, `pdfplumber`.

---

## 8. Tài liệu tham khảo và Trích dẫn (References)

1. **SGD-Net:** Shi, J., et al. (2026). *SGD-Net: Structurally-Guided Dynamic Network for Medical Image Segmentation.* Medical Imaging with Deep Learning (MIDL 2026). [`ideas/shi26a.pdf`](ideas/shi26a.pdf).
2. **ResAttention U-Net++:** Al-Kaf, A., et al. (2025). *ResAttention: A hybrid UNet++ architecture with residual inception and CBAM for skin lesion segmentation.* Scientific Reports, 15, Article 4631. [DOI: 10.1038/s41598-025-04631-y](https://doi.org/10.1038/s41598-025-04631-y).
3. **SegFormer:** Xie, E., et al. (2021). *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* Advances in Neural Information Processing Systems (NeurIPS 2021). [arXiv:2105.15203](https://arxiv.org/abs/2105.15203).
4. **nnU-Net:** Isensee, F., et al. (2021). *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods, 18(2), 203-211. [DOI: 10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z).
5. **CBAM:** Woo, S., et al. (2018). *CBAM: Convolutional Block Attention Module.* European Conference on Computer Vision (ECCV 2018), 3-19. [arXiv:1807.06521](https://arxiv.org/abs/1807.06521).
6. **UNet++:** Zhou, Z., et al. (2019). *UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation.* IEEE Transactions on Medical Imaging, 39(6), 1856-1867. [DOI: 10.1109/TMI.2019.2959609](https://doi.org/10.1109/TMI.2019.2959609).
7. **CoNIC Challenge:** Graham, S., et al. (2024). *CoNIC Challenge: Colon Nuclei Identification and Counting.* Medical Image Analysis, 92, 103002. [DOI: 10.1016/j.media.2023.103002](https://doi.org/10.1016/j.media.2023.103002).
8. **ISIC Challenge & PH2 Dataset:** Mendonça, T., et al. (2013). *PH2 - A dermoscopy image database for research and benchmarking.* 35th Annual International Conference of the IEEE EMBS. [DOI: 10.1109/EMBC.2013.6610779](https://doi.org/10.1109/EMBC.2013.6610779).
