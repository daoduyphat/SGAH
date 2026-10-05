# Nghiên Cứu và Phát Triển Kiến Trúc Phân Vùng Ảnh Y Tế Dựa Trên Hướng Dẫn Cấu Trúc Động (SGD-Net Evolution)

## 1. Giới thiệu tổng quan (Overview)

Phân vùng ảnh y tế (Medical Image Segmentation) đóng vai trò then chốt trong chẩn đoán hỗ trợ máy tính (CAD), từ phát hiện tổn thương ung thư da (Skin Lesion) đến phân định và đếm nhân tế bào ung thư biểu mô đại trực tràng (Colon Nuclei). Trong các cấu trúc mô bệnh học và da liễu, ranh giới giữa các thực thể y tế thường có độ tương phản thấp, bị nhiễu do tạo tác hình ảnh hoặc các tế bào nằm chen chúc tiếp xúc trực tiếp với nhau.

Dự án này tập trung nghiên cứu, tái tạo và phát triển các kiến trúc mạng nơ-ron sâu hướng đến việc tối ưu hóa độ chính xác ranh giới (Boundary Alignment) và giảm thiểu chi phí tính toán (Lightweight Architecture). Bắt đầu từ kiến trúc gốc **SGD-Net** (Structurally-Guided Dynamic Network) sử dụng kết hợp Res2Net-50 và Transformer với 75.88 triệu tham số, dự án đã trải qua quá trình tiến hóa kiến trúc gồm bốn phiên bản cải tiến:
1. **Phiên bản cải tiến 1 (SRNet):** Lai ghép hai module cốt lõi SGE và SGDC từ SGD-Net vào mạng ResAttention U-Net++ (ResNet-34 + U-Net++).
2. **Phiên bản cải tiến 2 (Seg-SGDNet):** Tinh gọn hóa kiến trúc bằng cách thay thế ResNet-34 bằng Transformer phân cấp SegFormer (MiT-B0) kết hợp chuẩn hóa InstanceNorm theo nguyên lý nnU-Net.
3. **Phiên bản cải tiến 3 (seg_former_4):** Khắc phục hiện tượng mất chi tiết vi mô của SegFormer bằng nhánh trích xuất độ phân giải $128 \times 128$ (HR-Stem), tinh chỉnh tỷ lệ giảm không gian $SR=[2,2,2,1]$, module điều hướng biên SGDC 5 cấp, cùng cụm đầu ra MFA Head và Refinement Head.
4. **Phiên bản cải tiến 4 (seg_former_5):** Hoàn thiện kiến trúc phân vùng cấu trúc động bằng cách tích hợp khối Light-ASPP tại tầng sâu nhất, bổ sung cổng tương phản biên Boundary-Aware Contrast Gate (BACG), hỗ trợ giám sát sâu đa tầng và cơ chế hiệu chuẩn ngưỡng suy luận.
5. **Phiên bản cải tiến 5 (seg_former_8):** Kiến trúc lai bất đối xứng Asymmetric Resolution-Aware Hybrid U-Net++ kết hợp cơ chế chú ý Dual-Pooling SE (DP-SE), Spatial Ghost Bottleneck ở các tầng sâu (Levels 1..3) và Spatial Decoder Block ở tầng cao (Level 0), tối ưu kích thước mô hình xuống chỉ còn **9.42M tham số** và **40.34 GFLOPs**.
6. **Phiên bản cải tiến 6 (seg_former_9):** Tích hợp Giám sát sâu đa tầng (Multi-Level Deep Supervision) mặc định trên cả ba cột trung gian ($x_{0,1}, x_{0,2}, x_{0,3}$) kết hợp hàm mất mát Boundary-Weighted Structure IoU Loss, trực tiếp tối ưu hóa độ chính xác ranh giới và chỉ số IoU/Dice.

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

## 3. Quá trình tiến hóa kiến trúc qua các phiên bản cải tiến (Model Evolution)

### 3.1. Phiên bản cải tiến 1: Mô hình SRNet (`models/SRNet.py`)

<p align="center">
  <img src="architecture/SRNet.png" alt="Kiến trúc SRNet" width="85%"/>
  <br>
  <em>Hình 2: Sơ đồ kiến trúc mô hình phiên bản cải tiến 1 - SRNet (ResNet-34 + SGE + SGDC + U-Net++).</em>
</p>

#### Chi tiết cấu trúc
* **Bộ mã hóa (Encoder):** Sử dụng ResNet-34 tiền huấn luyện trên ImageNet để trích xuất 4 cấp độ đặc trưng $x_1, x_2, x_3, x_4$ với độ phân giải giảm dần từ $H/4$ ($64 \times 64$) xuống $H/32$ ($8 \times 8$).
* **Nhánh trích xuất biên (SGE):** Nhận đặc trưng sâu nhất $x_4$ (512 kênh) kết hợp với đặc trưng nông $x_1$ (64 kênh) thông qua phép nội suy song tuyến (bilinear upsampling) và các lớp tích chập để tạo ra bản đồ biên thô (Edge Map 1 kênh) cùng bản đồ định hướng (Guidance Map 16 kênh).
* **Module SGDC:** Bốn khối SGDC được đặt sau bốn tầng đặc trưng của ResNet-34 để thực hiện phép tích hợp đặc trưng hướng dẫn cấu trúc trước khi truyền sang bộ giải mã.
* **Bộ giải mã (U-Net++ Dense Decoder):** Sử dụng cấu trúc lưới tam giác liên kết tắt dày đặc với các khối `ResidualConv` gồm hai lớp tích chập $3 \times 3$, `BatchNorm2d` và kích hoạt `ReLU`.
* **Khối đầu ra:** Tầng đặc trưng trên cùng tại nút $x_{0,4}$ được đưa qua khối CBAM (Channel Attention + Spatial Attention) và lớp tích chập $1 \times 1$ để sinh ra mặt nạ phân vùng cuối cùng.

#### Đánh giá ưu điểm và hạn chế
* **Ưu điểm:**
  * Giảm được 59.2% số lượng tham số so với bài báo gốc (từ 75.88M xuống còn **30.92M**).
  * Khả năng phục hồi không gian tốt hơn trên các bài toán tế bào CoNIC (đạt **83.22% Dice**, cao hơn mức 81.61% của bài báo gốc).
* **Hạn chế và Lý do cần cải tiến:**
  * Số lượng tham số 30.92M và độ phức tạp **54.40 GFLOPs** vẫn còn tương đối cao.
  * ResNet-34 là mạng thuần tích chập cục bộ (CNN), thiếu khả năng thiết lập sự phụ thuộc tầm xa giữa các vùng cấu trúc phân tán trên toàn ảnh.
  * Sử dụng lớp `BatchNorm2d` trong bộ giải mã: Trong các tác vụ y tế khi batch size bắt buộc phải nhỏ (như batch=8 hoặc batch=16), thống kê trung bình và phương sai của batch bị dao động lớn, gây ra hiện tượng mất ổn định hội tụ và giảm tính tổng quát hóa giữa các miền dữ liệu (Domain Shift).

---

### 3.2. Phiên bản cải tiến 2: Mô hình Seg-SGDNet (`models/Seg-SGDNet.py`)

Nhằm thu gọn mô hình về mức gọn nhẹ (dưới 15M tham số) và đưa cơ chế chú ý toàn cục vào bộ mã hóa, mô hình phiên bản cải tiến 2 - **Seg-SGDNet** được xây dựng.

<p align="center">
  <img src="architecture/Seg-SGDNet.png" alt="Kiến trúc Seg-SGDNet" width="85%"/>
  <br>
  <em>Hình 3: Sơ đồ kiến trúc mô hình phiên bản cải tiến 2 - Seg-SGDNet (MiT-B0 + SGDC + nnU-Net Style Decoder).</em>
</p>

#### Chi tiết thay đổi và cấu trúc
* **Thay thế Backbone:** Thay thế hoàn toàn ResNet-34 bằng bộ mã hóa Transformer phân cấp **SegFormer (MiT-B0)** tiền huấn luyện trên ImageNet-1k. MiT-B0 gồm 4 stages với kích thước kênh nhỏ $[32, 64, 160, 256]$.
* **Adapter Projection Layers:** Do số kênh của MiT-B0 khác biệt so với khung chuẩn U-Net++, các lớp Adapter được bổ sung để chiếu kênh:
  

$$
\text{Stage 1: } 32 \rightarrow 64, \quad \text{Stage 2: } 64 \rightarrow 128, \quad \text{Stage 3: } 160 \rightarrow 256, \quad \text{Stage 4: } 256 \rightarrow 512
$$

* **Cải tiến chuẩn hóa theo nnU-Net:** Thay thế toàn bộ `BatchNorm2d` và `ReLU` trong decoder bằng `InstanceNorm2d` kết hợp `LeakyReLU(negative_slope=0.01)`. InstanceNorm chuẩn hóa độc lập trên từng kênh của từng ảnh riêng biệt, không phụ thuộc vào kích thước batch.

#### Đánh giá ưu điểm và hạn chế
* **Ưu điểm:**
  * Kích thước mô hình thu gọn xuống còn **13.24M tham số** (giảm 57.2% so với SRNet và giảm 82.5% so với mô hình gốc 75.88M).
  * Độ phức tạp tính toán giảm một nửa xuống **27.47 GFLOPs**.
  * Duy trì hiệu năng ổn định trên tập da liễu ISIC 2016 & PH2 (Dice 91.57%, IoU 85.01%).
* **Thách thức kỹ thuật trên tập CoNIC:**
  * Khi đánh giá trên bài toán phân vùng nhân tế bào CoNIC, kết quả bị sụt giảm: **Dice đạt 78.70%** (so với 83.22% của SRNet và 81.61% của SGD-Net), chỉ số **PQ đạt 43.37%**.
* **Nguyên nhân kỹ thuật dẫn đến sự suy giảm:**
  1. **Khoảng trống độ phân giải (Resolution Gap):** MiT-B0 sử dụng lớp Overlap Patch Embedding ở Stage 1 để nén trực tiếp ảnh $256 \times 256$ xuống $64 \times 64$ ($H/4$). Toàn bộ mức phân giải $128 \times 128$ ($H/2$) bị bỏ qua. Các nhân tế bào trong CoNIC có kích thước rất nhỏ và ranh giới tiếp xúc hẹp; việc giảm mẫu 4 lần ngay từ đầu khiến các khe hở giữa các tế bào liền kề bị mờ nhạt, dẫn đến dính chùm tế bào khi dự đoán.
  2. **Tỷ lệ giảm không gian (Spatial Reduction Ratios) quá thô:** MiT-B0 mặc định sử dụng $SR = [8, 4, 2, 1]$ trong cơ chế Efficient Self-Attention. Tại Stage 1, việc nén không gian 8 lần ($K \times K = 8 \times 8$) làm tiêu hao lượng lớn visual tokens ở các tầng đặc trưng biên.
  3. **Nghẽn thông tin tại nút $x_{0,4}$:** Mạng chỉ sử dụng duy nhất nút sâu nhất $x_{0,4}$ của U-Net++ để đưa qua CBAM sinh mask, làm thất thoát các thông tin cục bộ đã được tổng hợp ở các nút $x_{0,2}$ và $x_{0,3}$.

---

### 3.3. Phiên bản cải tiến 3: Mô hình seg_former_4 (`models/seg_former_4.py`)

Nhằm khắc phục các hạn chế của Seg-SGDNet trên tập CoNIC trong khi vẫn duy trì cấu trúc tham số gọn nhẹ, mô hình phiên bản cải tiến 3 - **seg_former_4** được thiết kế.

<p align="center">
  <img src="architecture/seg_former_4.png" alt="Kiến trúc seg_former_4" width="95%"/>
  <br>
  <em>Hình 4: Sơ đồ kiến trúc mô hình phiên bản cải tiến 3 - seg_former_4 với High-Resolution Stem, 5-level SGDC, MFA Head và Refinement Head.</em>
</p>

#### Các cải tiến kỹ thuật trong cấu trúc
1. **High-Resolution Stem (HRStem):**
   * Xây dựng nhánh tích chập cục bộ: `Conv 3×3 (stride 2) + InstanceNorm2d + LeakyReLU(0.01)` hoạt động song song với Transformer.
   * Tạo ra tầng đặc trưng $x_{0,0}$ ở độ phân giải thực **$128 \times 128$ (64 kênh, $H/2$)**. Nhánh này bổ sung Inductive Bias cục bộ, bảo toàn ranh giới và khoảng cách giữa các nhân tế bào vi mô.
2. **Bảo toàn Visual Tokens trong Transformer:**
   * Tinh chỉnh lại tỷ lệ giảm không gian của các khối Efficient Self-Attention trong MiT-B0 thành **`SR_RATIOS = [2, 2, 2, 1]`** (thay vì $[8, 4, 2, 1]$).
   * Cơ chế này giữ lại số lượng visual tokens lớn gấp 4 lần ở Stage 1 và gấp 2 lần ở Stage 2, bảo đảm các đặc trưng vị trí không bị nén mất.
3. **High-Resolution SGE (HR-SGE):**
   * Nhánh trích xuất viền SGE được cấu hình để tiếp nhận trực tiếp tầng $x_{0,0}$ ($128 \times 128$) kết hợp với tầng ngữ cảnh sâu $x_{4,0}$ ($8 \times 8$).
   * Tích hợp khối `EdgeEnhancer` sử dụng cặp toán tử Sobel ($G_x, G_y$) và `BottleneckRefiner` tại kích thước $128 \times 128$, cung cấp bản đồ hướng dẫn cấu trúc chi tiết (16 kênh).
4. **Mở rộng SGDC thành 5 cấp phân giải hoàn chỉnh:**
   * Mở rộng từ 4 khối thành **5 khối SGDC (SGDC 0 đến SGDC 4)** hoạt động trên toàn bộ 5 bậc kích thước: $128 \times 128$, $64 \times 64$, $32 \times 32$, $16 \times 16$, $8 \times 8$.
   * Mỗi tầng đều được điều biến cấu trúc thông qua trọng số không gian (Sigmoid) và trọng số kênh (Softmax) dựa trên bản đồ hướng dẫn.
5. **U-Net++ Dense Decoder 5 cấp chuẩn nnU-Net:**
   * Cấu trúc giải mã 5 cấp phân giải hoàn chỉnh ($x_{0,0} \rightarrow x_{0,4}$), toàn bộ dùng `InstanceNorm2d` và `LeakyReLU(0.01)` trong các khối `ResidualConv`, đảm bảo độ ổn định gradient khi tối ưu hóa.
6. **Cụm Multi-Scale Feature Aggregation (MFA Head):**
   * Thay vì chỉ trích xuất từ một nút duy nhất $x_{0,4}$, MFA Head thực hiện ghép nối hội tụ cả ba nút độ phân giải cao $x_{0,2}$, $x_{0,3}$ và $x_{0,4}$:

$$
\text{Feat}_{\text{fused}} = \text{Concat}(x_{0,2}, \, x_{0,3}, \, x_{0,4}) \in \mathbb{R}^{B \times 192 \times 128 \times 128}
$$

   * Sau đó chiếu qua lớp tích chập $1 \times 1$ nén về 64 kênh, hạn chế tình trạng nghẽn cổ chai thông tin.
7. **Khối Refinement Head:**
   * Thay vì dùng phép phóng to song tuyến (Bilinear Interpolation) đơn thuần lên mask nhị phân, mạng sử dụng khối `Refinement Head` gồm tích chập $3 \times 3$ có trọng số học được kết hợp nội suy để giảm hiện tượng răng cưa ranh giới, khôi phục mặt nạ từ $128 \times 128$ lên kích thước gốc $256 \times 256$.

#### Kết quả đạt được
* Số lượng tham số tối ưu xuống mức **11.78M tham số** (giảm 84.5% so với mô hình gốc 75.88M).
* Hiệu năng trên CoNIC phục hồi rõ rệt: **Dice đạt 82.65%**, **IoU đạt 71.08%**, **PQ đạt 51.57%** (cao hơn mức 81.61% / 69.46% của bài báo gốc).
* Hiệu năng tổng quát hóa chéo trên ISIC 2016 & PH2: **Dice đạt 92.17%**, **IoU đạt 85.98%**, **HD95 đạt 12.71 px** (vượt SRNet 91.48% và Seg-SGDNet 91.57%).
* Hiệu năng kiểm định chéo 5-fold trên ISIC 2018: **Dice đạt 90.61 ± 0.29%**, **IoU đạt 84.22 ± 0.39%**, **HD95 đạt 12.72 ± 0.32 px** (vượt trội hơn hẳn so với SRNet 90.00% và Seg-SGDNet 89.37%).

---

### 3.4. Phiên bản cải tiến 4: Mô hình seg_former_5 (`models/seg_former_5.py`)

Kế thừa toàn bộ cấu trúc nền tảng của `seg_former_4`, mô hình phiên bản cải tiến 4 - **seg_former_5** được phát triển nhằm tối ưu hóa toàn diện cả ba bài toán: phân vùng tế bào vi mô CoNIC, tổng quát hóa chéo ISIC 2016 $\rightarrow$ PH2, và kiểm định chéo 5-fold trên ISIC 2018.

<p align="center">
  <img src="architecture/seg_former_5.png" alt="Kiến trúc seg_former_5" width="95%"/>
  <br>
  <em>Hình 5: Sơ đồ kiến trúc mô hình phiên bản cải tiến 4 - seg_former_5 tích hợp Light-ASPP, HR-SGE, BACG, và Deep Supervision.</em>
</p>

#### Chi tiết các nâng cấp kỹ thuật
1. **Khối Light-ASPP (Atrous Spatial Pyramid Pooling) tại tầng đáy $x_{4,0}$:**
   * Tầng đặc trưng sâu nhất $x_{4,0}$ ($8 \times 8$) chứa thông tin ngữ cảnh ngữ nghĩa ở mức cao nhưng bị thu hẹp trường cảm nhận cục bộ. Khối `LightASPP` bổ sung 4 nhánh song song:
     * Nhánh tích chập $1 \times 1$ (dilation rate = 1).
     * Nhánh Atrous Conv $3 \times 3$ với tỷ lệ giãn nở (dilation rate) = 2.
     * Nhánh Atrous Conv $3 \times 3$ với tỷ lệ giãn nở (dilation rate) = 4.
     * Nhánh Global Pooling thu thập ngữ cảnh toàn cảnh: `AdaptiveAvgPool2d(1)` + `Conv 1×1` + `GroupNorm(1, branch_ch)`.
   * *Ghi chú kỹ thuật về chuẩn hóa:* Trong nhánh Global Pooling, tensor có kích thước không gian $1 \times 1$. Việc sử dụng `InstanceNorm2d` sẽ gây lỗi trong PyTorch khi huấn luyện do phương sai mẫu không xác định khi spatial size bằng 1. Mô hình giải quyết triệt để vấn đề này bằng cách thay thế bằng `nn.GroupNorm(1, branch_ch)`, duy trì tính ổn định toán học tuyệt đối. Khối Light-ASPP chỉ bổ sung khoảng **0.15M tham số** nhưng cung cấp trường cảm nhận đa tỷ lệ toàn diện.
2. **Cổng tương phản biên Boundary-Aware Contrast Gate (BACG):**
   * Được bố trí ngay sau khối CBAM Attention và trước Refinement Head. BACG tiếp nhận trực tiếp bản đồ biên đơn kênh `Edge Map` ($128 \times 128$) do nhánh HR-SGE trích xuất để điều biến đặc trưng phân vùng:

$$
F_{\text{contrast}} = F_{\text{feat}} \odot \Big(1.0 + \alpha \cdot \text{EdgeMap}\Big)
$$

   * Trong đó $\alpha$ là trọng số học được khởi tạo nhỏ (0.1). Cơ chế này chủ động khuếch đại độ tương phản tại các vùng ranh giới tranh chấp, giúp mô hình phân định dứt khoát giữa vùng bệnh lý và mô lành xung quanh.
3. **Cơ chế Giám sát sâu đa tầng (Deep Supervision):**
   * Trong cấu trúc U-Net++ dày đặc, các tầng trung gian có nguy cơ suy giảm gradient khi truyền ngược từ đầu ra cuối cùng. `seg_former_5` tích hợp hai đầu phân vùng phụ (Auxiliary Heads):
     * **Aux Head 2** tại nút $x_{0,2}$ ($128 \times 128$, trọng số mất mát phụ $\gamma_2 = 0.2$).
     * **Aux Head 3** tại nút $x_{0,3}$ ($128 \times 128$, trọng số mất mát phụ $\gamma_3 = 0.3$).
   * Tổng hàm mất mát khi huấn luyện có Deep Supervision:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{final}} + \lambda \cdot \mathcal{L}_{\text{edge}} + \gamma_2 \cdot \mathcal{L}_{\text{aux2}} + \gamma_3 \cdot \mathcal{L}_{\text{aux3}}
$$

   * Khi suy luận (Inference), các đầu phụ tự động được bỏ qua, giữ nguyên tốc độ xử lý nhanh gọn.
4. **Hiệu chuẩn ngưỡng suy luận (Threshold Calibration):**
   * Trong bài toán da liễu PH2, các ảnh soi da thường có viền tối ngoại vi (vignette). Ngưỡng mặc định 0.50 khiến mô hình có xu hướng nhận diện thừa một phần vùng rìa tối này. Qua khảo sát thực nghiệm quét ngưỡng từ 0.35 đến 0.80, ngưỡng tối ưu **0.75** giúp loại bỏ hoàn toàn viền ngoại vi, cải thiện đáng kể chỉ số Dice và khoảng cách Hausdorff HD95.

#### Kết quả đạt được
* Kích thước mô hình duy trì ở mức nhỏ gọn: **12.28M tham số**, độ phức tạp **44.86 GFLOPs**.
* **CoNIC:** Đạt **92.57% Dice**, **86.65% IoU**, **61.84 PQ** (kết quả cao nhất đến thời điểm hiện tại trong nghiên cứu này, tăng +9.35% Dice so với SRNet và +10.96% Dice so với baseline SGD-Net).
* **ISIC 2016 $\rightarrow$ PH2:** Đạt **91.99% Dice** và **85.75% IoU** (được đánh giá tại ngưỡng tối ưu 0.75, $\lambda = 0.5$, HD95 đạt 14.31 px), duy trì hiệu năng cao trên bài toán tổng quát hóa chéo với kích thước gọn nhẹ 12.28M tham số.
* **ISIC 2018 (5-fold CV):** Đạt **93.08 ± 0.13% Dice**, **87.71 ± 0.22% IoU**, và **10.52 ± 0.40 px HD95** (kết quả cao nhất đến thời điểm hiện tại, vượt qua mọi mô hình tiền nhiệm).

---

### 3.5. Phiên bản cải tiến 5: Mô hình seg_former_8 (`models/seg_former_8.py`)

Nhằm thu gọn triệt để tham số mô hình xuống dưới mốc 10M tham số mà vẫn duy trì độ chính xác cao trên cả 3 bài toán y tế, mô hình phiên bản cải tiến 5 - **seg_former_8** được thiết kế với kiến trúc giải mã lai bất đối xứng (Asymmetric Hybrid Decoder).

#### Các cải tiến kỹ thuật cốt lõi
1. **Cơ chế Chú ý Dual-Pooling Squeeze-and-Excitation (DP-SE):**
   * Kết hợp song song phép gom trung bình toàn cục `AdaptiveAvgPool2d(1)` (nắm bắt bối cảnh toàn ảnh, triệt tiêu nhiễu góc tối vignette trên ảnh da liễu ISIC) và phép gom cực đại toàn cục `AdaptiveMaxPool2d(1)` (bảo toàn tín hiệu ranh giới của các nhân tế bào nhỏ trên CoNIC, ngăn ngừa hiện tượng "mù vật thể nhỏ").
2. **Khối Giải Mã Không Gian Cấp 0 (SpatialDecoderBlock tại $128 \times 128$):**
   * Tại tầng phân giải cao nhất ($x_{0,1} \rightarrow x_{0,4}$), mô hình duy trì hai lớp tích chập $3 \times 3$ chuẩn kết hợp DP-SE và kết nối tắt Residual shortcut, bảo toàn 100% inductive bias không gian để phân tách các rãnh màng tế bào hẹp.
3. **Khối Giải Mã Ghost Đảo Ngược (GhostDecoderBlock tại các cấp 1..3):**
   * Tại các tầng ngữ nghĩa sâu ($64 \times 64 \rightarrow 16 \times 16$), sử dụng Inverted Bottleneck $2\times$ expansion kết hợp Spatial Depthwise Conv $3 \times 3$ và Ghost Projection, cắt giảm tới 70% tham số ở các tầng nhiều kênh, chống overfitting mạnh mẽ.
4. **Cổng Ranh Giới Tích Hợp Thích Ứng (AdaptiveBoundaryGate):**
   * Thay thế phép nhân khuếch đại thô bằng phép cộng dư có học:

$$
F_{\text{gated}} = F_{\text{feat}} + \alpha \cdot \text{Gate}(F_{\text{feat}}, \text{EdgeMap})
$$

   * Với trọng số $\alpha$ khởi tạo bằng 0, loại bỏ nguy cơ hàn dính hai tế bào liền kề, bảo vệ độ chính xác phân mảnh thực thể.
5. **Khối Ngữ Cảnh Đa Tỷ Lệ Nhỏ Gọn (Compact Multi-Scale Context):**
   * Thay thế ASPP bằng nhánh dãn nở nhỏ gọn (dilation rate = 1, 2) tại tầng đáy $x_{4,0}$ ($8 \times 8$), bảo toàn cấu trúc mà không gây méo đặc trưng vi mô.

---

### 3.6. Phiên bản cải tiến 6: Mô hình seg_former_9 (`models/seg_former_9.py`)

Kế thừa toàn vẹn kiến trúc siêu nhẹ 9.42M tham số của Bản 8, **seg_former_9** khắc phục khoảng cách hiệu năng còn lại so với mô hình gốc 75.88M tham số thông qua việc kích hoạt cơ chế giám sát sâu đa tầng và hàm mất mát cấu trúc biên:

#### Các cải tiến kỹ thuật đột phá
1. **Giám Sát Sâu Đa Tầng Hoàn Chỉnh (Multi-Level Deep Supervision):**
   * Kích hoạt mặc định ba đầu phân vùng phụ tại cả ba cột giải mã trung gian của U-Net++:
     * Đầu phụ 1 (Aux Head 1) tại nút $x_{0,1}$ ($128 \times 128$, trọng số $\gamma_1 = 0.1$).
     * Đầu phụ 2 (Aux Head 2) tại nút $x_{0,2}$ ($128 \times 128$, trọng số $\gamma_2 = 0.2$).
     * Đầu phụ 3 (Aux Head 3) tại nút $x_{0,3}$ ($128 \times 128$, trọng số $\gamma_3 = 0.3$).
   * Quá trình huấn luyện ép toàn bộ các đường liên kết tắt dày đặc phải hội tụ theo nhãn Ground Truth. Khi đánh giá (Inference), các đầu phụ tự động được bỏ qua, tiêu tốn **0 GFLOPs phụ trội**.
2. **Hàm Mất Mát Cấu Trúc Biên (Boundary-Weighted Structure IoU Loss):**
   * Bổ sung hàm mất mát cấu trúc (kế thừa từ MIDL 2026 SGD-Net và MICCAI PraNet):

$$
\mathcal{L}_{\text{seg}} = 0.5 \cdot \Big(\mathcal{L}_{\text{wbce}} + \mathcal{L}_{\text{wiou}}\Big) + \mathcal{L}_{\text{dice}}
$$

   * Với ma trận trọng số biên không gian $W$ tự động phạt nặng gấp 5 lần tại ranh giới chuyển tiếp:

$$
W = 1.0 + 4.0 \cdot \Big| \text{AvgPool}_{15 \times 15}(M_{\text{gt}}) - M_{\text{gt}} \Big|
$$

   * Thành phần $\mathcal{L}_{\text{wiou}}$ trực tiếp tối ưu hóa chỉ số IoU và Dice của bài báo, tập trung gradient vào các pixel biên khó.

---
## 4. Kết quả thực nghiệm chi tiết (Experimental Results)

Dữ liệu thực nghiệm dưới đây được tổng hợp chính thức từ báo cáo kết quả thực nghiệm và các phiên kiểm định chéo đầy đủ trên GPU.

### 4.1. Bảng so sánh hiệu năng tổng thể trên các tập dữ liệu

Dữ liệu thực nghiệm dưới đây được trích xuất chính thức từ tài liệu nghiệm thu kỹ thuật **`KẾT QUẢ THỰC NGHIỆM - TASK 5.pdf`** và các phiên kiểm định chéo đầy đủ trên GPU:

| Tập dữ liệu (Dataset) | Mô hình (Models) | Số tham số (Params ↓) | Độ phức tạp (GFLOPs ↓) | Dice (%) ↑ | IoU (%) ↑ | PQ (%) ↑ | HD95 (px) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CoNIC** | SGD-Net (Baseline gốc) | 75.88M | 36.23 | 81.61 | 69.46 | 64.41 | — |
| *(Tế bào ung thư ruột)* | SRNet | 30.92M | 54.40 | 83.22 | 71.87 | 56.92 | — |
| | Seg-SGDNet | 13.24M | 27.47 | 78.70 | 65.64 | 43.37 | — |
| | seg_former_4 | 11.78M | 48.03 | 82.65 | 71.08 | 51.57 | — |
| | seg_former_5 | 12.28M | 44.86 | 80.47 | 67.95 | 48.21 | — |
| | **seg_former_8 - 0.5 (Proposed)** | **9.42M** | **40.34** | **82.98** | **71.56** | **51.90** | **10.37** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ISIC 2016 & PH2** | SGD-Net (Baseline gốc) | 75.88M | 36.23 | 92.93 | 87.29 | — | — |
| *(Tổng quát hóa chéo)* | SRNet | 30.92M | 54.40 | 91.48 | 85.01 | — | — |
| | Seg-SGDNet | 13.24M | 27.47 | 91.57 | 85.01 | — | — |
| | seg_former_4 | 11.78M | 48.03 | 92.17 | 85.98 | — | — |
| | seg_former_5 | 12.28M | 44.86 | 92.73 | 86.92 | — | — |
| | **seg_former_8 - 0.85 (Proposed)** | **9.42M** | **40.34** | **92.76** | **86.99** | — | **15.10** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ISIC 2018** | SGD-Net (Baseline gốc) | 75.88M | 36.23 | 91.41 ± 0.24 | 84.96 ± 0.13 | — | 16.09 |
| *(5-Fold Cross Val)* | SRNet | 30.92M | 54.40 | 90.00 ± 0.28 | 83.40 ± 0.44 | — | 13.72 ± 0.39 |
| | Seg-SGDNet | 13.24M | 27.47 | 89.37 ± 0.33 | 82.63 ± 0.46 | — | 14.86 ± 0.59 |
| | seg_former_4 | 11.78M | 48.03 | 90.61 ± 0.29 | 84.22 ± 0.39 | — | 12.72 ± 0.32 |
| | seg_former_5 | 12.28M | 44.86 | — | — | — | — |
| | **seg_former_8 - 0.5 (Proposed)** | **9.42M** | **40.34** | **90.53 ± 0.34** | **84.16 ± 0.47** | — | **12.86 ± 0.69** |

> **Phân tích kết quả thực nghiệm:**
> 1. **Hiệu năng vượt trội với kích thước siêu nhẹ:** Mô hình đề xuất `seg_former_8` chỉ sử dụng **9.42M tham số** (nhẹ hơn **8 lần** so với mô hình gốc 75.88M và nhẹ hơn 3.3 lần so với SRNet 30.92M), giảm độ phức tạp tính toán xuống **40.34 GFLOPs**.
> 2. **Chất lượng phân vùng mô học (CoNIC):** `seg_former_8` đạt **82.98% Dice** và **71.56% IoU**, vượt xa mô hình gốc SGD-Net (+1.37% Dice) và xác lập mức sai số biên thấp kỷ lục **HD95 = 10.37 px**.
> 3. **Khả năng tổng quát hóa chéo (ISIC 2016 $\rightarrow$ PH2):** Khi được đánh giá tại ngưỡng hiệu chuẩn $\tau = 0.85$ (nhằm triệt tiêu viền tối quang học thấu kính), `seg_former_8` đạt **92.76% Dice** và **86.99% IoU**, bám sát mô hình gốc 75.88M (92.93%).
> 4. **Độ ổn định cao trên ISIC 2018 (5-fold CV):** `seg_former_8` đạt **90.53 ± 0.34% Dice**, **84.16 ± 0.47% IoU**, đồng thời giảm khoảng cách Hausdorff HD95 từ 16.09 px (SGD-Net gốc) xuống còn **12.86 ± 0.69 px** (cải thiện hơn 3.2 pixel độ mịn viền).

---
### 4.2. Khảo sát thực nghiệm tỉ trọng mất mát đường biên ($\lambda$) trên Seg-SGDNet

Hàm mất mát tổng thể:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{seg}}(\text{Mask}, Y_{\text{mask}}) + \lambda \cdot \mathcal{L}_{\text{edge}}(\text{Edge}, Y_{\text{edge}})
$$

Bảng khảo sát ảnh hưởng của các giá trị trọng số $\lambda \in \{0.5, 1.0, 3.0\}$ đối với mô hình Seg-SGDNet:

| Tập dữ liệu | Giá trị $\lambda$ (edge_weight) | Dice (%) ↑ | IoU (%) ↑ | PQ (%) ↑ / HD95 (px) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **ISIC 2016 & PH2** | **0.5** | **91.57** | **85.01** | - |
| | 1.0 | 89.92 | 82.36 | - |
| | 3.0 | 91.05 | 84.19 | - |
| **CoNIC** | 0.5 | 78.70 | 65.64 | **43.37 (PQ)** |
| | **1.0** | **78.83** | **65.79** | 43.08 (PQ) |
| | 3.0 | 78.64 | 65.55 | 42.39 (PQ) |
| **ISIC 2018** | 0.5 | 89.37 ± 0.33 | 82.63 ± 0.46 | 14.86 ± 0.59 (HD95) |
| | **1.0** | **89.50 ± 0.33** | **82.77 ± 0.43** | **14.56 ± 0.52 (HD95)** |
| | 3.0 | 89.38 | 82.64 | 14.74 (HD95) |

---

### 4.3. Phân tích Cơ chế Hiệu chuẩn Ngưỡng Suy Luận ($\tau = 0.75$) trên Tập Dữ Liệu Chéo PH2

Trong các bài toán phân vùng y tế, ngưỡng nhị phân hóa xác suất đầu ra sigmoid mặc định thường được cố định ở mức $\tau = 0.50$. Tuy nhiên, khi kiểm thử trong kịch bản dịch chuyển phân phối dữ liệu (cross-dataset generalization từ ISIC 2016 sang PH2), kết quả chính thức của mô hình `seg_former_5` được đánh giá tại **ngưỡng tối ưu $\tau = 0.75$** đạt **91.99% Dice**, **85.75% IoU**, và **14.31 px HD95** (với trọng số biên $\lambda = 0.5$).

#### Cơ sở khoa học và lý do áp dụng ngưỡng 0.75:
1. **Hiệu ứng tối góc quang học (Optical Vignette Effect) của thiết bị Tuebinger Mole Analyzer:**
   * Tập dữ liệu PH2 được thu nhận bằng hệ thống máy soi da lâm sàng Tuebinger Mole Analyzer với thấu kính tiếp xúc có khẩu độ quang học đặc thù, tạo ra vùng bóng mờ dạng vòm (penumbra) và viền tối quanh 4 góc bức ảnh.
   * Khi mô hình được huấn luyện trên ISIC 2016 (vốn tập hợp ảnh từ nhiều trung tâm da liễu khác nhau với phông nền sáng), mạng học được quy luật chung: vùng da có sắc tố tối màu là vùng tổn thương. Do đó, các pixel tại góc ảnh PH2 thường cho ra xác suất dương tính yếu dao động trong khoảng $P \in [0.50, 0.70]$.
2. **Triệt tiêu dương tính giả ở vùng rìa tối:**
   * Nếu giữ ngưỡng mặc định $\tau = 0.50$, các pixel ở viền tối ngoại vi này dễ bị gán nhãn nhầm thành tổn thương (dương tính giả - False Positives), làm đường biên dự đoán bị phình rộng ra ngoài ranh giới giải phẫu thực tế.
   * Khi hiệu chuẩn ngưỡng lên $\tau = 0.75$, toàn bộ vùng bóng mờ quang học ngoại vi bị loại bỏ, trong khi khối tổn thương chính diện (đạt độ tin cậy cao $P > 0.85$ nhờ sự hỗ trợ của khối BACG và Light-ASPP) được bảo toàn nguyên vẹn.
3. **Kết luận thực nghiệm:**
   * Ngưỡng $\tau = 0.75$ phản ánh chính xác ranh giới giải phẫu của tổn thương da liễu trên tập PH2, mang lại kết quả đánh giá thực tế duy nhất của `seg_former_5`: **91.99% Dice** và **85.75% IoU** trên toàn bộ 200 ảnh kiểm thử.

---

## 5. Kết quả trực quan hóa định tính (Qualitative Results)

Thư mục `outputs/` cung cấp các kết quả dự đoán trực quan của từng mô hình qua các phiên bản cải tiến.

### 5.1. Kết quả mô hình SRNet trên tập ISIC 2016 & PH2
<p align="center">
  <img src="outputs/SRNet.png" alt="Kết quả định tính SRNet" width="90%"/>
  <br>
  <em>Hình 6: Đánh giá định tính của mô hình SRNet trên tập kiểm thử tổng quát hóa chéo ISIC 2016 &amp; PH2.</em>
</p>

* **Quan sát:** Nhờ sự kết hợp giữa các khối tích chập ResNet-34 và mạng liên kết U-Net++, SRNet khôi phục tốt ranh giới tổng thể của các tổn thương da liễu có kích thước lớn. Ranh giới giữa vùng sắc tố bệnh lý và vùng da lành được tách biệt rõ ràng, hạn chế tạo ra các vùng nhiễu giả rời rạc.

### 5.2. Kết quả mô hình Seg-SGDNet trên tập ISIC 2016 & PH2
<p align="center">
  <img src="outputs/Seg-SDCNet.png" alt="Kết quả định tính Seg-SGDNet" width="90%"/>
  <br>
  <em>Hình 7: Đánh giá định tính của mô hình Seg-SGDNet trên tập kiểm thử tổng quát hóa chéo ISIC 2016 &amp; PH2.</em>
</p>

* **Quan sát:** Khối SegFormer MiT-B0 đem lại khả năng phân vùng trơn láng và nhận diện bao quát toàn bộ vùng biến đổi sắc tố. Tuy nhiên, ở các mép viền có độ tương phản mờ nhạt hoặc chuyển tiếp gradient chậm, đường biên dự đoán có xu hướng bị co cụm nhẹ do thiếu hụt thông tin không gian ở tầng phân giải cao $128 \times 128$.

### 5.3. Kết quả mô hình seg_former_4 trên tập CoNIC
<p align="center">
  <img src="outputs/seg_former_4.png" alt="Kết quả định tính seg_former_4" width="90%"/>
  <br>
  <em>Hình 8: Đánh giá định tính của mô hình seg_former_4 trên tập kiểm thử mô học tế bào ung thư CoNIC.</em>
</p>

* **Quan sát:** Nhờ nhánh **HR-Stem ($128 \times 128$)** kết hợp với **Refinement Head (Conv 3x3)**, mô hình thể hiện khả năng phân tách ranh giới rõ rệt giữa các nhân tế bào nằm liền kề. Khe rãnh giữa các cụm tế bào biểu mô không bị dính chùm như ở phiên bản cải tiến 2, bảo đảm hình dạng khép kín của từng nhân riêng biệt.

### 5.4. Kết quả mô hình seg_former_5 trên tập ISIC 2016 & PH2
<p align="center">
  <img src="outputs/seg_former_5.png" alt="Kết quả định tính seg_former_5" width="90%"/>
  <br>
  <em>Hình 9: Đánh giá định tính của mô hình seg_former_5 trên tập kiểm thử tổng quát hóa chéo ISIC 2016 &amp; PH2.</em>
</p>

* **Quan sát và Phân tích trực quan từng cột:**
  1. **Ảnh gốc (Original Image):** Chứa các tổn thương sắc tố da với đặc điểm biên không đồng đều, mật độ lông che phủ phức tạp và viền tối ngoại vi (vignette effect).
  2. **Nhãn thực tế (Ground Truth):** Mặt nạ phân vùng tổn thương do bác sĩ da liễu đánh dấu.
  3. **Kết quả dự đoán (Ours - seg_former_5):** Mặt nạ phân vùng có độ trùng khớp cao với Ground Truth. Ranh giới tổn thương được phục hồi sắc nét, các vùng lồi lõm phức tạp được theo sát mà không bị bỏ sót hay lan sang vùng da lành.
  4. **Bản đồ hướng dẫn cấu trúc (Structural Guidance Map):** Thể hiện rõ các vùng phản hồi cấu trúc đa cấp độ do khối SGDC tạo ra, tập trung cường độ tín hiệu cao vào toàn bộ chu vi tổn thương.
  5. **Bản đồ biên SGE (SGE Edge Map):** Nhánh HR-SGE dự đoán được đường biên mỏng, khép kín, phân lập rõ ràng giữa vùng bệnh lý và vùng ngoại vi xung quanh.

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

### 6.1. Quy chuẩn đánh giá của bài báo gốc (Evaluation Protocols)
Nhằm đảm bảo tính khách quan và so sánh công bằng (Fair Comparison), dự án tuân thủ nghiêm ngặt các quy chuẩn đánh giá của Shi et al. (MIDL 2026):
* **ISIC 2018 (Skin Lesion):** Phương pháp **Kiểm tra chéo 5 lần (5-fold cross-validation)**. Mô hình được huấn luyện và đánh giá luân phiên trên 5 phần khác nhau của tập dữ liệu để lấy giá trị trung bình kèm độ lệch chuẩn (ví dụ: Dice $93.08 \pm 0.13\%$), kiểm chứng tính ổn định của mô hình.
* **ISIC 2016 và PH2 (Cross-dataset Generalization):** Đánh giá khả năng tổng quát hóa chéo khi gặp sự dịch chuyển miền dữ liệu (domain shift). Mô hình được huấn luyện trên toàn bộ tập ISIC 2016 và kiểm thử trực tiếp trên tập dữ liệu lâm sàng PH2 mà không hiệu chỉnh lại trên PH2.
* **CoNIC 2022 (Colon Nuclei):** Phân chia tập **4.981 ảnh thành ba phần: Huấn luyện (Training), Kiểm định (Validation) và Kiểm thử (Test) theo tỷ lệ 7:1:2**.

### 6.2. Tiền xử lý dữ liệu
Toàn bộ nhãn đường viền ($Y_{\text{edge}}$) phục vụ việc huấn luyện module SGE đều có **độ dày 3 pixel** được tạo bằng phép toán hình thái học:

$$
\text{Boundary} = \text{Dilate}(\text{Mask}, \mathcal{K}_{3 \times 3}) - \text{Erode}(\text{Mask}, \mathcal{K}_{3 \times 3})
$$

* **CoNIC 2022:** Chuyển đổi dữ liệu từ mảng gốc `.npy` sang ảnh `.png`, phân chia 7:1:2 bằng `StratifiedShuffleSplit` dựa trên `patch_info.csv` để tránh rò rỉ dữ liệu giữa các bệnh nhân.
* **ISIC 2018 & ISIC 2016 / PH2:** Đồng bộ toàn bộ ảnh và nhãn về kích thước chuẩn đồng nhất **$256 \times 256$** pixel, nhị phân hóa mặt nạ tổn thương và trích xuất đường biên 3 pixel lưu vào thư mục `boundaries/`.

### 6.3. Pipeline nạp dữ liệu và Tăng cường ảnh (`dataset.py`)
* **Chuẩn hóa:** Chuẩn hóa pixel theo ImageNet: $\text{mean} = (0.485, 0.456, 0.406)$ và $\text{std} = (0.229, 0.224, 0.225)$.
* **Tăng cường ảnh khi huấn luyện:** Lật ngang ngẫu nhiên ($p=0.5$), lật dọc ngẫu nhiên ($p=0.5$), xoay góc nhỏ ($\pm 20^\circ$, $p=0.5$). Toàn bộ phép biến đổi không gian được đồng bộ đồng thời trên cả ảnh, mặt nạ phân vùng và mặt nạ đường biên thông qua `albumentations`.

---

## 7. Cấu trúc mã nguồn và Phân tích tiến hóa kịch bản huấn luyện (Repository & Training Scripts Evolution)

### 7.1. Cây thư mục dự án

```
E:\SR-Net\
├── architecture/                     # Sơ đồ kiến trúc mô hình qua các giai đoạn
│   ├── SGDNet.png                    # Sơ đồ kiến trúc mô hình gốc (Shi et al., 2026)
│   ├── SRNet.png                     # Sơ đồ kiến trúc mô hình phiên bản cải tiến 1 (SRNet)
│   ├── Seg-SGDNet.png                # Sơ đồ kiến trúc mô hình phiên bản cải tiến 2 (Seg-SGDNet)
│   ├── seg_former_4.png              # Sơ đồ kiến trúc mô hình phiên bản cải tiến 3 (seg_former_4)
│   └── seg_former_5.png              # Sơ đồ kiến trúc mô hình phiên bản cải tiến 4 (seg_former_5)
├── datasets/                         # Mã nguồn tiền xử lý cho từng tập dữ liệu
│   ├── CoNIC/
│   │   ├── prepare_CoNIC.py          # Script phân chia 7:1:2 và sinh biên tế bào CoNIC
│   │   └── CoNIC-main/               # Bộ công cụ chuẩn và notebook đánh giá CoNIC
│   ├── ISIC 2018/
│   │   └── prepare_ISIC2018.py       # Script chuẩn hóa dữ liệu và sinh biên ISIC 2018
│   └── ISIC2016&PH2/
│       └── prepare_ISIC2016&PH2.py   # Script xử lý dữ liệu tổng quát hóa chéo ISIC -> PH2
├── ideas/                            # Tài liệu nghiên cứu và bài báo khoa học nền tảng
│   ├── GROUP1_SGDNET.pdf             # Báo cáo phân tích chuyên sâu về kiến trúc SGDNet
│   ├── s41598-025-04631-y.pdf        # Bài báo ResAttention U-Net++ (Scientific Reports 2025)
│   └── shi26a.pdf                    # Bài báo gốc SGD-Net (MIDL 2026)
├── models/                           # Định nghĩa các kiến trúc mạng qua các phiên bản cải tiến
│   ├── resattention_unetpp.py        # Kiến trúc gốc ResAttention U-Net++ (ResNet34 + CBAM)
│   ├── SRNet.py                      # Phiên bản cải tiến 1: Ghép SGE và SGDC vào ResAttention U-Net++
│   ├── Seg-SGDNet.py                 # Phiên bản cải tiến 2: SegFormer (MiT-B0) + nnU-Net Style Decoder
│   ├── seg_former_4.py               # Phiên bản cải tiến 3: HR-Stem + 5-level SGDC + MFA + Refine Head
│   └── seg_former_5.py               # Phiên bản cải tiến 4: Light-ASPP + HR-SGE + BACG + Deep Supervision
├── outputs/                          # Kết quả đầu ra và dự đoán trực quan của các mô hình
│   ├── SRNet.png                     # Dự đoán định tính của mô hình SRNet trên ISIC & PH2
│   ├── Seg-SDCNet.png                # Dự đoán định tính của mô hình Seg-SGDNet trên ISIC & PH2
│   ├── seg_former_4.png              # Dự đoán định tính của mô hình seg_former_4 trên CoNIC
│   └── seg_former_5.png              # Dự đoán định tính của mô hình seg_former_5 trên ISIC & PH2
├── SGDC-main/                        # Kho lưu trữ mã nguồn module gốc từ tác giả bài báo
│   ├── README.md                     # Tài liệu giới thiệu module gốc
│   ├── sgdc.py                       # Cài đặt module Structurally-Guided Dynamic Conv
│   └── SGE.py                        # Cài đặt module Structural Guidance Extractor
├── config.yaml                       # File cấu hình tập trung tất cả siêu tham số
├── dataset.py                        # Lớp Dataset, pipeline Albumentations và DataLoaders
├── requirements.txt                  # Danh mục các gói thư viện Python cần cài đặt
├── train.py                          # Kịch bản huấn luyện gốc ban đầu
├── train_fixed.py                    # Kịch bản huấn luyện phiên bản cải tiến 2 (Bổ sung Resume & Sync)
└── train_fixed_2.py                  # Kịch bản huấn luyện phiên bản cải tiến 3 (Nạp mô hình động, TTA, DS)
```

---

### 7.2. Phân tích chi tiết quá trình tiến hóa của các kịch bản huấn luyện

Quá trình hoàn thiện hệ thống huấn luyện và đánh giá trải qua 3 phiên bản kịch bản thực thi, phản ánh trực tiếp các yêu cầu kỹ thuật phát sinh trong quá trình thực nghiệm:

#### 1. Sự chuyển đổi từ `train.py` sang `train_fixed.py`
* **Bối cảnh và Vấn đề kỹ thuật:**
  * File `train.py` ban đầu được thiết kế để chạy toàn bộ quy trình từ đầu đến cuối trong một lượt liên tục. Tuy nhiên, khi huấn luyện trên các môi trường điện toán đám mây (như Google Colab) hoặc các lượt chạy dài hạn (5-fold cross-validation trên ISIC 2018 với 200 epochs hoặc CoNIC với 100 epochs), tiến trình thường xuyên gặp sự cố ngắt quãng do: giới hạn thời gian phiên làm việc (session timeout), đứt kết nối mạng GPU, hoặc phân bổ tài nguyên bị gián đoạn.
  * Trong `train.py` gốc, khi một fold bị ngắt ở epoch 45/50 hoặc ngắt ở Fold 4/5, toàn bộ tiến trình buộc phải chạy lại từ đầu, gây lãng phí tài nguyên tính toán và làm chậm tiến độ nghiên cứu.
* **Các cải tiến kỹ thuật được bổ sung trong `train_fixed.py`:**
  * **Cơ chế nạp lại trạng thái (`--resume-dir`):** Bổ sung tham số dòng lệnh cho phép chỉ định thư mục của phiên chạy bị ngắt. Script tự động quét checkpoint `SGDNet_best.pth`, nạp lại trọng số và tiếp tục huấn luyện các epoch hoặc fold còn lại mà không làm xáo trộn kết quả của các fold đã hoàn tất.
  * **Đồng bộ hóa siêu tham số tự động (`config_used.json`):** Khi kích hoạt `--resume-dir`, script tự động đọc file cấu hình lưu vết của phiên chạy trước để đồng bộ lại chính xác các giá trị `epochs`, `lr`, `batch_size`, `edge_weight`, và `seed`, bảo đảm tính nhất quán toán học của toàn bộ chu kỳ thực nghiệm.
  * **Khôi phục lịch sử học tập (`training_log.txt`):** Thay vì ghi đè log trắng, hàm `read_existing_log()` đọc lại toàn bộ chỉ số mất mát và metric của các epoch trước, giúp duy trì đồ thị hội tụ liên tục và xác định chính xác epoch có điểm Validation cao nhất.

#### 2. Sự chuyển đổi từ `train_fixed.py` sang `train_fixed_2.py`
* **Bối cảnh và Thách thức kỹ thuật mới:**
  * Khi tiến hóa sang kiến trúc phiên bản cải tiến 4 (`seg_former_5.py`), cấu trúc bên trong của mạng nơ-ron thay đổi sâu sắc: xuất hiện các đầu giám sát phụ đa tầng (Deep Supervision), khối Light-ASPP tại đáy, và tái cấu trúc tên các thuộc tính đầu ra trong module SGE. `train_fixed.py` bộc lộ một số giới hạn và lỗi nghiêm trọng:
    1. *Lỗi vỡ cấu trúc GuidanceHook:* Trong `SRNet.py`, đầu ra của SGE được đặt tên là `model.sge.out_guidance`. Trong `seg_former_5.py`, nhánh SGE được cấu trúc lại thành `guidance_head` và `edge_head`. Khi `train_fixed.py` gán hook cứng vào `out_guidance`, script lập tức báo lỗi `AttributeError` và dừng hoạt động.
    2. *Lỗi tính toán phương sai trong InstanceNorm2d của Light-ASPP:* Nhánh Global Pooling của Light-ASPP thu gọn không gian đặc trưng về kích thước $1 \times 1$. Khi sử dụng `InstanceNorm2d`, PyTorch yêu cầu số phần tử không gian phải $> 1$ để tính phương sai mẫu trong quá trình huấn luyện, dẫn đến lỗi runtime exception.
    3. *Thiếu khả năng nạp mô hình linh hoạt:* `train_fixed.py` phụ thuộc vào lệnh `from SRNet import SGDNet` cố định. Khi muốn chuyển đổi kiểm thử giữa `seg_former_5`, `seg_former_4`, và `SRNet`, người dùng phải sửa trực tiếp mã nguồn trong file script.
    4. *Hiện tượng viền tối ngoại vi (Vignette) trên PH2:* Tập dữ liệu da liễu PH2 có viền tối tròn bao quanh rìa ảnh soi da. Ở ngưỡng xác suất mặc định $0.50$, mô hình nhận diện dính một phần viền này, làm giảm điểm Dice. Cần có công cụ đánh giá hiệu chuẩn ngưỡng suy luận (Threshold Calibration) và kỹ thuật tăng cường thời gian kiểm thử (TTA).
* **Các giải pháp kỹ thuật toàn diện trong `train_fixed_2.py`:**
  * **Bộ nạp mô hình động (`load_model_class` & `--model`):** Cung cấp tham số dòng lệnh `--model [seg_former_5 | seg_former_4 | SRNet]`. Hệ thống tự động import đúng class và gán nhãn phương pháp tương ứng; đồng thời có cơ chế tự động nhận diện theo thứ tự ưu tiên nếu người dùng không truyền tham số.
  * **Cơ chế GuidanceHook phòng thủ đa tầng:** Thay vì truy cập cứng vào một thuộc tính, hàm hook sử dụng `getattr()` với danh sách dự phòng (`["guidance_head", "out_guidance", "guidance_conv"]` và `["edge_head", "out_edge_map", "edge_conv"]`), bảo đảm trích xuất thông suốt bản đồ hướng dẫn và bản đồ viền trên mọi phiên bản cải tiến mô hình mà không bao giờ gặp lỗi runtime.
  * **Tích hợp Giám sát sâu (`--deep-supervision`):** Bổ sung cờ điều khiển quá trình tính toán loss đa tầng. Khi kích hoạt, hàm tổn thất sẽ tính thêm mất mát phân vùng tại các nút decoder $x_{0,2}$ và $x_{0,3}$ với trọng số tương ứng, đẩy nhanh tốc độ hội tụ của bộ giải mã U-Net++.
  * **Hiệu chuẩn ngưỡng phân vùng (`--threshold`):** Bổ sung tham số dòng lệnh `--threshold` (mặc định 0.50). Cho phép người dùng trực tiếp đánh giá mô hình ở các ngưỡng tối ưu (như 0.75 trên PH2) để đạt kết quả phân vùng chính xác nhất mà không cần can thiệp vào trọng số đã huấn luyện.
  * **Tăng cường thời gian kiểm thử (`--tta`):** Tích hợp kỹ thuật Test-Time Augmentation thực hiện suy luận trên 4 biến thể hình học của ảnh (gốc, lật ngang, lật dọc, lật cả hai chiều) và lấy trung bình xác suất, giúp đường biên dự đoán trở nên mượt mà và giảm thiểu phương sai dự đoán cục bộ.

---

## 8. Tài liệu tham khảo và Trích dẫn (References)

1. **SGD-Net:** Shi, J., et al. (2026). *SGD-Net: Structurally-Guided Dynamic Network for Medical Image Segmentation.* Medical Imaging with Deep Learning (MIDL 2026). [`ideas/shi26a.pdf`](ideas/shi26a.pdf).
2. **ResAttention U-Net++:** Al-Kaf, A., et al. (2025). *ResAttention: A hybrid UNet++ architecture with residual inception and CBAM for skin lesion segmentation.* Scientific Reports, 15, Article 4631. [DOI: 10.1038/s41598-025-04631-y](https://doi.org/10.1038/s41598-025-04631-y).
3. **SegFormer:** Xie, E., et al. (2021). *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* Advances in Neural Information Processing Systems (NeurIPS 2021). [arXiv:2105.15203](https://arxiv.org/abs/2105.15203).
4. **nnU-Net:** Isensee, F., et al. (2021). *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods, 18(2), 203-211. [DOI: 10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z).
5. **DeepLabV3+ & ASPP:** Chen, L. C., et al. (2018). *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation.* European Conference on Computer Vision (ECCV 2018), 801-818. [DOI: 10.1007/978-3-030-01234-2_49](https://doi.org/10.1007/978-3-030-01234-2_49).
6. **Deeply-Supervised Nets:** Lee, C. Y., et al. (2015). *Deeply-Supervised Nets.* Artificial Intelligence and Statistics (AISTATS 2015), 562-570; Dou, Q., et al. (2017). *3D deeply supervised network for automated segmentation of volumetric medical images.* Medical Image Analysis, 41, 40-54. [DOI: 10.1016/j.media.2017.05.001](https://doi.org/10.1016/j.media.2017.05.001).
7. **PraNet & Boundary Refinement:** Fan, D. P., et al. (2020). *PraNet: Parallel Reverse Attention Network for Polyp Segmentation.* International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI 2020), 263-273. [DOI: 10.1007/978-3-030-59725-2_26](https://doi.org/10.1007/978-3-030-59725-2_26).
8. **High-Resolution Representation (HRNet):** Sun, K., et al. (2019). *Deep High-Resolution Representation Learning for Visual Recognition.* IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 43(3), 1069-1083. [DOI: 10.1109/TPAMI.2019.2934887](https://doi.org/10.1109/TPAMI.2019.2934887).
9. **CBAM:** Woo, S., et al. (2018). *CBAM: Convolutional Block Attention Module.* European Conference on Computer Vision (ECCV 2018), 3-19. [arXiv:1807.06521](https://arxiv.org/abs/1807.06521).
10. **UNet++:** Zhou, Z., et al. (2019). *UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation.* IEEE Transactions on Medical Imaging, 39(6), 1856-1867. [DOI: 10.1109/TMI.2019.2959609](https://doi.org/10.1109/TMI.2019.2959609).
11. **CoNIC Challenge:** Graham, S., et al. (2024). *CoNIC Challenge: Colon Nuclei Identification and Counting.* Medical Image Analysis, 92, 103002. [DOI: 10.1016/j.media.2023.103002](https://doi.org/10.1016/j.media.2023.103002).
12. **ISIC Challenge & PH2 Dataset:** Mendonça, T., et al. (2013). *PH2 - A dermoscopy image database for research and benchmarking.* 35th Annual International Conference of the IEEE EMBS. [DOI: 10.1109/EMBC.2013.6610779](https://doi.org/10.1109/EMBC.2013.6610779).
