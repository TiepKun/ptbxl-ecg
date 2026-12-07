# Ghi chú sơ đồ kiến trúc: ResNet1D

Sơ đồ: [model-architecture.svg](model-architecture.svg) (độc lập) và [model-architecture.html](model-architecture.html).
Đối chiếu với mã nguồn tại commit `b69c22c`.

## 1. Mô hình và cấu hình đã chọn

**Mô hình:** `resnet1d`, tức class `ResNet1D` trong [models_cnn.py](../../ptbxl_ecg/models_cnn.py#L75).

Dự án không có file cấu hình riêng (YAML/JSON). Cấu hình nằm ở giá trị mặc định của dòng lệnh và của constructor:

| Mục | Giá trị | Nguồn |
|---|---|---|
| `--model` | `resnet1d` | `ptbxl_ecg/train.py:58`, `ptbxl_ecg/ablation.py:65`, lệnh mẫu trong README mục 3 và 5 |
| `--model-kwargs` | `{}` | `train.py:59` |
| `width`, `blocks`, `kernel` | `32`, `(1, 1, 1, 1)`, `7` | `ResNet1D.__init__` |
| `in_ch` | 12 (`--leads 12`) | `train.py:60`, `train.py:188` |
| `n_classes` | 5: NORM, MI, STTC, CD, HYP | `data.py` (`SUPERCLASSES`) |
| Độ dài tín hiệu | 1000 mẫu (100 Hz, 10 giây) | `data.py` (`FS`, `SIG_LEN`) |
| Số tham số | 494.533 | `results/logs/experiments.csv`, các lượt `main_resnet1d_12_aug1_s0..2` |

Lưu ý: `resnet1d` là mô hình **mặc định**, không phải mô hình được dùng cho ablation. Các lượt `leads` và `aug`
trong log dùng `gru` (class `CRNN`), do notebook chọn mô hình theo val AUC trung bình.

## 2. Giải thích sơ đồ

**A. Luồng tổng quan.** Tín hiệu `(B, 12, 1000)` qua `stem` (giảm độ dài còn 500), bốn `BasicBlock1D`
(độ dài 500 → 250 → 125 → 63, số kênh 32 → 64 → 128 → 128), rồi `PoolHead` cho ra 5 logit.

**B. `BasicBlock1D`.** Nhánh chính gồm `conv1 → bn1 → ReLU → conv2 → bn2`. Nhánh tắt được cộng vào trước ReLU cuối.
Nhánh tắt là `Identity` ở `body[0]`; ở `body[1..3]` là `Conv1d` kernel 1 (cùng stride) kèm `BatchNorm1d`.

**C. `PoolHead`.** Lấy trung bình và giá trị lớn nhất theo trục thời gian, nối lại thành `(B, 256)`,
qua `Dropout(0.2)` và `Linear(256, 5)`.

Mọi `Conv1d` đều có `bias=False`.

### Ngoài kiến trúc mạng

| Bước | Khi nào | Nguồn |
|---|---|---|
| `nan_to_num` | Một lần, khi tạo cache `.npy` | `data.py:80` (`prepare`) |
| Chọn chuyển đạo, z-score theo từng chuyển đạo với thống kê của tập train | Khi nạp dữ liệu | `data.py:139` (`get_splits`), `data.py:121` (`zscore_stats`) |
| Augmentation: co giãn biên độ ±20%, nhiễu Gauss std 0,05, dịch vòng ±50 mẫu | Chỉ khi train và `--aug` bật | `data.py:164` (`augment`), `train.py:143` |
| `BCEWithLogitsLoss` | Khi train (nhận logit) | `train.py:200` |
| `sigmoid` | Khi đánh giá val/test | `train.py:212`, `train.py:230-231` |
| Ngưỡng từng lớp chọn trên val (cho F1) | Sau khi huấn luyện | `metrics.py:38` (`best_thresholds`), `metrics.py:65` (`summarize`) |

## 3. Bảng đối chiếu khối với mã nguồn

| Khối trên sơ đồ | Đầu ra | Tham số | File / class / hàm |
|---|---|---|---|
| Khởi tạo mô hình | | | `models.py:21` `build_model`; gọi tại `train.py:188`, `saliency.py:42` |
| `stem`: `Conv1d(12, 32, 15, stride=2, padding=7)`, BN, ReLU | `(B, 32, 500)` | 5.824 | `models_cnn.py:86` `ResNet1D.stem` |
| `body[0]`: 32→32, stride 1 | `(B, 32, 500)` | 14.464 | `models_cnn.py:46` `BasicBlock1D`; vòng lặp trong `ResNet1D.__init__` |
| `body[1]`: 32→64, stride 2 | `(B, 64, 250)` | 45.440 | như trên |
| `body[2]`: 64→128, stride 2 | `(B, 128, 125)` | 180.992 | như trên |
| `body[3]`: 128→128, stride 2 | `(B, 128, 63)` | 246.528 | như trên |
| `conv1`, `bn1`, ReLU | `(B, cout, T′)` | | `models_cnn.py:57-58`, `BasicBlock1D.forward` |
| `conv2`, `bn2` | `(B, cout, T′)` | | `models_cnn.py:59-60` |
| `shortcut` | `(B, cout, T′)` | | `models_cnn.py:64-67` |
| Cộng residual, ReLU | `(B, cout, T′)` | | `models_cnn.py:72` |
| `mean`, `amax`, `cat` | `(B, 256)` | 0 | `models_common.py:24` `PoolHead.forward` |
| `Dropout`, `Linear` | `(B, 5)` | 1.285 | `models_common.py:20-21` |
| Thứ tự `stem → body → head` | | | `models_cnn.py:100` `ResNet1D.forward` |
| **Tổng** | | **494.533** | |

Cách kiểm chứng: kích thước tensor được tính từ công thức độ dài của `Conv1d`; số tham số được tính tay từ định nghĩa
các lớp (gồm trọng số và hai tham số của mỗi BatchNorm). Tổng khớp đúng với cột `params` trong log.
Mô hình **chưa được chạy** để in shape thực tế vì máy tạo tài liệu không cài PyTorch.

## 4. Điểm chưa xác định và điểm cần lưu ý

- **Mô hình dùng trong báo cáo:** chưa xác định từ mã nguồn. Nếu báo cáo lấy `gru` làm mô hình chính thì cần vẽ sơ đồ `CRNN`.
- **Kích thước batch `B`:** không cố định trong kiến trúc. Mặc định 128 khi train, 512 khi dự đoán.
- **README đã cũ một phần:** README ghi "Chưa có kết quả nào trên PTB-XL thật" và mô tả các lớp còn `TODO`,
  trong khi mã đã được cài đặt và `results/logs/` đã có kết quả.

## 5. Đưa vào báo cáo

- Hình khổ dọc 720 × 928. Chèn với chiều rộng khoảng 16 cm trên trang A4 (cao khoảng 20,6 cm).
- File SVG dùng font hệ thống (không tải font từ mạng), nên chữ có thể hơi khác bản HTML.
- Sau khi chèn vào Word hoặc công cụ khác, kiểm tra đầu mũi tên còn đủ: một số trình đọc SVG bỏ qua `marker`.
  Nếu mất, hãy mở bản HTML hoặc SVG bằng trình duyệt rồi in ra PDF.

Gợi ý chú thích hình: *Kiến trúc ResNet1D (494.533 tham số): (A) luồng tổng quan, (B) khối residual BasicBlock1D,
(C) khối PoolHead.*

## 6. Hai hình tổng quan

- [models-overview.svg](models-overview.svg): `SimpleCNN`, `ResNet1D`, `CNNAttention` đặt cạnh nhau. Nguồn: `ptbxl_ecg/models_cnn.py`,
  `models_common.py` (`conv_stem`, `PoolHead`); số tham số lấy từ các lượt `main` trong `results/logs/experiments.csv`.
  Kích thước ghi theo kênh × số mẫu. Hình lược bỏ BatchNorm, ReLU, MaxPool, Dropout, LayerNorm và các phép đảo trục.
- [training-pipeline.svg](training-pipeline.svg): quy trình trong `ptbxl_ecg/data.py` (`prepare`, `get_splits`, `augment`),
  `train.py` (`run`, `train_one_epoch`, `EarlyStopper`) và `metrics.py` (`summarize`). Siêu tham số là giá trị mặc định
  (AdamW lr 1e-3, weight decay 1e-2); 3 seed theo log thí nghiệm. Mixed precision (chỉ trên GPU) không được vẽ.

## 7. Ba hình riêng cho từng mô hình

| Hình | Class | Nguồn |
|---|---|---|
| [overview-simplecnn.svg](overview-simplecnn.svg) | `SimpleCNN` | `models_cnn.py:16`, `models_common.py` (`PoolHead`) |
| [overview-resnet1d.svg](overview-resnet1d.svg) | `ResNet1D`, `BasicBlock1D` | `models_cnn.py:46`, `models_cnn.py:75` |
| [overview-cnn-attention.svg](overview-cnn-attention.svg) | `CNNAttention` | `models_cnn.py:107`, `models_common.py` (`conv_stem`, `PoolHead`) |

Cấu trúc bên trong một lớp encoder là của `nn.TransformerEncoderLayer` (PyTorch), không viết trong dự án. Dự án đặt
`d_model=128`, `heads=4`, `dim_feedforward=512`, `dropout=0.1`, `norm_first=True`; hàm kích hoạt ReLU là mặc định
của PyTorch. Thứ tự các phép toán vẽ theo hành vi của PyTorch khi `norm_first=True` (chưa đối chiếu với mã PyTorch
trên máy này vì chưa cài).
