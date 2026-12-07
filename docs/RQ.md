# Ba câu hỏi nghiên cứu và cách trả lời

Mọi số liệu lấy từ `results/logs/experiments.csv` (PTB-XL, 100 Hz, 3 seed mỗi cấu hình). Không cần huấn luyện thêm.

| Người | Câu hỏi | Trả lời ngắn |
|---|---|---|
| A | **RQ1.** Học sâu hơn baseline đặc trưng thủ công bao nhiêu, và ở lớp bệnh nào? | Hơn 0,072 macro-AUC; nhiều nhất ở STTC và MI, gần như không ở HYP |
| B | **RQ2.** Với số tham số tương đương, ResNet1D hay CNN + Attention phù hợp hơn? | ResNet1D |
| C | **RQ3.** Giảm số chuyển đạo từ 12 xuống 6 hoặc 1 làm kết quả giảm bao nhiêu? | Giảm 0,030 và 0,068 macro-AUC |

Mạch trình bày: có nên dùng học sâu không (RQ1) → chọn kiến trúc nào (RQ2) → cần bao nhiêu chuyển đạo (RQ3).

## Quy ước chung

**Dữ liệu.** Chia theo `strat_fold`; chỉ giữ bản ghi có nhãn chẩn đoán (21.388 bản ghi).

| Tập | Fold | Số bản ghi | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|
| Train | 1–8 | 17.084 | 7.596 | 4.379 | 4.186 | 3.907 | 2.119 |
| Validation | 9 | 2.146 | 955 | 540 | 528 | 495 | 268 |
| Test | 10 | 2.158 | 963 | 550 | 521 | 496 | 262 |

Một bản ghi có thể mang nhiều nhãn, nên tổng theo lớp lớn hơn số bản ghi.

**Chỉ số.**
- **AUC của một lớp:** xác suất mô hình chấm một bản ghi có bệnh cao hơn một bản ghi không có bệnh. Không phụ thuộc ngưỡng.
- **Macro-AUC (chỉ số chính):** trung bình cộng AUC của 5 lớp, mỗi lớp nặng như nhau.
- **Macro-F1 (chỉ số phụ):** trung bình F1 của 5 lớp; ngưỡng từng lớp chọn trên validation.

**Cách đọc kết quả.**
- Chọn mô hình và ngưỡng theo validation. Test chỉ để báo cáo.
- Ghi dạng trung bình ± độ lệch chuẩn của 3 seed.
- Độ lệch chuẩn này chỉ phản ánh ngẫu nhiên khi huấn luyện, **không** phản ánh việc tập test chỉ là một mẫu. Chênh lệch vài phần nghìn không nên coi là chắc chắn.
- Ba câu hỏi được đặt sau khi đã có kết quả, nên là **phân tích khám phá**, không phải giả thuyết đặt trước.

---

## RQ1 (người A)

> **Mô hình học sâu hơn baseline đặc trưng thủ công bao nhiêu, và ở lớp bệnh nào?**

### Vì sao hỏi
Nếu đặc trưng thủ công với mô hình cổ điển đã đủ tốt thì không cần GPU. Đây là điều kiện để hai câu hỏi sau có ý nghĩa.

### Cách làm
1. **Baseline.** Trích 11 đặc trưng cho mỗi chuyển đạo (trung bình, độ lệch chuẩn, min, max, skewness, kurtosis, log-năng lượng ở 5 dải tần), tổng 132 đặc trưng. Xem `features.py`.
2. Huấn luyện Logistic Regression và Random Forest (`baseline.py`).
3. **Chọn đại diện theo validation:** Random Forest (0,869) hơn Logistic Regression (0,862); GRU (0,931) cao nhất trong các mô hình học sâu.
4. So Random Forest với GRU trên test, tổng thể rồi từng lớp.

Lệnh đã dùng (chỉ chạy lại khi cần kiểm chứng):
```bash
python -m ptbxl_ecg.baseline --seeds 0 1 2
python -m ptbxl_ecg.train --model gru --seed 0 --group main   # lặp với seed 1, 2
```

### Kết quả

| | Random Forest | GRU | Chênh |
|---|---|---|---|
| Test macro-AUC | 0,854 ± 0,000 | 0,926 ± 0,000 | **+0,072** |
| Test macro-F1 | 0,637 ± 0,000 | 0,745 ± 0,005 | +0,108 |

| Lớp | Tỉ lệ trong test | AUC RF | AUC GRU | Chênh AUC | F1 RF | F1 GRU | Chênh F1 |
|---|---|---|---|---|---|---|---|
| STTC | 24% | 0,834 | 0,938 | **+0,104** | 0,589 | 0,771 | +0,182 |
| MI | 25% | 0,829 | 0,929 | **+0,100** | 0,603 | 0,739 | +0,136 |
| CD | 23% | 0,846 | 0,922 | +0,076 | 0,641 | 0,755 | +0,115 |
| NORM | 45% | 0,878 | 0,948 | +0,070 | 0,771 | 0,862 | +0,091 |
| HYP | 12% | 0,884 | 0,894 | **+0,010** | 0,582 | 0,599 | +0,017 |

### Trả lời
Học sâu hơn baseline 0,072 macro-AUC. Lợi ích không đều: khoảng 0,10 ở STTC và MI, chỉ 0,01 ở HYP. Ngay cả SimpleCNN (0,922) cũng đã vượt xa baseline.

### Diễn giải (là giả thuyết, chưa kiểm chứng)
- STTC và MI liên quan đến **hình dạng** sóng (đoạn ST, sóng T, sóng Q). Các thống kê tính trên cả 10 giây làm mất hình dạng, còn CNN/RNN giữ được.
- HYP thường được nhận biết qua **biên độ** điện thế, điều mà min, max và độ lệch chuẩn đã nắm được.

### Hạn chế
- Chỉ thử một bộ đặc trưng. Đặc trưng lâm sàng (khoảng PR, QRS, QT, độ chênh ST) có thể cho baseline tốt hơn nhiều.
- Siêu tham số của Random Forest và Logistic Regression không được tinh chỉnh.
- HYP vừa ít mẫu nhất vừa khó nhất, nhưng dữ liệu này không tách được hai yếu tố.

### Có thể bị hỏi
- *Sao Logistic Regression cho 3 seed giống hệt nhau?* Với bộ giải đang dùng, thuật toán không có yếu tố ngẫu nhiên.
- *Sao dùng AUC mà không dùng accuracy?* Dữ liệu đa nhãn và mất cân bằng; accuracy cao được dù bỏ sót lớp ít mẫu.
- *Sao lấy GRU mà không lấy ResNet1D?* GRU có val AUC cao nhất. Lưu ý riêng ở HYP, ResNet1D (0,899) cao hơn GRU.

**Hình dùng cho slide:** `results/figures/per_class_heatmap.png`.

---

## RQ2 (người B)

> **Với số tham số tương đương (khoảng 0,5 triệu), ResNet1D hay CNN + Attention phù hợp hơn để phân loại ECG?**

### Vì sao hỏi
CNN mạnh ở đặc trưng cục bộ (hình dạng một nhịp). Self-attention liên hệ được các đoạn xa nhau trong 10 giây. Câu hỏi là khả năng thứ hai có đem lại lợi ích ở bài toán này không.

### Thiết kế so sánh

| Giữ giống nhau | Khác nhau |
|---|---|
| Dữ liệu, cách chia, chuẩn hóa, augmentation | Kiến trúc |
| AdamW (lr 1e-3, weight decay 1e-2), OneCycleLR | |
| BCEWithLogitsLoss, batch 128, tối đa 30 epoch, dừng sớm sau 10 epoch | |
| `PoolHead`, seed 0/1/2, số tham số xấp xỉ | |

| Mô hình | Cấu trúc chính | Tham số |
|---|---|---|
| ResNet1D | Stem Conv k=15, 4 khối residual (32, 64, 128, 128 kênh) | 494.533 |
| CNN + Attention | 2 lớp Conv giảm còn 250 token, positional embedding, 2 lớp encoder 4 head | 523.269 |
| SimpleCNN (**mốc**) | 3 khối Conv | 55.621 |

SimpleCNN không cùng số tham số. Nó chỉ cho biết việc tăng độ phức tạp có đáng không, không dùng để kết luận kiến trúc.

### Cách làm
1. Chạy mỗi mô hình với 3 seed:
```bash
python -m ptbxl_ecg.ablation --group main --models cnn_simple resnet1d cnn_attn --seeds 0 1 2 --epochs 30
```
2. So trên validation, rồi báo cáo test: macro-AUC, macro-F1, AUC từng lớp.
3. Kiểm tra thứ hạng có giữ nguyên ở cả 3 seed không.
4. So chi phí: thời gian mỗi lượt và mỗi epoch (cùng chạy trên GPU Colab, theo log).

### Kết quả

| Mô hình | Val macro-AUC | Test macro-AUC | Test macro-F1 | Giây/lượt | Giây/epoch | Epoch tốt nhất |
|---|---|---|---|---|---|---|
| SimpleCNN | 0,928 ± 0,001 | 0,922 ± 0,001 | 0,741 ± 0,007 | 33 | 1,1 | 26–30 |
| ResNet1D | 0,928 ± 0,002 | **0,925 ± 0,001** | 0,741 ± 0,002 | 52 | 1,9 | 16–20 |
| CNN + Attention | 0,924 ± 0,001 | 0,919 ± 0,001 | 0,737 ± 0,003 | 136 | 5,7 | 9–16 |

Test macro-AUC theo từng seed:

| Seed | SimpleCNN | ResNet1D | CNN + Attention |
|---|---|---|---|
| 0 | 0,9219 | 0,9244 | 0,9195 |
| 1 | 0,9227 | 0,9251 | 0,9186 |
| 2 | 0,9214 | 0,9253 | 0,9175 |

| AUC test theo lớp | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| ResNet1D | 0,945 | 0,924 | 0,937 | 0,921 | 0,899 |
| CNN + Attention | 0,942 | 0,924 | 0,930 | 0,910 | 0,886 |
| Chênh (ResNet1D trừ Attention) | +0,003 | −0,001 | +0,007 | +0,011 | +0,013 |

### Trả lời
Trong cấu hình đã thử, **ResNet1D phù hợp hơn**:
- Test macro-AUC cao hơn 0,006, đúng ở cả 3 seed.
- Train nhanh hơn khoảng 2,6 lần mỗi lượt (3 lần mỗi epoch).
- Macro-F1 gần như bằng nhau (chênh 0,004), không kết luận được hơn kém.

So với mốc SimpleCNN: ResNet1D chỉ hơn 0,003 trên test và **ngang nhau trên validation**, dù nhiều tham số gấp 9 lần. CNN + Attention thấp hơn mốc. Vậy ở bài toán này, tăng độ phức tạp gần như không đem lại thêm lợi ích.

### Diễn giải (là giả thuyết, chưa kiểm chứng)
- Dấu hiệu của 5 siêu lớp chủ yếu nằm trong hình dạng từng nhịp, nên quan hệ xa ít quan trọng.
- Transformer thường cần nhiều dữ liệu hơn CNN; 17.084 bản ghi train có thể chưa đủ.
- Việc lấy trung bình và max trong `PoolHead` đã gom thông tin toàn chuỗi cho cả CNN.

### Hạn chế
- Siêu tham số dùng chung và để mặc định. CNN + Attention có thể cần learning rate hay warm-up khác.
- Mỗi họ chỉ thử một cấu hình, nên không kết luận "CNN luôn tốt hơn attention".
- SimpleCNN đạt tốt nhất ở epoch 26–30 trên tối đa 30, có thể còn tăng.
- GRU (0,926) của người C cao hơn cả ba. Không gọi ResNet1D là mô hình tốt nhất của nhóm.

### Có thể bị hỏi
- *Đường tắt để làm gì?* Cho tín hiệu và gradient đi thẳng qua khối, giúp mạng sâu dễ tối ưu.
- *Sao đặt Conv trước attention?* Chi phí attention tăng theo bình phương độ dài; giảm 1000 xuống 250 làm ma trận attention nhỏ đi 16 lần.
- *Sao cần positional embedding?* Self-attention tự nó không biết thứ tự thời gian.
- *Sao dùng sigmoid mà không softmax?* Một bản ghi có thể mắc nhiều nhóm bệnh cùng lúc.
- *PoolHead làm gì?* Lấy trung bình (xu hướng chung) và max (dấu hiệu nổi bật) theo thời gian, rồi đưa qua một lớp Linear.
- *Phần encoder có tự viết không?* Không, dùng `nn.TransformerEncoderLayer` của PyTorch.

**Hình dùng cho slide:** `docs/diagrams/overview-resnet1d.svg`, `overview-cnn-attention.svg`, `overview-simplecnn.svg`, `training-pipeline.svg` và `results/figures/model_comparison.png`.

---

## RQ3 (người C)

> **Giảm số chuyển đạo từ 12 xuống 6 hoặc 1 làm kết quả phân loại giảm bao nhiêu?**

### Vì sao hỏi
Thiết bị đeo và máy đo tại nhà thường chỉ có 1 đến 6 chuyển đạo. Câu hỏi cho biết mất bao nhiêu khi dùng ít chuyển đạo hơn.

### Cách làm
1. Chọn mô hình theo val AUC ở nhóm `main`: GRU (`CRNN`).
2. Huấn luyện lại **từ đầu** cho từng tập chuyển đạo, giữ nguyên mọi thứ khác:

| `--leads` | Chuyển đạo | Tham số |
|---|---|---|
| `12` | tất cả | 487.357 |
| `limb6` | I, II, III, aVR, aVL, aVF | 484.669 |
| `II` | chỉ II | 482.429 |

3. Mỗi cấu hình 3 seed (kết quả 12 chuyển đạo lấy từ nhóm `main`):
```bash
python -m ptbxl_ecg.ablation --group leads --model gru --seeds 0 1 2 --epochs 30
```
4. So macro-AUC, macro-F1 và AUC từng lớp.

### Kết quả

| Chuyển đạo | Val macro-AUC | Test macro-AUC | Test macro-F1 |
|---|---|---|---|
| 12 | 0,931 ± 0,001 | 0,926 ± 0,000 | 0,745 ± 0,005 |
| 6 (chi) | 0,904 ± 0,001 | 0,896 ± 0,001 | 0,686 ± 0,002 |
| 1 (II) | 0,864 ± 0,002 | 0,858 ± 0,001 | 0,641 ± 0,000 |

| Lớp (AUC test) | 12 | 6 | 1 | Mất khi 12 → 6 | Mất khi 12 → 1 |
|---|---|---|---|---|---|
| MI | 0,929 | 0,881 | 0,828 | **0,048** | **0,101** |
| HYP | 0,894 | 0,858 | 0,802 | 0,036 | 0,092 |
| STTC | 0,938 | 0,921 | 0,882 | 0,017 | 0,056 |
| CD | 0,922 | 0,891 | 0,873 | 0,031 | 0,049 |
| NORM | 0,948 | 0,929 | 0,905 | 0,019 | 0,042 |

### Trả lời
Macro-AUC giảm 0,030 khi còn 6 chuyển đạo chi và 0,068 khi chỉ còn chuyển đạo II. MI chịu ảnh hưởng nhiều nhất, tiếp theo là HYP; NORM ít nhất.

### Diễn giải
- MI được định vị theo vùng cơ tim, và các chuyển đạo trước tim (V1–V6) nhìn thấy những vùng mà chuyển đạo chi không thấy rõ. HYP cũng dựa nhiều vào biên độ ở V1–V6. Đây là cách giải thích theo kiến thức điện tâm đồ; thí nghiệm này không kiểm chứng trực tiếp.
- Trong 6 chuyển đạo chi, III, aVR, aVL, aVF tính được từ I và II. Vì vậy "6 chuyển đạo" thực chất chỉ chứa khoảng 2 tín hiệu độc lập.

### Hạn chế
- Chỉ thử trên GRU, chưa biết mô hình khác có giảm tương tự không.
- Chỉ thử 3 tập chuyển đạo; chưa biết chuyển đạo đơn nào tốt nhất.
- Dữ liệu là ECG đo ở cơ sở y tế, không phải từ thiết bị đeo. Không suy ra được chất lượng của thiết bị thật.

### Có thể bị hỏi
- *Có dùng mô hình 12 chuyển đạo rồi che bớt không?* Không, mỗi cấu hình được huấn luyện riêng.
- *Sao chọn chuyển đạo II?* Đây là chuyển đạo thường dùng để theo dõi nhịp.
- *Mất 0,07 AUC có chấp nhận được không?* Tùy mục đích sử dụng. Nghiên cứu này không đặt ngưỡng lâm sàng.

**Hình dùng cho slide:** `results/figures/ablation.png`, phần (a).

---

## Tự kiểm tra số liệu

Chạy từ thư mục gốc của dự án, chỉ cần Python chuẩn:

```bash
python3 - <<'EOF'
import csv, statistics as st
rows = list(csv.DictReader(open("results/logs/experiments.csv")))
cfg = [("baseline", "baseline_rf", "12"), ("main", "cnn_simple", "12"), ("main", "resnet1d", "12"),
       ("main", "cnn_attn", "12"), ("main", "gru", "12"), ("leads", "gru", "limb6"), ("leads", "gru", "II")]
keys = ["val_auc", "test_auc", "test_f1_macro", "auc_NORM", "auc_MI", "auc_STTC", "auc_CD", "auc_HYP"]
for g, m, l in cfg:
    rs = [r for r in rows if (r["group"], r["model"], r["leads"]) == (g, m, l)]
    print(f"\n{m} leads={l} n={len(rs)}")
    for k in keys:
        v = [float(r[k]) for r in rs]
        print(f"  {k:14s} {st.mean(v):.3f} ± {st.stdev(v):.3f}")
EOF
```

Các cột "Chênh" được tính từ số chưa làm tròn, nên có thể lệch 0,001 so với phép trừ hai số đã làm tròn.

## Muốn kết luận chắc hơn (không bắt buộc)

- **Khoảng tin cậy trên test:** lấy mẫu lại có hoàn lại (bootstrap) tập test với `preds_test.npy` trong `runs/` trên Google Drive, rồi tính khoảng tin cậy cho chênh lệch AUC. Hữu ích nhất cho RQ2, nơi chênh lệch nhỏ.
