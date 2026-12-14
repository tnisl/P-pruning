# Limitations trên PhoBERT và UIT-VSFC

Ba thực nghiệm dùng các split train, validation và test chính thức, với nhãn cảm xúc negative, neutral và positive. Fine-tune dùng learning rate `2e-5`, batch hiệu dụng 32, 3 epoch và đầu vào 256 token. Chọn checkpoint theo macro-F1 trên validation, sau đó báo accuracy và macro-F1 trên test. Dual-CP dùng seed 2024, mục tiêu giữ 60% FLOPs và λ = 5. [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)

| Thực nghiệm | Cấu hình |
|---|---|
| Limit 1 | PhoBERT-base và PhoBERT-large, 256 token đầu vào, cùng 200 token đích, 3 lượt đo sau làm nóng trên cùng GPU. |
| Limit 2 | PhoBERT-large, 128/256 token đầu vào × 200/400 token đích. Cùng vị trí calibration, ưu tiên các câu vượt 128 token rồi lấy mẫu ngẫu nhiên từ các câu còn lại. Padding được che bằng attention mask. Kiểm tra tập train với tokenizer PhoBERT cho thấy chỉ một câu vượt cửa sổ 128 token. |
| Limit 3 | PhoBERT-base, ngẫu nhiên, phân tầng đều và phân tầng nhẹ ở 200/400 token đích, cùng đối chứng dense 100% FLOPs. Ba nhóm ngắn, vừa và dài dựa trên hai phân vị độ dài BPE trong pool train. Phân tầng đều lấy gần bằng nhau giữa ba nhóm. Phân tầng nhẹ pha 75% tỷ lệ thực và 25% chia đều. |

Từ thư mục gốc repo, dùng môi trường Linux có PyTorch hỗ trợ CUDA.

```bash
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt
python experiments/limitations/phobert_uit_vsfc/run_vsfc.py --output /tmp/phobert-uit-vsfc
```

Chạy riêng hai cấu hình phân tầng theo topic với 200 token calibration mỗi lượt. Phân tầng đều chọn ngẫu nhiên 50 câu trên mỗi chủ đề. Phân tầng nhẹ dùng 75% tỷ lệ của pool train và 25% chia đều trên bốn chủ đề. Mô hình vẫn dự đoán nhãn cảm xúc.

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/limitations/phobert_uit_vsfc/run_vsfc.py --model base --topic-sampling --output /tmp/phobert-uit-vsfc-topic
```

Chạy Limit 3 với phân tầng nhẹ theo nhãn cảm xúc trên PhoBERT-base. Quota 200 token đích kết hợp 75% tỷ lệ nhãn trong pool train và 25% chia đều giữa ba nhãn. Mỗi câu được chọn đóng góp một token đích. Báo cáo test gồm accuracy, macro-F1 và F1 của từng nhãn.

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/limitations/phobert_uit_vsfc/run_vsfc.py --model base --sentiment-sampling --output /tmp/phobert-uit-vsfc-sentiment
```

Notebook chạy profiling tuần tự trên GPU đầu tiên để đo thời gian riêng từng mô hình, rồi chạy hai nhánh fine-tune song song nếu có hai GPU hoặc lần lượt nếu có một GPU. Mỗi mô hình có thư mục kết quả riêng với manifest, vị trí calibration và các chỉ số theo lượt.

Runner kiểm tra SHA-256 của trọng số tải về theo các revision VinAI dùng trong thực nghiệm ViBidLQA. Hai bản sao công khai có cùng trọng số và cấu hình với các checkpoint đó. Hai bản PhoBERT cũng dùng chung vocabulary và mã BPE. [Nguồn tải base](https://huggingface.co/QuangDuy/phobert_up/tree/8144f02e6bc7335c804a26da5e42ce01405e67f5) · [Nguồn tải large và tokenizer](https://huggingface.co/Henryy2510/phobert-large/tree/2231a676c35733e90a1c5dc29d08475c2a66c63b)

## Kết quả Limit 1 và 2

Notebook v2 hoàn tất sau **1 giờ 53 phút 37 giây**, tính đến lúc xuất notebook. Tổng này bao gồm toàn bộ các bước của phiên. [Kaggle v2](https://www.kaggle.com/code/lctrnnguynkhi/p-pruning-phobert-uit-vsfc-topic-sampling-200/output?scriptVersionId=382120837) · [Vị trí calibration](results/v2/paired_calibration_anchors.json)

### Limit 1

Thời gian từng bước là trung vị của ba lượt trên Tesla T4. VRAM là đỉnh cấp phát.

| Chỉ số | PhoBERT-base | PhoBERT-large |
|---|---:|---:|
| Tạo mask (giây) | 39,87 | 132,18 |
| Thu activation (giây) | 2,67 | 8,99 |
| Cosine và ghép chiều attention head (giây) | 23,67 | 85,09 |
| Phân cụm attention head (ms) | 5,40 | 10,99 |
| Cosine neuron FFN (giây) | 0,74 | 2,49 |
| Phân cụm neuron FFN (giây) | 5,94 | 22,37 |
| Tìm ngưỡng và tạo mask (giây) | 6,60 | 13,52 |
| FLOPs giữ lại | 59,38% | 59,86% |
| VRAM đỉnh cấp phát (MiB) | 638,66 | 1.570,42 |

PhoBERT-large mất **3,32 lần** thời gian tạo mask. [JSON của base](results/v2/limit1/base/results.json) · [JSON của large](results/v2/limit1/large/results.json)

### Limit 2

| Đầu vào / token đích | FLOPs giữ lại | Dev accuracy | Dev macro-F1 | Test accuracy | Test macro-F1 | Fine-tune (phút:giây) |
|---|---:|---:|---:|---:|---:|---:|
| 128 / 200 | 59,57% | 94,76% | 84,50 | 93,78% | 83,30 | 21:46 |
| 128 / 400 | 59,85% | 95,33% | 86,08 | 93,65% | 82,27 | 21:39 |
| 256 / 200 | 59,86% | 94,95% | 85,59 | 93,59% | 82,42 | 21:30 |
| 256 / 400 | 59,86% | 95,33% | 86,11 | 93,81% | 82,55 | 21:41 |

Tổng thời gian fine-tune theo `train_runtime` là **1 giờ 26 phút 36 giây**. Chỉ một câu calibration chứa thêm nội dung thực khi tăng đầu vào từ 128 lên 256 token, nên phép so sánh có rất ít dữ liệu để đánh giá ảnh hưởng của context dài. [JSON kết quả](results/v2/limit2/results.json)

## Kết quả Limit 3 với seed 2024

Hai lượt PhoBERT-base dùng 200 token đích để tạo mask, sau đó fine-tune trên toàn bộ tập train. Seed calibration và fine-tune đều là `2024`. [Bảng so sánh](../../../README.md#phobert-base-trên-uit-vsfc) · [Kaggle v3](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-sentiment-3-seeds/output?scriptVersionId=382491688)

| Lấy mẫu calibration | Test F1 tiêu cực (%) | Test F1 trung tính (%) | Test F1 tích cực (%) | Fine-tune (phút:giây) | Dữ liệu gốc |
|---|---:|---:|---:|---:|---|
| Ngẫu nhiên | 94,19 | 52,14 | 94,69 | 7:39 | [Chỉ số](results/limit3/seed_2024/random/results.json) · [Manifest](results/limit3/seed_2024/random/input_manifest.json) · [Vị trí calibration](results/limit3/seed_2024/random/calibration_anchors.json) |
| Phân tầng nhẹ theo nhãn | 94,25 | 45,85 | 94,20 | 8:00 | [Chỉ số](results/limit3/seed_2024/light/results.json) · [Manifest](results/limit3/seed_2024/light/input_manifest.json) · [Vị trí calibration](results/limit3/seed_2024/light/calibration_anchors.json) |
