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

Chạy Limit 3 theo nhãn cảm xúc trên PhoBERT-base với 200 token đích. `random` lấy từ toàn bộ pool train. `balanced` chia quota đều giữa ba nhãn. `light` kết hợp 75% tỷ lệ nhãn trong pool train và 25% chia đều. Dùng `--neutral-32` cùng `light` ở seed 2024 để thay 4 câu tiêu cực và 5 câu tích cực bằng 9 câu trung tính, giữ nguyên các câu và token đích còn lại.

```bash
RUNNER=experiments/limitations/phobert_uit_vsfc/run_vsfc.py
for strategy in random balanced light; do
  CUDA_VISIBLE_DEVICES=0 python "$RUNNER" --model base --sentiment-sampling \
    --strategy "$strategy" --calibration-seed 2024 --output "/tmp/phobert-uit-vsfc-sentiment/$strategy"
done
CUDA_VISIBLE_DEVICES=0 python "$RUNNER" --model base --sentiment-sampling \
  --strategy light --calibration-seed 2024 --neutral-32 --output /tmp/phobert-uit-vsfc-sentiment/neutral32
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

Tất cả cấu hình được fine-tune trên toàn bộ tập train. Seed calibration và fine-tune đều là `2024`. [Bảng so sánh toàn bộ cấu hình](../../../README.md#phobert-base-trên-uit-vsfc)

| Lấy mẫu 200 câu | Tiêu cực / Trung tính / Tích cực | Test F1 tiêu cực (%) | Test F1 trung tính (%) | Test F1 tích cực (%) | Fine-tune (phút:giây) |
|---|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 93 / 9 / 98 | 94,19 | 52,14 | 94,69 | 7:39 |
| Phân tầng đều theo nhãn | 67 / 67 / 66 | 94,47 | 51,15 | 94,65 | 8:09 |
| Phân tầng nhẹ theo nhãn | 86 / 23 / 91 | 94,25 | 45,85 | 94,20 | 8:00 |
| Quota 23 câu trung tính, chạy lại làm đối chứng | 86 / 23 / 91 | 94,25 | 45,85 | 94,20 | 7:55 |
| Quota 32 câu trung tính | 82 / 32 / 86 | 94,59 | 51,91 | 94,72 | 7:49 |

Dữ liệu gốc gồm chỉ số, manifest và vị trí token calibration:

- Ngẫu nhiên và phân tầng nhẹ theo độ dài ở 200/400 token, cùng đối chứng dense. [JSON](results/limit3/seed_2024/length/) · [Kaggle v2](https://www.kaggle.com/code/lctrnnguynkhi/p-pruning-phobert-uit-vsfc-topic-sampling-200/output?scriptVersionId=382120837)
- Phân tầng đều và nhẹ theo chủ đề, mỗi lượt 200 token. [JSON](results/limit3/seed_2024/topic/) · [Kaggle v6](https://www.kaggle.com/code/lctrnnguynkhi/p-pruning-phobert-uit-vsfc-topic-sampling-200/output?scriptVersionId=382175139)
- Ngẫu nhiên và phân tầng nhẹ theo nhãn ở 200 token. [JSON ngẫu nhiên](results/limit3/seed_2024/random/) · [JSON phân tầng nhẹ](results/limit3/seed_2024/light/) · [Kaggle v3, seed 2024](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-sentiment-3-seeds/output?scriptVersionId=382491688)
- Phân tầng đều theo nhãn ở 200 token. [JSON](results/limit3/seed_2024/balanced/) · [Kaggle v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-balanced-label-200/output?scriptVersionId=382503846)
- So sánh quota 23 và 32 câu trung tính ở 200 token, cùng phiên chạy. [JSON quota 23](results/limit3/seed_2024/neutral_23/) · [JSON quota 32](results/limit3/seed_2024/neutral_32/) · [Kaggle v4](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-uit-vsfc-neutral-quota-2024/output?scriptVersionId=382507503)
