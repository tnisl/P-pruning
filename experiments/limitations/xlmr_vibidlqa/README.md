# Limitation 2 · Đo calibration XLM-RoBERTa-large trên ViBidLQA

Đo độ tương đồng cosine (attention head / neuron FFN) và độ trùng khớp mask (Jaccard) cho `FacebookAI/xlm-roberta-large` khi mở rộng cửa sổ calibration qua **128, 256 và 512 token** trên `preview/ViBidLQA` (không fine-tune).

Cả ba cửa sổ được ghép cặp trên cùng tập **200 và 400 vị trí token đích** (bộ 200 là tiền tố của bộ 400), giữ khớp `input_ids[target]` và `position_ids[target]` theo khung 512. Dual-CP đặt mục tiêu giữ 60% FLOPs, $\lambda = 5$, seed `2024`.

## Chạy

Từ thư mục gốc repo (cần cài `experiments/limitations/phobert_vibidlqa/requirements.txt` kèm `sentencepiece` và `protobuf`):

```bash
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt sentencepiece protobuf

# 1. Chỉ đo calibration (cosine + Jaccard, chạy được trên GPU 4 GB VRAM)
python experiments/limitations/xlmr_vibidlqa/run_calibration.py \
  --output /tmp/xlmr-vibidlqa-cal

# 2. Calibration + fine-tune 512 token trên ViBidLQA (cần GPU >= 16 GB VRAM, ví dụ T4)
python experiments/limitations/xlmr_vibidlqa/run_finetune.py \
  --budget 200 --output /tmp/xlmr-vibidlqa-ft-200
```

Trên GPU 4 GB VRAM, `--dtype auto` tự chọn FP16 khi forward (`--batch-size 2`) và ép activation về FP32 trên CPU trước khi tính cosine và phân cụm.

## Kết quả (RTX 3050 Laptop GPU, 366,95 giây)

Trong 200 mẫu đầu có **200/200** mẫu vượt 128 token và **133/200** mẫu vượt 256 token (400 mẫu: 360/400 > 128 và 154/400 > 256). [Manifest](results/local_rtx3050/manifest.json) · [JSON kết quả](results/local_rtx3050/results.json) · [Anchors](results/local_rtx3050/anchors.json)

| Context calibration | Token đích | FLOPs giữ lại | Cosine attention / FFN | Jaccard vs 512 (h / n) | Jaccard vs 256 (h / n) |
|---:|---:|---:|---:|---:|---:|
| 128 | 200 | 59,79% | 0,3603 / **0,3013** | 0,8994 / 0,7546 | 0,9259 / 0,7699 |
| 256 | 200 | 59,85% | 0,3616 / 0,2945 | 0,9469 / 0,8474 | 1,0000 / 1,0000 |
| 512 | 200 | 59,79% | 0,3623 / **0,2940** | 1,0000 / 1,0000 | 0,9469 / 0,8474 |
| 128 | 400 | 59,90% | 0,3468 / **0,2949** | 0,9319 / 0,8083 | 0,9319 / 0,8174 |
| 256 | 400 | 59,80% | 0,3461 / 0,2895 | 0,9810 / 0,8973 | 1,0000 / 1,0000 |
| 512 | 400 | 59,89% | 0,3465 / **0,2891** | 1,0000 / 1,0000 | 0,9810 / 0,8973 |

## Kết quả fine-tune (Kaggle 2×T4, cửa sổ đánh giá 512 token)

Fine-tune 3 epoch, lr `2e-5`, batch hiệu dụng 32, FP16 + gradient checkpointing. [JSON kết quả](results/kaggle_2t4_ft/combined_results.json) · [Phiên Kaggle 2×T4](https://www.kaggle.com/code/cymeu4l0t/p-pruning-xlmr-large-vibidlqa-limit2-ft)

| Context / Token đích | FLOPs giữ lại | Jaccard vs 512 (h / n) | Dev EM / F1 | Test EM / F1 | Train (giây) |
|---|---:|---:|---:|---:|---:|
| 128 / 200 | 59,91% | 0,8994 / 0,7537 | **48,47 / 78,73** | 35,40 / **68,90** | 1.969 |
| 256 / 200 | 59,75% | 0,9377 / 0,8468 | 47,57 / 77,82 | 35,00 / 68,35 | 1.952 |
| 512 / 200 | 59,78% | 1,0000 / 1,0000 | 44,68 / 76,79 | **35,50** / 68,05 | 1.915 |
| 128 / 400 | 59,71% | 0,9317 / 0,8093 | 44,50 / 75,39 | 34,10 / 66,12 | 1.989 |
| 256 / 400 | 59,81% | 0,9810 / 0,8976 | 45,05 / 76,76 | 33,30 / 66,61 | 2.035 |
| 512 / 400 | 59,91% | 1,0000 / 1,0000 | 45,59 / 76,16 | 31,70 / 66,63 | 2.011 |
