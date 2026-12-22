# Limitation 2 · XLM-RoBERTa-large trên ViBidLQA (128 / 256 / 512 token)

Kiểm chứng tác động của độ dài cửa sổ calibration (**128, 256 và 512 token**) trên `FacebookAI/xlm-roberta-large` và `preview/ViBidLQA` với mục tiêu giữ **60% FLOPs**, $\lambda = 5$, seed `2024`. Cả ba cửa sổ được ghép cặp trên cùng tập token đích, giữ khớp `input_ids[target]` và `position_ids[target]`.

## Chạy thực nghiệm

Từ thư mục gốc repo:

```bash
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt sentencepiece protobuf

# 1. Chỉ đo calibration (cosine + Jaccard, chạy được trên GPU 4 GB VRAM)
python experiments/limitations/xlmr_vibidlqa/run.py --mode calibrate --budget 200 \
  --output /tmp/xlmr-vibidlqa-cal

# 2. Calibration + fine-tune 512 token (cần GPU >= 16 GB VRAM, ví dụ T4)
python experiments/limitations/xlmr_vibidlqa/run.py --mode finetune --budget 200 \
  --output /tmp/xlmr-vibidlqa-ft-200
```

Trên GPU $\le 6$ GB VRAM, `--dtype auto` tự chọn FP16 khi forward (`--batch-size 2`) và ép activation về FP32 trên CPU trước khi tính cosine và phân cụm. Đổi `--budget 400` nếu muốn chạy thêm ngân sách 400 token.

## Kết quả chính (200 token đích, cửa sổ đánh giá 512 token)

Trong 200 mẫu đầu có **200/200** mẫu vượt 128 token và **133/200** mẫu vượt 256 token. Fine-tune 3 epoch, lr `2e-5`, batch hiệu dụng 32, FP16 + gradient checkpointing. [JSON calibration (RTX 3050)](results/local_rtx3050/results.json) · [JSON fine-tune (Kaggle 2×T4)](results/kaggle_2t4_ft/combined_results.json)

| Context calibration | FLOPs giữ lại | Cosine attention / FFN | Jaccard vs 512 (h / n) | Dev EM / F1 | Test EM / F1 |
|---:|---:|---:|---:|---:|---:|
| 128 | 59,91% | 0,3603 / **0,3013** | 0,8994 / 0,7537 | **48,47 / 78,73** | 35,40 / **68,90** |
| 256 | 59,75% | 0,3616 / 0,2945 | 0,9377 / 0,8468 | 47,57 / 77,82 | 35,00 / 68,35 |
| 512 | 59,78% | **0,3623** / 0,2940 | 1,0000 / 1,0000 | 44,68 / 76,79 | **35,50** / 68,05 |
