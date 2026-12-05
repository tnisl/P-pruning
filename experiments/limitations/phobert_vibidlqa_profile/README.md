# Limitation 1 trên PhoBERT và ViBidLQA

Runner đo chi phí tạo mask Dual-CP cho PhoBERT-base và PhoBERT-large. Hai cấu hình dùng cùng 200 token đích calibration trên tập train, cửa sổ 256 token, seed `2024`, mục tiêu giữ 60% FLOPs attention và FFN, và λ = 5. Mỗi phiên chạy trên một Tesla T4, dùng FP32, bốn luồng PyTorch trên CPU và ba lượt đo sau một batch làm nóng.

Chạy từ thư mục gốc repo trong môi trường Linux có GPU và PyTorch hỗ trợ CUDA.

```bash
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt
CUDA_VISIBLE_DEVICES=0 python experiments/limitations/phobert_vibidlqa_profile/run_profile.py --model base --output /tmp/phobert-profile-base
CUDA_VISIBLE_DEVICES=0 python experiments/limitations/phobert_vibidlqa_profile/run_profile.py --model large --output /tmp/phobert-profile-large
```

`results.json` ghi thời gian thu activation, so sánh theo cặp, phân cụm, tìm ngưỡng và tạo mask, kèm FLOPs và bộ nhớ đỉnh. Tổng thời gian tính từ thu activation đến khi tạo xong mask. `manifest.json` ghi cấu hình và `calibration_anchors.json` ghi 200 vị trí lấy mẫu. `masks.pt` chứa mask dùng chung cho cả ba lượt của mỗi mô hình.

| Mô hình | Pruning trung vị | FLOPs giữ lại | Số liệu |
|---|---:|---:|---|
| PhoBERT-base | 35,84 giây | 59,40% | [JSON](results/base/results.json) · [Kaggle v1](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-base-vibidlqa-profiling/output?scriptVersionId=378591502) |
| PhoBERT-large | 126,83 giây | 59,83% | [JSON](results/large/results.json) · [Kaggle v4](https://www.kaggle.com/code/cymeu4l0t/p-pruning-phobert-large-vibidlqa-profiling/output?scriptVersionId=378593797) |
