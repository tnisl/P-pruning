# UIT-VSFC · Table 2 (PhoBERT-base-v2)

Đánh giá các thành phần phân cụm của Dual-CP (`Dense`, `Random`, `+MC`, `+CS`) ở mức giữ **60% FLOPs** ($\lambda = 5$, padding cố định 128 token, 4 epoch, lr `2e-5`, batch 16) trên bộ dữ liệu cảm xúc **UIT-VSFC**.

## 1. Chạy trên Kaggle (1 seed, dùng Kaggle dataset riêng tư)

Từ thư mục gốc repo:

```bash
python experiments/shared/uit_vsfc/prepare.py --experiment table2 --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/table2/uit-vsfc/jobs/phobert/uit-vsfc-table2 --accelerator NvidiaTeslaT4
```

Mặc định tải PhoBERT-base-v2 từ dataset `phamthinhzoro/uit-vsfc-phobert-base-v2` (có thể truyền `--model-dataset OWNER/DATASET` hoặc `--smoke` để kiểm tra nhanh 1 epoch / 128 mẫu). Trên Windows có thể dùng `experiments/table2/uit-vsfc/submit.ps1`.

## 2. Chẩn đoán 3 seed (2024–2026) trên mirror công khai

Chạy trực tiếp trên GPU CUDA với mirror công khai `minhtt/phobert-base-v2` (không cần dataset riêng tư), lưu Accuracy, Macro-F1 và F1 từng lớp (`negative`, `neutral`, `positive`) vào `summary.json`:

```bash
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt scikit-learn
python experiments/table2/uit-vsfc/run_3seeds.py \
  --seeds 2024 2025 2026 --output /tmp/uit-vsfc-table2-3seeds
```

### Kết quả tổng hợp 3 seed (`2024, 2025, 2026`)

[JSON chi tiết](results/3seeds_diag/summary.json)

| Cấu hình | FLOPs giữ lại | Test Accuracy (%) | Test Macro-F1 (%) | Test F1 Neutral (%) |
|---|---:|---:|---:|---:|
| Dense (`n=1`) | 100,00% | 94,09 | 83,96 | 60,56 |
| Random (`n=3`) | 59,66% | 92,54 ± 1,45 | 79,26 ± 2,59 | 48,91 ± 5,36 |
| +MC (`n=3`) | 59,66% | 92,22 ± 0,55 | 77,61 ± 1,05 | 44,47 ± 2,12 |
| **+CS (`n=3`)** | 59,66% | **93,37 ± 0,11** | **81,35 ± 0,82** | **53,83 ± 2,41** |
