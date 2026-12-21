# Table 2 · UIT-VSFC

Chạy từ thư mục gốc repo trong Bash với Kaggle CLI đã xác thực.

```bash
python experiments/shared/uit_vsfc/prepare.py --experiment table2 --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/table2/uit-vsfc/jobs/uit-vsfc-table2 --accelerator NvidiaTeslaT4
```

Job tải PhoBERT-base-v2 từ Kaggle dataset riêng tư `phamthinhzoro/uit-vsfc-phobert-base-v2`. Dùng `--model-dataset OWNER/DATASET` nếu cần gắn bản checkpoint mà tài khoản có quyền truy cập.

Job chạy dense, Random, +MC và +CS. Các lượt dùng split sentiment chính thức, seed 2024, learning rate `2e-5`, batch 16, 4 epoch và padding cố định 128 token. Accuracy và macro-F1 trên dev/test được in trong log. Checkpoint tạm lưu dưới `/tmp`.

Thêm `--smoke` khi đóng gói để chạy một epoch với 128 mẫu, rồi dùng đường dẫn `experiments/table2/uit-vsfc/jobs/uit-vsfc-table2-smoke` khi gửi.

## Chẩn đoán lặp 3 seed (`2024, 2025, 2026`) kèm F1 từng lớp

Chạy trực tiếp trên máy có CUDA GPU (dùng mirror công khai `minhtt/phobert-base-v2@108d4528`, không cần dataset Kaggle riêng tư; lượt seed `2024` trùng khớp 100% với kết quả gốc):

```bash
python -m pip install -r experiments/limitations/phobert_vibidlqa/requirements.txt scikit-learn
python experiments/table2/uit-vsfc/run_3seeds.py \
  --seeds 2024 2025 2026 --output /tmp/uit-vsfc-table2-3seeds
```

[JSON tổng hợp 3 seed](results/3seeds_diag/summary.json) · [Phiên Kaggle 2×T4](https://www.kaggle.com/code/cymeu4l0t/p-pruning-table2-vsfc-3seeds-diag)

| Cấu hình | Test Acc (%) | Test Macro-F1 (%) | Test Neg F1 | Test Neu F1 | Test Pos F1 |
|---|---:|---:|---:|---:|---:|
| Dense (`2024`) | 94,09 | 83,96 | 95,62 | 60,56 | 95,71 |
| Random (`n=3`) | 92,54 ± 1,45 | 79,26 ± 2,59 | 94,40 ± 1,32 | 48,91 ± 5,36 | 94,49 ± 1,12 |
| +MC (`n=3`) | 92,22 ± 0,55 | 77,61 ± 1,05 | 94,05 ± 0,67 | **44,47 ± 2,12** | 94,31 ± 0,36 |
| **+CS (`n=3`)** | **93,37 ± 0,11** | **81,35 ± 0,82** | **95,05 ± 0,14** | **53,83 ± 2,41** | **95,16 ± 0,09** |
