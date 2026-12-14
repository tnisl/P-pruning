# Table 2 · UIT-VSFC

Chạy từ thư mục gốc repo trong Bash với Kaggle CLI đã xác thực.

```bash
python experiments/shared/uit_vsfc/prepare.py --experiment table2 --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/table2/uit-vsfc/jobs/uit-vsfc-table2 --accelerator NvidiaTeslaT4
```

Job tải PhoBERT-base-v2 từ Kaggle dataset riêng tư `phamthinhzoro/uit-vsfc-phobert-base-v2`. Dùng `--model-dataset OWNER/DATASET` nếu cần gắn bản checkpoint mà tài khoản có quyền truy cập.

Job chạy dense, Random, +MC và +CS. Các lượt dùng split sentiment chính thức, seed 2024, learning rate `2e-5`, batch 16, 4 epoch và padding cố định 128 token. Accuracy và macro-F1 trên dev/test được in trong log. Checkpoint tạm lưu dưới `/tmp`.

Thêm `--smoke` khi đóng gói để chạy một epoch với 128 mẫu, rồi dùng đường dẫn `experiments/table2/uit-vsfc/jobs/uit-vsfc-table2-smoke` khi gửi.
