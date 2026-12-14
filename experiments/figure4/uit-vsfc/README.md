# Figure 4 · UIT-VSFC

Chạy từ thư mục gốc repo trong Bash với Kaggle CLI đã xác thực.

```bash
python experiments/shared/uit_vsfc/prepare.py --experiment figure4 --username YOUR_KAGGLE_USERNAME
kaggle kernels push -p experiments/figure4/uit-vsfc/jobs/uit-vsfc-figure4 --accelerator NvidiaTeslaT4
```

Job tải PhoBERT-base-v2 từ Kaggle dataset riêng tư `phamthinhzoro/uit-vsfc-phobert-base-v2`. Dùng `--model-dataset OWNER/DATASET` nếu cần gắn bản checkpoint mà tài khoản có quyền truy cập.

KCM và Mask-Tuning dùng chung checkpoint dense. Ở mức 20% FLOPs, KCM cắt thêm attention head ngẫu nhiên theo seed. Thời gian pruning của Dual-CP tính cả chi phí calibration được dùng chung cho các mức. Các lượt dùng split sentiment chính thức, seed 2024, learning rate `2e-5`, batch 16, 4 epoch và padding cố định 128 token. Accuracy và macro-F1 trên dev/test được in trong log. Checkpoint tạm lưu dưới `/tmp`.

Thêm `--smoke` khi đóng gói để chạy một epoch với 128 mẫu, rồi dùng đường dẫn `experiments/figure4/uit-vsfc/jobs/uit-vsfc-figure4-smoke` khi gửi.
