# QNLI — Kaggle T4

Một seed 2024, BERT-base-uncased, LR 2e-5, batch 16, 4 epoch, FP32, tối đa 128 token. Đây là cấu hình được chọn trong các giá trị repo liệt kê, không khẳng định là cấu hình riêng tác giả dùng cho QNLI.

Input gồm question và sentence. Train 104743 mẫu; validation 5463 mẫu. Accuracy là metric chính; F1 nhị phân cho nhãn 1 được lưu thêm. Test GLUE ẩn nhãn: chỉ baseline xuất QNLI.tsv, không báo điểm test. Chọn checkpoint theo validation Accuracy.

## Chạy từ Bash ở thư mục gốc repo

```bash
python --version
kaggle --version
```

Nếu chưa có Kaggle CLI: `python -m pip install kaggle`. Đăng nhập đã lưu vẫn dùng được sau khi khởi động lại máy; không cần nhập lại API key nếu CLI vẫn xác thực được.

## 1. Baseline

```bash
python experiments/figure2/prepare_baseline.py --task qnli --username your-kaggle-username
kaggle kernels push -p experiments/figure2/qnli/baseline/jobs/p-pruning-qnli-baseline --accelerator NvidiaTeslaT4
kaggle kernels status your-kaggle-username/p-pruning-qnli-baseline
```

Chờ trạng thái COMPLETE. Checkpoint best_model lưu trong output Kaggle của job baseline.

## 2. KCM và Mask-Tuning

```bash
python experiments/figure2/qnli/postprune/prepare.py --username your-kaggle-username
kaggle kernels push -p experiments/figure2/qnli/postprune --accelerator NvidiaTeslaT4
kaggle kernels status your-kaggle-username/p-pruning-qnli-postprune
```

Một job chạy cả hai phương pháp, mỗi phương pháp đủ 8 mức 0.9 đến 0.2 và đánh giá thêm baseline 1.0. Nạp checkpoint baseline từ Kaggle Input; không train lại baseline.

## 3. Dual-CP

```bash
python experiments/figure2/qnli/dual_cp/prepare.py --username your-kaggle-username --seed 2024
kaggle kernels push -p experiments/figure2/qnli/dual_cp --accelerator NvidiaTeslaT4
kaggle kernels status your-kaggle-username/p-pruning-qnli-dual-cp-flops
```

Tám mức 0.9 đến 0.2: mỗi mức pruning BERT pretrained rồi fine-tune độc lập. Chạy độc lập với baseline. Có thể chia phiên bằng `--relative-flops 0.9 0.8 0.7 0.6` và `--relative-flops 0.5 0.4 0.3 0.2`; lưu output phiên trước trước khi push lại cùng job.

## Lưu ý phương pháp

Code dùng chung từ [experiments/shared/pruning/classic](../../shared/pruning/classic/). KCM ở ngân sách không khả thi với FFN-only dùng kcm_head_extension, là bản mở rộng thử nghiệm, không phải KCM gốc. Dual-CP ghi rõ fallback phân bổ nếu công thức lambda=5 không khả thi. FLOPs là ước tính theo các phần được giữ, không phải tốc độ đo trực tiếp. Các job lưu kết quả, dự đoán, cấu hình và mask trong output Kaggle.
