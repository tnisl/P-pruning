# Thực nghiệm SST-2

Ba job dùng BERT-base-uncased, seed 2024, learning rate 2e-5, batch 16, 4 epoch và độ dài tối đa 64 token. Chọn checkpoint tốt nhất theo Accuracy validation. Mỗi lệnh push một job riêng trên Kaggle T4.

```bash
python experiments/figure2/prepare_baseline.py --task sst2 --username your-kaggle-username
kaggle kernels push -p experiments/figure2/sst2/baseline/jobs/p-pruning-sst2-baseline --accelerator NvidiaTeslaT4
```

Đợi baseline `COMPLETE` rồi chạy Mask-Tuning và KCM cùng một job:

```bash
python experiments/figure2/sst2/postprune/prepare.py --username your-kaggle-username
kaggle kernels push -p experiments/figure2/sst2/postprune --accelerator NvidiaTeslaT4
```

Có thể chạy riêng từng phương pháp bằng `--method mask_tuning` hoặc `--method kcm`.

Dual-CP bắt đầu từ BERT pretrained và fine-tune sau pruning ở từng mức; chạy độc lập với baseline:

```bash
python experiments/figure2/sst2/dual_cp/prepare.py --username your-kaggle-username --seed 2024
kaggle kernels push -p experiments/figure2/sst2/dual_cp --accelerator NvidiaTeslaT4
```

Chạy thử hai mức trước bằng `--relative-flops 0.9 0.6`. Kết quả ghi theo từng mức trong output Kaggle, gồm `results.json`, `comparison.csv`, các mask và checkpoint/weights nếu phù hợp.

GLUE SST-2 không công khai nhãn test: job tính Accuracy và F1 trên validation; baseline xuất `SST-2.tsv` cho tập test không nhãn. Không gọi điểm validation là test. Accuracy là metric chính của SST-2; F1 là F1 nhị phân cho nhãn 1.

KCM gốc chỉ cắt FFN. Ở mức FLOPs mà cách này không khả thi, code dùng phương án thử nghiệm `kcm_head_extension`, được ghi nhãn riêng. Dual-CP dùng phân bổ fallback khi công thức lambda=5 không khả thi; đây là điều chỉnh của mình, không xác nhận là cấu hình tác giả.

Các job post-pruning đánh giá trên model dense với mask; FLOPs là ước tính theo mask, không phải phép đo tốc độ suy luận thực tế.
