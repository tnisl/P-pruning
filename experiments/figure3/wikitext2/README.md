# WikiText-2 — Figure 3

Ba folder baseline, postprune, dual_cp cung cấp lệnh chạy riêng cho WikiText-2.
Các script gọi [runner GPT-2 dùng chung](../gpt2_lm/) và đóng gói mã từ [experiments/shared/pruning/classic](../../shared/pruning/classic/).

GPT-2 ~124M, seed2024, LR1e-4, 10 epoch, effective batch32,
microbatch2 × gradient accumulation16, FP32, block512.
Epoch/LR theo paper, khác bảng README upstream. Chọn checkpoint bằng validation
loss, báo validation/test PPL. Postprune lấy best_model từ output baseline Kaggle.

Chạy từ thư mục gốc repo:

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset wikitext2 --stage baseline
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-wikitext2-gpt2-baseline --accelerator NvidiaTeslaT4
```

Đợi baseline COMPLETE. Hai phương pháp postpruning là hai job riêng:

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset wikitext2 --stage postprune --method mask_tuning
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-wikitext2-gpt2-mask_tuning --accelerator NvidiaTeslaT4
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset wikitext2 --stage postprune --method kcm
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-wikitext2-gpt2-kcm --accelerator NvidiaTeslaT4
```

Dual-CP không phụ thuộc checkpoint baseline:

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset wikitext2 --stage dual_cp
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-wikitext2-gpt2-dual-cp --accelerator NvidiaTeslaT4
```

Mặc định mỗi phương pháp chạy 0.9,0.8,0.7,0.6,0.5. Chạy một mức trước bằng
`--ratios 0.9`. Chia phiên bằng danh sách các mức; lưu output version trước
trước khi push lại cùng job. Không đảm bảo toàn bộ sweep vừa một phiên Kaggle.
Chỉ chạy `prepare.py` nếu muốn kiểm tra gói cục bộ.

```bash
kaggle kernels status your-kaggle-username/p-pruning-wikitext2-gpt2-baseline
kaggle kernels status your-kaggle-username/p-pruning-wikitext2-gpt2-mask_tuning
kaggle kernels status your-kaggle-username/p-pruning-wikitext2-gpt2-kcm
kaggle kernels status your-kaggle-username/p-pruning-wikitext2-gpt2-dual-cp
```

Các adapter KCM/Mask-Tuning GPT2 là bản triển khai local, chưa xác nhận trùng
baseline Figure3. Xem ../gpt2_lm/README.md để biết nguồn, sai khác và kiểm tra
CPU đã thực hiện. Chưa chạy full WikiText-2/GPU. WikiText-2 loader cũ có thể cần xử lý tương
thích nguồn dữ liệu nếu tải thất bại; không tự thay dữ liệu khác.
