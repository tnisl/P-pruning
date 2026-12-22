# WikiText-2 — Figure 3

Ba folder baseline, postprune, dual_cp cung cấp lệnh chạy riêng cho WikiText-2.
Các script gọi [runner GPT-2 dùng chung](../gpt2_lm/) và đóng gói mã từ [experiments/shared/pruning/classic](../../shared/pruning/classic/).

GPT-2 ~124M, seed2024, LR1e-4, 10 epoch, effective batch32,
microbatch2 × gradient accumulation16, FP32, block512.
Epoch/LR theo paper, khác bảng README upstream. Chọn checkpoint bằng validation
loss, báo validation/test PPL. Postprune lấy best_model từ output baseline Kaggle.

Chạy từ thư mục gốc repo:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\experiments\figure3\wikitext2\baseline\submit.ps1 -KaggleUsername your-kaggle-username
```

Đợi baseline COMPLETE. Hai phương pháp postpruning là hai job riêng:

```powershell
.\experiments\figure3\wikitext2\postprune\submit.ps1 -KaggleUsername your-kaggle-username -Method mask_tuning
.\experiments\figure3\wikitext2\postprune\submit.ps1 -KaggleUsername your-kaggle-username -Method kcm
```

Dual-CP không phụ thuộc checkpoint baseline:

```powershell
.\experiments\figure3\wikitext2\dual_cp\submit.ps1 -KaggleUsername your-kaggle-username
```

Mặc định mỗi phương pháp chạy 0.9,0.8,0.7,0.6,0.5. Chạy một mức trước bằng
`-RelativeFlops 0.9`. Chia phiên bằng danh sách các mức; lưu output version trước
trước khi push lại cùng job. Không đảm bảo toàn bộ sweep vừa một phiên Kaggle.
Thêm `-PrepareOnly` để kiểm tra đóng gói mà không push hoặc tiêu GPU.

```powershell
kaggle kernels status your-kaggle-username/p-pruning-wikitext2-gpt2-baseline
kaggle kernels status your-kaggle-username/p-pruning-wikitext2-gpt2-mask_tuning
kaggle kernels status your-kaggle-username/p-pruning-wikitext2-gpt2-kcm
kaggle kernels status your-kaggle-username/p-pruning-wikitext2-gpt2-dual-cp
```

Các adapter KCM/Mask-Tuning GPT2 là bản triển khai local, chưa xác nhận trùng
baseline Figure3. Xem ../gpt2_lm/README.md để biết nguồn, sai khác và kiểm tra
CPU đã thực hiện. Chưa chạy full WikiText-2/GPU. WikiText-2 loader cũ có thể cần xử lý tương
thích nguồn dữ liệu nếu tải thất bại; không tự thay dữ liệu khác.
