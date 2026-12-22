# MRPC

Chạy từ thư mục gốc repo, một seed 2024.

```powershell
.\experiments\figure2\mrpc\baseline\submit.ps1 -KaggleUsername your-kaggle-username
```

Đợi baseline hoàn tất rồi chạy KCM và Mask-Tuning:

```powershell
.\experiments\figure2\mrpc\postprune\submit.ps1 -KaggleUsername your-kaggle-username
```

Dual-CP chạy độc lập, mặc định tám mức FLOPs 0.9 đến 0.2:

```powershell
.\experiments\figure2\mrpc\dual_cp\submit.ps1 -KaggleUsername your-kaggle-username -Seed 2024
```

Code nguồn dùng chung nằm tại [experiments/shared/pruning/classic](../../shared/pruning/classic/).
