# Figure 3 trên UVW-2026

Dùng `submit.ps1` trong thư mục này để gọi runner GPT-2 dùng chung. Từ thư mục gốc repo:

```powershell
.\experiments\figure3\uvw\submit.ps1 -KaggleUsername your-kaggle-username -Stage all
.\experiments\figure3\uvw\submit.ps1 -KaggleUsername your-kaggle-username -Stage context_ablation
.\experiments\figure3\uvw\submit.ps1 -KaggleUsername your-kaggle-username -Stage calibration_ablation
.\experiments\figure3\uvw\submit.ps1 -KaggleUsername your-kaggle-username -Stage calibration_light
.\experiments\figure3\uvw\submit.ps1 -KaggleUsername your-kaggle-username -Stage lambda_ablation
```

Thêm `-PrepareOnly` để đóng gói cục bộ. Cấu hình, đầu ra và lệnh đánh giá theo nhóm nằm trong [hướng dẫn runner GPT-2](../gpt2_lm/README.md).
