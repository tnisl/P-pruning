# Figure 3 trên UVW-2026

Đóng gói runner GPT-2 dùng chung, rồi gửi script từ thư mục gốc repo.

```bash
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage all
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-all --accelerator NvidiaTeslaT4
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage context_ablation
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-context-ablation --accelerator NvidiaTeslaT4
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage calibration_ablation
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-calibration-ablation --accelerator NvidiaTeslaT4
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage calibration_light
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-calibration-light --accelerator NvidiaTeslaT4
python experiments/figure3/gpt2_lm/prepare.py --username your-kaggle-username --dataset uvw --stage lambda_ablation
kaggle kernels push -p experiments/figure3/gpt2_lm/jobs/p-pruning-uvw-gpt2-lambda-ablation --accelerator NvidiaTeslaT4
```

Chỉ chạy `prepare.py` nếu muốn đóng gói cục bộ. Cấu hình, đầu ra và lệnh đánh giá theo nhóm nằm trong [hướng dẫn runner GPT-2](../gpt2_lm/README.md).
