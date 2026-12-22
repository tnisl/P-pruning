# MRPC

Chạy từ thư mục gốc repo, một seed 2024.

```bash
python experiments/figure2/mrpc/baseline/prepare.py --username your-kaggle-username
kaggle kernels push -p experiments/figure2/mrpc/baseline --accelerator NvidiaTeslaT4
```

Đợi baseline hoàn tất rồi chạy KCM và Mask-Tuning:

```bash
python experiments/figure2/mrpc/postprune/prepare.py --username your-kaggle-username
kaggle kernels push -p experiments/figure2/mrpc/postprune --accelerator NvidiaTeslaT4
```

Dual-CP chạy độc lập, mặc định tám mức FLOPs 0.9 đến 0.2:

```bash
python experiments/figure2/mrpc/dual_cp/prepare.py --username your-kaggle-username --seed 2024
kaggle kernels push -p experiments/figure2/mrpc/dual_cp --accelerator NvidiaTeslaT4
```

Code nguồn dùng chung nằm tại [experiments/shared/pruning/classic](../../shared/pruning/classic/).
