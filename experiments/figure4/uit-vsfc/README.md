# UIT-VSFC figure4

## Rerun fine-tuning speedup only, with a different seed

From the P-pruning repo root:

```powershell
.\experiments\figure4\uit-vsfc\submit.ps1 -KaggleUsername PhamThinhZoro -Seed 42
```

This creates a separate `uit-vsfc-figure4-right-seed42` job. It trains the dense baseline
and Dual-CP at 0.9 through 0.2 retained FLOPs, in that order, in the same T4 job.
It prints `DONE FIGURE4 RIGHT` with seed, fine-tuning seconds, speedup, and dev/test
Accuracy and Macro-F1. JSON results are saved incrementally under
`/kaggle/working/results/uit-vsfc-figure4-right-seed42/`.

Settings stay at four epochs, LR 2e-5, train/eval batch 16, max length 128, FP16,
and best checkpoint selected using dev Macro-F1. The speedup divides the dense
baseline's time in this job by each pruned model's time. The timer surrounds
`Trainer.train`, including epoch dev evaluation and checkpoint saving, as in the
previous run; it excludes pruning and final dev/test prediction.

No Mask-Tuning/KCM or Figure 4 left post-pruning runs are performed in this mode.
Use `-Part all` to request both parts. Add `-PrepareOnly` to package locally without
pushing. Keep the earlier seed's measurements as a separate result; a speedup below
1 at light pruning is a possible observation and is not automatically a code error.

## Original full Figure 4 job



Run from the repository root in PowerShell.



```powershell

python .\experiments\shared\uit_vsfc\prepare.py --experiment figure4 --username PhamThinhZoro

kaggle kernels push -p .\experiments\figure4\uit-vsfc\jobs\phobert\uit-vsfc-figure4 --accelerator NvidiaTeslaT4

```



Loads PhoBERT-base-v2 from the private Kaggle dataset phamthinhzoro/uit-vsfc-phobert-base-v2. Official sentiment splits. PhoBERT-base-v2, seed 2024, LR 2e-5, four epochs,

batch 16 and fixed padding to 128 tokens. Metrics are dev/test Accuracy and

Macro-F1, both on a 0–100 scale. All benchmark results are printed to the log.

Temporary training checkpoints stay under /tmp. Figure 4 uses the same dense

baseline for both post-pruning methods. KCM at 0.2 is the seeded random-head

extension. Pruning time for Ours includes the shared calibration cost per point.

Add --smoke to prepare a one-epoch, 128-sample job with a separate slug.
