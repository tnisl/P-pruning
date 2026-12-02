param([Parameter(Mandatory=$true)][string]$KaggleUsername,[switch]$PrepareOnly)
$ErrorActionPreference='Stop'
$metadata=@{id="$KaggleUsername/p-pruning-qnli-baseline";title='p-pruning-qnli-baseline';code_file='run.py';language='python';kernel_type='script';is_private=$true;enable_gpu=$true;enable_internet=$true;machine_shape='NvidiaTeslaT4';dataset_sources=@();competition_sources=@();kernel_sources=@();model_sources=@()}
[System.IO.File]::WriteAllText((Join-Path $PSScriptRoot 'kernel-metadata.json'),($metadata | ConvertTo-Json -Depth 5),(New-Object System.Text.UTF8Encoding($false)))
if ($PrepareOnly) { return }
kaggle kernels push -p $PSScriptRoot --accelerator NvidiaTeslaT4
if ($LASTEXITCODE -ne 0) { throw 'Kaggle submission failed.' }
Write-Host "Status: kaggle kernels status $KaggleUsername/p-pruning-qnli-baseline"
