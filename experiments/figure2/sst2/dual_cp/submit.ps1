param(
    [Parameter(Mandatory=$true)][string]$KaggleUsername,
    [int]$Seed = 2024,
    [double[]]$RelativeFlops = @(0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2),
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$ratioArguments = @($RelativeFlops | ForEach-Object { $_.ToString([System.Globalization.CultureInfo]::InvariantCulture) })
python (Join-Path $PSScriptRoot 'prepare.py') --username $KaggleUsername --seed $Seed --relative-flops @ratioArguments
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
if ($PrepareOnly) { return }
kaggle kernels push -p $PSScriptRoot --accelerator NvidiaTeslaT4
if ($LASTEXITCODE -ne 0) { throw 'Kaggle submission failed.' }
Write-Host "Status: kaggle kernels status $KaggleUsername/p-pruning-sst2-dual-cp-flops"
