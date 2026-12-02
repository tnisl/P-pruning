param([Parameter(Mandatory=$true)][string]$KaggleUsername)
$ErrorActionPreference = 'Stop'
python (Join-Path $PSScriptRoot 'prepare.py') --username $KaggleUsername
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
kaggle kernels push -p $PSScriptRoot --accelerator NvidiaTeslaT4
if ($LASTEXITCODE -ne 0) { throw 'Kaggle submission failed. Check login, account GPU access, and quota.' }
Write-Host "Status: kaggle kernels status $KaggleUsername/p-pruning-mrpc-baseline"
