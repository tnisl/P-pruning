param(
    [Parameter(Mandatory=$true)][string]$KaggleUsername,
    [ValidateSet('both','mask_tuning','kcm')][string]$Method = 'both',
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
python (Join-Path $PSScriptRoot 'prepare.py') --username $KaggleUsername --method $Method
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
if ($PrepareOnly) { return }
$jobStatus = kaggle kernels status "$KaggleUsername/p-pruning-mrpc-baseline" 2>&1 | Out-String
if ($LASTEXITCODE -ne 0 -or $jobStatus -notmatch '\bCOMPLETE\b') {
    throw "The BERT single-seed baseline job must COMPLETE first. Current status: $jobStatus"
}
kaggle kernels push -p $PSScriptRoot --accelerator NvidiaTeslaT4
if ($LASTEXITCODE -ne 0) { throw 'Kaggle submission failed.' }
$suffix = @{ both='postprune'; mask_tuning='mask-tuning'; kcm='kcm' }[$Method]
Write-Host "Status: kaggle kernels status $KaggleUsername/p-pruning-mrpc-$suffix"
