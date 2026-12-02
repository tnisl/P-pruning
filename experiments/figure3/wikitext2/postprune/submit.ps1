param(
    [Parameter(Mandatory=$true)][string]$KaggleUsername,
    [ValidateSet('mask_tuning','kcm','both')][string]$Method = 'mask_tuning',
    [int]$Seed = 2024,
    [int]$MicroBatch = 2,
    [double[]]$RelativeFlops = @(0.9,0.8,0.7,0.6,0.5),
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$common = Join-Path $PSScriptRoot '../../gpt2_lm/submit.ps1'
& $common -KaggleUsername $KaggleUsername -Dataset wikitext2 -Stage postprune -Method $Method -Seed $Seed -MicroBatch $MicroBatch -RelativeFlops $RelativeFlops -PrepareOnly:$PrepareOnly
