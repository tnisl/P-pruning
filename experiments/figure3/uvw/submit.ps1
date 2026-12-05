param(
    [Parameter(Mandatory=$true)][string]$KaggleUsername,
    [Parameter(Mandatory=$true)]
    [ValidateSet('baseline','dual_cp','postprune','all','context_ablation','lambda_ablation','calibration_ablation','calibration_light')]
    [string]$Stage,
    [ValidateSet('mask_tuning','kcm','both')][string]$Method,
    [int]$Seed = 2024,
    [int]$MicroBatch = 2,
    [double[]]$RelativeFlops,
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$common = Join-Path $PSScriptRoot '../gpt2_lm/submit.ps1'
& $common -Dataset uvw @PSBoundParameters
