param(
 [Parameter(Mandatory=$true)][string]$KaggleUsername,
 [Parameter(Mandatory=$true)][ValidateSet('wikitext2','ptb','uvw')][string]$Dataset,
 [Parameter(Mandatory=$true)][ValidateSet('baseline','dual_cp','postprune','all','context_ablation','lambda_ablation','calibration_ablation','calibration_light')][string]$Stage,
 [ValidateSet('mask_tuning','kcm','both')][string]$Method='mask_tuning',
 [int]$Seed=2024,
 [int]$MicroBatch=2,
 [double[]]$RelativeFlops=@(.9,.8,.7,.6,.5),
 [switch]$PrepareOnly
)
$ErrorActionPreference='Stop'
if ($Stage -eq 'all' -and -not $PSBoundParameters.ContainsKey('Method')) { $Method = 'both' }
if ($Stage -in @('context_ablation','lambda_ablation','calibration_ablation','calibration_light') -and -not $PSBoundParameters.ContainsKey('RelativeFlops')) { $RelativeFlops = @(0.6) }
$ratios=@($RelativeFlops | ForEach-Object {$_.ToString([System.Globalization.CultureInfo]::InvariantCulture)})
python (Join-Path $PSScriptRoot 'prepare.py') --username $KaggleUsername --dataset $Dataset --stage $Stage --method $Method --seed $Seed --micro-batch $MicroBatch --ratios @ratios
if ($LASTEXITCODE -ne 0) {throw 'Packaging failed'}
if ($PrepareOnly) {return}
if ($Stage -eq 'postprune') {
 $statusText=kaggle kernels status "$KaggleUsername/p-pruning-$Dataset-gpt2-baseline" 2>&1 | Out-String
 if ($LASTEXITCODE -ne 0 -or $statusText -notmatch '\bCOMPLETE\b') {throw "Baseline must COMPLETE first: $statusText"}
}
$suffix=if ($Stage -eq 'postprune') {$Method} else {$Stage.Replace('_','-')}
$slug="p-pruning-$Dataset-gpt2-$suffix"
kaggle kernels push -p (Join-Path $PSScriptRoot "jobs/$slug") --accelerator NvidiaTeslaT4
if ($LASTEXITCODE -ne 0) {throw 'Kaggle push failed'}
Write-Host "Status: kaggle kernels status $KaggleUsername/$slug"
