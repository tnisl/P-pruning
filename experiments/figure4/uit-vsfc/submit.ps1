param(
    [Parameter(Mandatory = $true)][string]$KaggleUsername,
    [ValidateRange(0, 2147483647)][int]$Seed = 42,
    [ValidateSet('right', 'all', 'diagnose', 'benchmark', 'padding', 'length-probe', 'layer11-probe')][string]$Part = 'right',
    [ValidateSet("phobert-v2", "xlmr-base")][string]$Backbone = "phobert-v2",
    [string]$ModelDataset = 'phamthinhzoro/uit-vsfc-phobert-base-v2',
    [switch]$PrepareOnly
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$preparePath = Join-Path $repoRoot 'experiments/shared/uit_vsfc/prepare.py'
$owner = $KaggleUsername.ToLowerInvariant()
$partSuffix = if ($Part -ne 'all') { "-$Part" } else { '' }
$backboneSuffix = if ($Backbone -eq "xlmr-base") { "-xlmr-base" } else { "" }
$slug = "uit-vsfc-figure4$partSuffix$backboneSuffix-seed$Seed"
$folder = if ($Backbone -eq 'xlmr-base') { 'jobs/xlmr' } else { 'jobs/phobert' }
$diagnostics = @{ 'benchmark' = 'benchmark'; 'padding' = 'padding'; 'length-probe' = 'length_groups'; 'layer11-probe' = 'layer_ablation'; 'diagnose' = 'timing' }
if ($diagnostics.ContainsKey($Part)) { $folder = 'diagnostics/' + $diagnostics[$Part] }
$jobPath = Join-Path $PSScriptRoot "$folder/$slug"

python $preparePath --experiment figure4 --username $owner --seed $Seed --figure4-part $Part --model-dataset $ModelDataset --backbone $Backbone
if ($LASTEXITCODE -ne 0) { throw "Packaging failed for seed $Seed." }

if ($PrepareOnly) {
    Write-Host "Prepared seed $Seed at $jobPath"
    Write-Host "Push: kaggle kernels push -p `"$jobPath`" --accelerator NvidiaTeslaT4"
    return
}

kaggle kernels push -p $jobPath --accelerator NvidiaTeslaT4
if ($LASTEXITCODE -ne 0) { throw "Kaggle push failed for seed $Seed." }
Write-Host "Status: kaggle kernels status $owner/$slug"
Write-Host "Notebook: https://www.kaggle.com/code/$owner/$slug"
