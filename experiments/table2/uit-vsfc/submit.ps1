param(
    [Parameter(Mandatory = $true)][string]$KaggleUsername,
    [ValidateRange(0, 2147483647)][int]$Seed = 42,
    [ValidateRange(1, 100000)][int]$SamplingTokens = 200,
    [string]$ModelDataset = 'phamthinhzoro/uit-vsfc-phobert-base-v2',
    [string]$NeutralReferenceMask,
    [string]$NeutralReferenceNotebook,
    [switch]$PrepareOnly
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$preparePath = Join-Path $repoRoot 'experiments/shared/uit_vsfc/prepare.py'
$owner = $KaggleUsername.ToLowerInvariant()
$tokenSuffix = if ($SamplingTokens -ne 200) { "-t$SamplingTokens" } else { '' }
$neutralArgs = @()
$neutralSuffix = ''
if ($NeutralReferenceMask) {
    $maskPath = (Resolve-Path -LiteralPath $NeutralReferenceMask).Path
    $neutralArgs = @('--neutral-reference', $maskPath)
    $neutralSuffix = '-neutral32'
}
if ($NeutralReferenceNotebook) {
    if ($NeutralReferenceMask) { throw 'Choose one neutral reference source.' }
    $neutralArgs = @('--neutral-reference-notebook', $NeutralReferenceNotebook.ToLowerInvariant())
    $neutralSuffix = '-neutral32'
}
$slug = "uit-vsfc-table2$tokenSuffix$neutralSuffix-seed$Seed"
$jobPath = Join-Path $PSScriptRoot "jobs/$slug"

python $preparePath --experiment table2 --username $owner --seed $Seed --sampling-tokens $SamplingTokens --model-dataset $ModelDataset @neutralArgs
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
