param(
    [Parameter(Mandatory=$true)][string]$KaggleUsername,
    [int]$Seed = 2024,
    [int]$MicroBatch = 2,
    [double[]]$RelativeFlops = @(0.9,0.8,0.7,0.6,0.5),
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$common = Join-Path $PSScriptRoot '../../gpt2_lm/submit.ps1'
& $common -KaggleUsername $KaggleUsername -Dataset wikitext2 -Stage dual_cp -Seed $Seed -MicroBatch $MicroBatch -RelativeFlops $RelativeFlops -PrepareOnly:$PrepareOnly
