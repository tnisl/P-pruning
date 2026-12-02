param(
    [Parameter(Mandatory=$true)][string]$KaggleUsername,
    [int]$Seed = 2024,
    [int]$MicroBatch = 2,
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$common = Join-Path $PSScriptRoot '../../gpt2_lm/submit.ps1'
& $common -KaggleUsername $KaggleUsername -Dataset wikitext2 -Stage baseline -Seed $Seed -MicroBatch $MicroBatch -PrepareOnly:$PrepareOnly
