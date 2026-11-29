# Reproduce the deployed GenD-PE fine-tune without overwriting any checkpoint.
param(
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Store = 'D:\dfd-data\ens\store',
    [string]$GenDSource = "$env:USERPROFILE\dfd-work\GenD",
    [string]$Python = "$env:USERPROFILE\dfd-explain\DFD-FCG\.venv\Scripts\python.exe",
    [int]$Steps = 4000,
    [double]$LearningRate = 0.0001,
    [int]$BatchSize = 32,
    [int]$Workers = 3
)
$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath $Python)) { $Python = 'python' }
if (Test-Path -LiteralPath $Output) { throw 'Output already exists. Use a new directory; no checkpoints were changed.' }
foreach ($path in @((Join-Path $Store 'frames.npy'), (Join-Path $Store 'index.csv'), (Join-Path $GenDSource 'src'))) {
    if (!(Test-Path -LiteralPath $path)) { throw "Missing $path" }
}
$env:STORE = (Resolve-Path -LiteralPath $Store).Path
$env:GEND_SRC = (Resolve-Path -LiteralPath $GenDSource).Path
$env:BS = "$BatchSize"
$env:WORKERS = "$Workers"
$env:VAL_EVERY = '500'
$env:SELECTION_METRIC = 'auc'
$env:PYTHONIOENCODING = 'utf-8'
$env:TORCHDYNAMO_DISABLE = '1'
if (!$env:HF_HUB_CACHE -and (Test-Path 'D:\hf-cache')) { $env:HF_HUB_CACHE = 'D:\hf-cache' }
foreach ($key in @('INIT', 'PAIRS', 'VAL_LIMIT', 'VAL_EXCLUDE_SOURCES')) {
    [Environment]::SetEnvironmentVariable($key, $null, 'Process')
}
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
& $Python (Join-Path $repoRoot 'service\ens\train_gend.py') $Output $Steps $LearningRate pe
if ($LASTEXITCODE -ne 0) { throw 'Training failed; see the error above. Existing live weights were not changed.' }
