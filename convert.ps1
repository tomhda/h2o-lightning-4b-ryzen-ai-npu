# Rebuild Ryzen AI 1.9.0 parts: CPU k_quant export, NPU conversion and vision session creation.
param(
    [string]$Out,
    [string]$Config,
    [string]$Builder,
    [string]$EnginePython,
    [string]$RyzenPython,
    [string]$Deployment,
    [string]$ModelPath
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
if (-not $Config) {
    $Config = Join-Path $root 'configs\local.json'
    if (-not (Test-Path -LiteralPath $Config)) { $Config = Join-Path $root 'configs\example.json' }
}
$local = Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json
if (-not $EnginePython) { $EnginePython = $local.engine_python }
if (-not $RyzenPython) { $RyzenPython = $local.ryzen_python }
if (-not $Deployment) { $Deployment = $local.deployment }
if (-not $ModelPath) { $ModelPath = $local.model_path }
if (-not $EnginePython -or -not $RyzenPython -or -not $Deployment -or -not $ModelPath) {
    throw 'Run setup.ps1 first, or pass -EnginePython, -RyzenPython, -Deployment and -ModelPath.'
}
if (-not $Out) { $Out = Join-Path $root 'rebuild' }
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
if (Test-Path -LiteralPath $Out) { throw "$Out exists: choose a new -Out" }
New-Item -ItemType Directory $Out | Out-Null
$env:PYTHONUTF8 = '1'
$env:KMP_BLOCKTIME = '0'
function Step([string]$Name, [string[]]$Arguments) {
    $t = Get-Date
    Write-Host "== $Name"
    & $EnginePython -B @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE)" }
    Write-Host "== $Name done in $([math]::Round(((Get-Date) - $t).TotalMinutes, 1)) min"
}
$work = Join-Path $Out 'source\qwen3_5'
$export = Join-Path $work 'export'
$npu = Join-Path $work 'language-npu'
$vision = Join-Path $Out 'vision-npu'
$source = Join-Path $work 'vision.onnx'
New-Item -ItemType Directory -Force $work | Out-Null
Step 'vision source download' @((Join-Path $root 'tools\download.py'), '--config', $Config, '--vision-source', $source)
$exportArgs = @((Join-Path $root 'tools\convert\export_oga.py'), '--model', $ModelPath, '--out', $export)
if ($Builder) { $exportArgs += @('--builder', $Builder) }
$exportArgs += @('--int4-head', '--extra', 'include_hidden_states=true', 'int4_block_size=128', 'int4_algo_config=k_quant')
Step 'language model export' $exportArgs
Step 'NPU conversion of the language model' @((Join-Path $root 'tools\convert\language_convert.py'), '--python', $RyzenPython, '--deployment', $Deployment, '--input', $export, '--output', $npu)
Move-Item -LiteralPath $npu -Destination (Join-Path $Out 'language-npu')
Step 'NPU conversion of the vision encoder' @((Join-Path $root 'tools\convert\vision_convert.py'), '--python', $RyzenPython, '--input', $source, '--output', $vision, '--deployment', $Deployment)
# The language model's first NPU session, with relative paths: it writes the dd_metastate_* files later sessions read
# and removes the cache constants they replace.
& $RyzenPython -B (Join-Path $root 'tools\convert\language_cache.py') (Join-Path $Out 'language-npu') --deployment $Deployment
if ($LASTEXITCODE -ne 0) { throw 'The first language session failed' }
# This source tree was created by this invocation, beneath the checked absolute destination.
$sourceDir = [IO.Path]::GetFullPath((Join-Path $Out 'source'))
if (-not $sourceDir.StartsWith($Out.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Source path is outside -Out' }
Remove-Item -LiteralPath $sourceDir -Recurse -Force
Step 'runtime files' @((Join-Path $root 'tools\convert\trim_parts.py'), $Out)
Step 'machine-specific paths' @((Join-Path $root 'tools\check_paths.py'), $Out)
Step 'manifest' @((Join-Path $root 'tools\make_manifest.py'), $Out)
Write-Host "The rebuilt parts are in $Out. To serve them, pass this folder to setup.ps1 -PartsPath with -SkipDownloads."
