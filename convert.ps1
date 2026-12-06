# Rebuilds the NPU parts from h2oai/h2o-lightning-4b and AMD's Qwen3.5-4B vision encoder with Ryzen AI Software 1.8.0,
# then compares them with the parts in configs/local.json.
#     powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -WithConvert -SkipDownloads    (once)
#     powershell -NoProfile -ExecutionPolicy Bypass -File .\convert.ps1 [-Out rebuild]
# Steps: the language model export (int4, blocks of 32), its NPU conversion, the two-way and residual outputs on both,
# the vision encoder's NPU conversion with its two fixes and its first NPU session, and manifest.json with the comparison.
param([string]$Out, [string]$Config)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
if (-not $Config) { $Config = Join-Path $root 'configs\local.json' }
if (-not $Out) { $Out = Join-Path $root 'rebuild' }
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$local = Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json
$py = $local.engine_python
$ryzenEnv = $local.ryzen_env
$builder = Join-Path $ryzenEnv 'Lib\site-packages\onnxruntime_genai\models'
& $py -c "import onnx, onnx_ir, onnxruntime" 2>$null
if ($LASTEXITCODE -ne 0) { throw 'The engine environment lacks onnx, onnx-ir or onnxruntime: run setup.ps1 -WithConvert' }
New-Item -ItemType Directory -Force $Out | Out-Null
$env:PYTHONUTF8 = '1'

function Step([string]$Name, [string[]]$Arguments) {
    $t = Get-Date
    Write-Host "== $Name"
    & $py -B @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE)" }
    Write-Host "== $Name done in $([math]::Round(((Get-Date) - $t).TotalMinutes, 1)) min"
}

$cpu = Join-Path $Out 'language-cpu'
$npu = Join-Path $Out 'language-npu'
$vision = Join-Path $Out 'vision-npu'
$source = Join-Path $Out 'source\vision.onnx'
New-Item -ItemType Directory -Force (Split-Path $source) | Out-Null
foreach ($d in @($cpu, $npu, $vision)) {
    if (Test-Path -LiteralPath $d) { throw "$d exists: remove it or choose another -Out" }
}
Step 'vision source download' @((Join-Path $root 'tools\download.py'), '--config', $Config, '--vision-source', $source)
Step 'language model export' @((Join-Path $root 'tools\convert\export_oga.py'), '--model', $local.model_path, '--out', $cpu, '--builder', $builder)
Step 'NPU conversion of the language model' @((Join-Path $root 'tools\convert\npu_convert.py'), '--env', $ryzenEnv, '--input', $cpu, '--output', $npu)
Step 'two-way reads (CPU int4)' @((Join-Path $root 'tools\convert\twoway_convert.py'), $cpu)
Step 'two-way reads (NPU)' @((Join-Path $root 'tools\convert\twoway_convert.py'), $npu)
Step 'NPU conversion of the vision encoder' @((Join-Path $root 'tools\convert\vision_convert.py'), '--env', $ryzenEnv, '--input', $source, '--output', $vision, '--deployment', $local.deployment)
Remove-Item -Recurse -Force (Split-Path $source)
# files the server does not read: the model builder's copies of the tokenizer and config, and the one-way models that
# twoway_convert.py keeps
foreach ($d in @($cpu, $npu)) {
    foreach ($f in @('model_oneway.onnx', 'config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')) {
        $p = Join-Path $d $f
        if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p }
    }
}
Step 'manifest and comparison' @((Join-Path $root 'tools\make_manifest.py'), $Out, '--compare', (Join-Path $local.parts_path 'manifest.json'))
Write-Host "The rebuilt parts are in $Out. To serve them, set parts_path in configs/local.json to this folder."
