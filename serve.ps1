# H2O-Lightning-4B on the AMD Ryzen AI NPU: the engine (src/engine_server.py, in place of `vllm serve`) and the official
# shim (h2o_lightning_shim.py with serve_config.json, unmodified), started in the order of the model's serve.sh.
#     powershell -NoProfile -ExecutionPolicy Bypass -File .\serve.ps1
# Then POST decisions to http://127.0.0.1:$PORT/v1/systemone (default 8741). Ctrl-C stops the engine, its worker and
# the shim.
#
# Paths come from configs/local.json (setup.ps1 writes it; -Config selects another file). Settings, as environment
# variables like serve.sh's:
#   READING      two-way (default) or one-way (SHIM_ATTENTION_MODE=causal, no residual capture)
#   PORT         the shim (8741)          ENGINE_PORT  the engine (8000)
#   MAX_IMAGES   images per request, 1 to 16 (default from serve_config.json, 8)
#   AFFINITY     a hexadecimal CPU mask for the engine and its worker, e.g. 3333 for the four Zen 5 cores of a
#                Ryzen AI 7 PRO 350
param([string]$Config)
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$env:PYTHONUTF8 = '1'     # the official scripts open their JSON files without an encoding (cp932 on a Japanese Windows)

function Stop-Start([string]$Message) { [Console]::Error.WriteLine($Message); exit 1 }
function Setting([string]$Name, [string]$Default) {
    $v = [Environment]::GetEnvironmentVariable($Name)
    if ([string]::IsNullOrWhiteSpace($v)) { return $Default }
    return $v.Trim()
}

if (-not $Config) { $Config = Join-Path $Here 'configs\local.json' }
if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) { Stop-Start "$Config not found: run setup.ps1 first" }
$local = Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json
$Model = $local.model_path
$Parts = $local.parts_path
$EnginePy = $local.engine_python
$RyzenPy = $local.ryzen_python
$Deployment = $local.deployment
$NpuModel = Join-Path $Parts 'language-npu'
$CpuModel = Join-Path $Parts 'language-cpu'
$VisionModel = Join-Path $Parts 'vision-npu\replaced.onnx'
foreach ($p in @($Model, $NpuModel, $CpuModel, $Deployment)) {
    if (-not (Test-Path -LiteralPath $p -PathType Container)) { Stop-Start "not found: $p (run setup.ps1)" }
}
foreach ($p in @($VisionModel, $EnginePy, $RyzenPy)) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { Stop-Start "not found: $p (run setup.ps1)" }
}

$Port = [int](Setting 'PORT' '8741')
$EnginePort = [int](Setting 'ENGINE_PORT' '8000')
$Affinity = Setting 'AFFINITY' ''
$Reading = Setting 'READING' 'two-way'
if ($Reading -ne 'two-way' -and $Reading -ne 'one-way') { Stop-Start 'READING must be two-way or one-way' }
$Read2 = $Reading -eq 'two-way'

# the official folder's pinned files, as serve.sh checks them (engine/*.SHA256: "<sha256>  <path>")
function Test-Sums([string]$SumsFile) {
    foreach ($line in Get-Content -LiteralPath (Join-Path $Model $SumsFile)) {
        if ($line -notmatch '^([0-9a-f]{64})\s+\*?(.+)$') { continue }
        $file = Join-Path $Model $Matches[2]
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { return $false }
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLower() -ne $Matches[1]) { return $false }
    }
    return $true
}
if (-not (Test-Sums 'engine\tokenizer.SHA256')) {
    Stop-Start 'tokenizer/ is missing or does not match engine/tokenizer.SHA256: run setup.ps1 again'
}
$ServeConfig = Join-Path $Model 'serve_config.json'
$Shim = Join-Path $Model 'h2o_lightning_shim.py'
$CalheadNamed = (Get-Content -LiteralPath $ServeConfig -Raw) -match '"calhead_4b_yfr.json"'
$Calhead = Test-Path -LiteralPath (Join-Path $Model 'calhead_4b_yfr.npz')
if ($CalheadNamed -and -not $Calhead) {
    Stop-Start 'serve_config.json names the residual calibration head but calhead_4b_yfr.npz (its weights) is missing: run setup.ps1 again'
}
if ($Read2 -and $Calhead -and -not (Test-Sums 'engine\calhead_weights.SHA256')) {
    Stop-Start 'calhead_4b_yfr.npz does not match engine/calhead_weights.SHA256: run setup.ps1 again'
}

# images per request: the shim works the number out once, before anything starts (serve.sh's first question)
$MaxImages = (& $EnginePy $Shim --config $ServeConfig --print-max-images 2>&1 | Select-Object -Last 1).ToString().Trim()
if ($LASTEXITCODE -ne 0 -or $MaxImages -notmatch '^\d+$') { Stop-Start "REFUSE: could not work out the number of images per request (MAX_IMAGES): $MaxImages" }
$env:MAX_IMAGES = $MaxImages
$env:SHIM_MAX_IMAGES = $MaxImages

# the reading: two-way with the residual capture for the calibration head; one-way as serve.sh's READING=one-way
foreach ($k in @('SHIM_RESIDUAL_ROUTER', 'SHIM_RESIDUAL_ALWAYS', 'LIGHTNING_REASON_URL', 'LIGHTNING_REASON_MODEL', 'SHIM_READING_FALLBACK')) {
    Remove-Item "Env:$k" -ErrorAction SilentlyContinue
}
$Residual = $false
if ($Read2) {
    $mode = ([string]$env:SHIM_ATTENTION_MODE).Trim().ToLower()
    if ($mode -eq 'causal' -or $mode -eq 'one-way') { Stop-Start "SHIM_ATTENTION_MODE=$($env:SHIM_ATTENTION_MODE): use READING=one-way for the one-way reading; unset SHIM_ATTENTION_MODE" }
    $Residual = $Calhead
} else {
    $env:SHIM_ATTENTION_MODE = 'causal'
    if ($Calhead) { Write-Host 'calibration head: this start reads one-way (no residual capture): every answer keeps the per-type temperatures' }
}
if (Test-Path -LiteralPath (Join-Path $Model 'router_head.npz')) {
    Write-Host 'adaptive reasoning: off (it thinks in free text, which this engine does not generate)'
}

$Logs = Join-Path $Here 'logs'
New-Item -ItemType Directory -Force $Logs | Out-Null
$Procs = @()
function Stop-All {
    foreach ($p in $script:Procs) {
        if ($p -and -not $p.HasExited) { & taskkill.exe /PID $p.Id /T /F 2>&1 | Out-Null }   # /T: the worker is the engine's child
    }
}
function Wait-Health([string]$Url, [int]$TimeoutSec) {
    while ($true) {
        foreach ($p in $script:Procs) { if ($p.HasExited) { return $false } }
        try {
            $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec $TimeoutSec $Url
            if ($r.StatusCode -eq 200) { return $true }
        } catch { }
        Start-Sleep -Seconds 3
    }
}
function Post-Json([string]$Body) {
    Invoke-RestMethod -Method Post -TimeoutSec 900 -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($Body)) "http://127.0.0.1:$Port/v1/systemone" | Out-Null
}

try {
    $engineArgs = @("`"$Here\src\engine_server.py`"", '--engine', 'npu', '--model', "`"$Model`"", '--lm-model', "`"$NpuModel`"",
        '--vision-model', "`"$VisionModel`"", '--cpu-model', "`"$CpuModel`"", '--ryzen-python', "`"$RyzenPy`"",
        '--deployment', "`"$Deployment`"", '--port', $EnginePort, '--worker-log', "`"$Logs\worker.log`"")
    if ($Residual) { $engineArgs += '--residual' }
    $engine = Start-Process -FilePath $EnginePy -ArgumentList $engineArgs -NoNewWindow -PassThru
    $Procs += $engine
    if ($Affinity) { $engine.ProcessorAffinity = [IntPtr][Convert]::ToInt64($Affinity, 16) }   # the worker inherits it
    if (-not (Wait-Health "http://127.0.0.1:$EnginePort/health" 5)) { Stop-Start "the engine exited (see its lines above and $Logs\worker.log)" }
    & $EnginePy (Join-Path $Model 'tokenizer_check.py') (Join-Path $Model 'tokenizer_contract.json') "http://127.0.0.1:$EnginePort" 'h2oai/h2o-lightning-4b'
    if ($LASTEXITCODE -ne 0) { Stop-Start "the engine's tokenizer does not give the contract's token ids (tokenizer_contract.json): refusing to serve" }

    # the shim, unmodified, as serve.sh starts it (its numpy on one BLAS thread)
    $env:OPENBLAS_NUM_THREADS = '1'; $env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'
    $shimArgs = @("`"$Shim`"", '--config', "`"$ServeConfig`"", '--vllm', "http://127.0.0.1:$EnginePort", '--port', $Port)
    $shim = Start-Process -FilePath $EnginePy -ArgumentList $shimArgs -NoNewWindow -PassThru
    $Procs += $shim
    if (-not (Wait-Health "http://127.0.0.1:$Port/health" 30)) { Stop-Start 'a server exited (see its lines above)' }

    # warm-up through the shim, as serve.sh: a failed text warm-up stops the start, a failed image warm-up is a warning
    try {
        Post-Json '{"state": {"ticket": "warm-up"}, "questions": {"c": {"type": "choice", "instructions": "Which team?", "criteria": {"a": "billing", "b": "support", "c": "sales"}}, "n": {"type": "noul", "instructions": "Is it urgent?", "criteria": {"true": "yes", "false": "no"}}, "s": {"type": "score", "instructions": "How urgent?", "criteria": ["low", "medium", "high"]}}}'
    } catch { Stop-Start "the warm-up request failed (see the shim's lines above): $_" }
    try {
        Post-Json '{"state": {"images": ["data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAT0lEQVR42u3PQQ0AAAgEILV/sItlCh9u0IBOUp9NPScgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBwbwFY4wLYRBP0hgAAAABJRU5ErkJggg=="], "note": "warm-up"}, "questions": {"d": {"type": "noul", "instructions": "Is this a warm-up?", "criteria": {"true": "yes", "false": "no"}}}}'
    } catch { Write-Host "warning: the image warm-up request failed; serving anyway: $_" }
    $tag = if ($Read2) { 'two-way attention' } else { 'ONE-WAY reading' }
    Write-Host "H2O-Lightning-4B ready on http://127.0.0.1:$Port/v1/systemone ($tag, Ryzen AI NPU, prompts up to 4096 tokens)"
    while ($true) {
        foreach ($p in $Procs) { if ($p.HasExited) { Stop-Start 'a server exited (see its lines above)' } }
        Start-Sleep -Seconds 2
    }
} finally {
    Stop-All
}
