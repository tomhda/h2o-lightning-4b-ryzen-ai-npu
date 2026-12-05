# Sets up H2O-Lightning-4B on the AMD Ryzen AI NPU and writes configs/local.json for serve.ps1 and convert.ps1.
#     powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
# 1. Finds the ryzen-ai-1.8.0 conda environment and Ryzen AI's deployment folder (both from the Ryzen AI Software
#    1.8.0 installer). The NPU worker runs in that environment as it is; nothing is installed into it.
# 2. Creates the engine environment (h2o-npu-engine): Python 3.12.16, PyTorch 2.15.0 and torchvision 0.29.2 for the CPU,
#    environments/engine.txt (and environments/convert.txt with -WithConvert).
# 3. Downloads h2oai/h2o-lightning-4b and the NPU parts at the revisions in configs/example.json and checks them.
#    -SkipParts checks the parts already in -PartsPath without downloading them; -SkipDownloads checks both.
param(
    [string]$EngineEnv = 'h2o-npu-engine',
    [string]$RyzenEnv = 'ryzen-ai-1.8.0',
    [string]$RyzenPath = (Join-Path $env:ProgramFiles 'RyzenAI\1.8.0'),
    [string]$ModelPath,
    [string]$PartsPath,
    [string]$HfRevision,
    [switch]$SkipDownloads,
    [switch]$SkipParts,
    [switch]$WithConvert
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$example = Get-Content -LiteralPath (Join-Path $root 'configs\example.json') -Raw | ConvertFrom-Json
if (-not $HfRevision) { $HfRevision = $example.parts_revision }
if (-not $ModelPath) { $ModelPath = Join-Path $root 'models\h2o-lightning-4b' }
if (-not $PartsPath) { $PartsPath = Join-Path $root 'parts' }
$ModelPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ModelPath)
$PartsPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PartsPath)
if (-not $SkipDownloads -and -not $SkipParts -and $HfRevision -cnotmatch '^[0-9a-f]{40}$') {
    [Console]::Error.WriteLine('The parts revision is not pinned in configs/example.json. Set parts_revision to a full commit hash or pass -HfRevision.')
    exit 2
}

$conda = (Get-Command conda.exe -ErrorAction SilentlyContinue).Source
if (-not $conda) {
    $conda = @(
        (Join-Path $env:USERPROFILE 'miniforge3\Scripts\conda.exe'),
        (Join-Path $env:USERPROFILE 'miniconda3\Scripts\conda.exe'),
        (Join-Path $env:ProgramData 'miniforge3\Scripts\conda.exe'),
        (Join-Path $env:ProgramData 'miniconda3\Scripts\conda.exe')
    ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $conda) { throw 'conda.exe was not found. Open a conda PowerShell prompt or add conda to PATH.' }
$condaRoot = Split-Path (Split-Path $conda)
$envFolders = @((Join-Path $condaRoot 'envs'), (Join-Path $env:USERPROFILE '.conda\envs'))
if ($env:CONDA_ENVS_PATH) { $envFolders += $env:CONDA_ENVS_PATH -split [IO.Path]::PathSeparator }
$envRegistry = Join-Path $env:USERPROFILE '.conda\environments.txt'

function Find-EnvPython([string]$Name) {
    if ($Name -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$') { throw "Invalid conda environment name: $Name" }
    $paths = @($envFolders | ForEach-Object { Join-Path $_ $Name })
    if (Test-Path -LiteralPath $envRegistry) {
        $paths += @(Get-Content -LiteralPath $envRegistry | Where-Object { $_ -and (Split-Path $_ -Leaf) -eq $Name })
    }
    foreach ($path in $paths) {
        $python = Join-Path $path 'python.exe'
        if (Test-Path -LiteralPath $python -PathType Leaf) { return $python }
    }
}
function Invoke-Python([string]$Python, [string[]]$Arguments) {
    $prefix = Split-Path $Python
    $original = $env:Path
    $oldUtf8 = $env:PYTHONUTF8
    try {
        $env:Path = "$prefix;$prefix\Library\bin;$prefix\Scripts;$original"
        $env:PYTHONUTF8 = '1'
        & $Python -B @Arguments
        if ($LASTEXITCODE -ne 0) { throw "python $($Arguments -join ' ') exited with $LASTEXITCODE" }
    } finally {
        $env:PYTHONUTF8 = $oldUtf8
        $env:Path = $original
    }
}

# 1. Ryzen AI
$ryzenPython = Find-EnvPython $RyzenEnv
if (-not $ryzenPython) { throw "The conda environment $RyzenEnv was not found. Install Ryzen AI Software 1.8.0 (it creates $RyzenEnv) or pass -RyzenEnv." }
$deployment = Join-Path $RyzenPath 'deployment'
if (-not (Test-Path -LiteralPath (Join-Path $deployment 'onnxruntime_providers_ryzenai.dll') -PathType Leaf)) {
    throw "onnxruntime_providers_ryzenai.dll was not found in $deployment. Pass -RyzenPath with the Ryzen AI Software 1.8.0 folder."
}
$ortVersion = & $ryzenPython -c "import onnxruntime; print(onnxruntime.__version__)"
Write-Host "Ryzen AI: $ryzenPython (onnxruntime $ortVersion), $deployment"

# 2. the engine environment
$enginePython = Find-EnvPython $EngineEnv
if (-not $enginePython) {
    $started = Get-Date
    & $conda create --name $EngineEnv --yes python=3.12.16 pip
    if ($LASTEXITCODE -ne 0) { throw "conda create $EngineEnv failed" }
    $enginePython = Find-EnvPython $EngineEnv
    Invoke-Python $enginePython @('-m', 'pip', 'install', 'torch==2.15.0', 'torchvision==0.29.2', '--index-url', 'https://download.pytorch.org/whl/cpu')
    Invoke-Python $enginePython @('-m', 'pip', 'install', '-r', (Join-Path $root 'environments\engine.txt'))
    Write-Host "Created $EngineEnv in $([math]::Round(((Get-Date) - $started).TotalSeconds)) s"
} else {
    Write-Host "Using the existing engine environment $EngineEnv"
}
if ($WithConvert) { Invoke-Python $enginePython @('-m', 'pip', 'install', '-r', (Join-Path $root 'environments\convert.txt')) }
Invoke-Python $enginePython @('-m', 'pip', 'check')

# 3. the model and the parts
$local = [ordered]@{
    engine_python = $enginePython
    ryzen_python = $ryzenPython
    ryzen_env = (Split-Path $ryzenPython)
    deployment = $deployment
    model_path = $ModelPath
    parts_path = $PartsPath
    model_repo = $example.model_repo
    model_revision = $example.model_revision
    parts_repo = $example.parts_repo
    parts_revision = $HfRevision
    vision_source_repo = $example.vision_source_repo
    vision_source_revision = $example.vision_source_revision
    vision_source_file = $example.vision_source_file
    vision_source_sha256 = $example.vision_source_sha256
}
$config = Join-Path $root 'configs\local.json'
$pending = Join-Path $root 'configs\local.pending.json'
[IO.File]::WriteAllText($pending, ($local | ConvertTo-Json), (New-Object Text.UTF8Encoding $false))
try {
    $options = @((Join-Path $root 'tools\download.py'), '--config', $pending)
    if ($SkipDownloads) {
        Invoke-Python $enginePython ($options + '--check-only')
    } elseif ($SkipParts) {
        Invoke-Python $enginePython ($options + '--skip-parts')
        Invoke-Python $enginePython ($options + @('--skip-model', '--check-only'))
    } else {
        Invoke-Python $enginePython $options
    }
    Move-Item -LiteralPath $pending -Destination $config -Force
} finally {
    if (Test-Path -LiteralPath $pending) { Remove-Item -LiteralPath $pending }
}
Write-Host "Wrote $config. Start the server with: powershell -NoProfile -ExecutionPolicy Bypass -File .\serve.ps1"
