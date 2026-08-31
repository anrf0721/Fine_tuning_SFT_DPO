$ErrorActionPreference = "Stop"

$repositoryRoot = Split-Path -Parent $PSScriptRoot
$configPath = Join-Path $repositoryRoot "configs\sft_lora_local_3060.yaml"
$outputDir = Join-Path $repositoryRoot "finetuned\sft_local_3060"

Set-Location -LiteralPath $repositoryRoot

Write-Host "Checking the active Python environment..."

$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($null -eq $pythonCommand) {
    throw "Python was not found on PATH. Activate the training virtual environment before running this script."
}

$pythonPath = $pythonCommand.Source
Write-Host "Using Python: $pythonPath"

$pythonVersion = & $pythonPath --version 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Unable to execute Python from: $pythonPath"
}

Write-Host "Python version: $pythonVersion"

$llamaFactoryCli = Get-Command llamafactory-cli -ErrorAction SilentlyContinue
$useModuleFallback = $false

if ($null -eq $llamaFactoryCli) {
    Write-Host "llamafactory-cli was not found on PATH. Checking the active Python environment for the llamafactory package..."

    $previousErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $pythonPath -c "import llamafactory" 2>$null
        $packageImportExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }

    if ($packageImportExitCode -ne 0) {
        throw @"
LLaMA-Factory is not available in the active Python environment.

The script is using:
    $pythonPath

Activate the environment where LLaMA-Factory is installed, or install it into this
environment. For example:

    python -m pip install llamafactory

Then verify the installation with:

    llamafactory-cli version
"@
    }

    $useModuleFallback = $true
    Write-Host "Found the llamafactory package. Using: python -m llamafactory.cli"
}
else {
    Write-Host "Found llamafactory-cli at: $($llamaFactoryCli.Source)"
}

Write-Host ""
Write-Host "Checking NVIDIA GPU and VRAM information..."

$nvidiaSmiCommand = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($null -eq $nvidiaSmiCommand) {
    throw "nvidia-smi was not found. Install the NVIDIA driver or ensure nvidia-smi is available on PATH."
}

& $nvidiaSmiCommand.Source
if ($LASTEXITCODE -ne 0) {
    throw "nvidia-smi failed with exit code $LASTEXITCODE."
}

Write-Host ""
Write-Host "Detected GPU memory:"
& $nvidiaSmiCommand.Source "--query-gpu=name,memory.total" "--format=csv,noheader,nounits"
if ($LASTEXITCODE -ne 0) {
    throw "Unable to query GPU memory with nvidia-smi."
}

if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    throw "Training configuration was not found: $configPath"
}

Write-Host ""
Write-Host "Starting local SFT smoke training..."

if ($useModuleFallback) {
    & $pythonPath -m llamafactory.cli train $configPath
}
else {
    & $llamaFactoryCli.Source train $configPath
}

$trainingExitCode = $LASTEXITCODE

if ($trainingExitCode -ne 0) {
    throw "Training failed with exit code $trainingExitCode."
}

$adapterModelPath = Join-Path $outputDir "adapter_model.safetensors"
$adapterConfigPath = Join-Path $outputDir "adapter_config.json"

$missingArtifacts = @()

if (-not (Test-Path -LiteralPath $adapterModelPath -PathType Leaf)) {
    $missingArtifacts += $adapterModelPath
}

if (-not (Test-Path -LiteralPath $adapterConfigPath -PathType Leaf)) {
    $missingArtifacts += $adapterConfigPath
}

if ($missingArtifacts.Count -gt 0) {
    Write-Error "Training completed, but the expected LoRA adapter artifacts were not generated:"
    $missingArtifacts | ForEach-Object {
        Write-Error "  $_"
    }
    exit 1
}

Write-Host ""
Write-Host "Local SFT smoke training completed successfully."
Write-Host "Generated artifacts:"
Write-Host "  $adapterModelPath"
Write-Host "  $adapterConfigPath"
