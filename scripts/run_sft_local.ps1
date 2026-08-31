$ErrorActionPreference = "Stop"

$configPath = "configs/sft_lora_local_3060.yaml"
$outputDir = "finetuned/sft_local_3060"

Write-Host "Checking llamafactory-cli in the active PowerShell environment..."

$llamaFactoryCommand = Get-Command llamafactory-cli -ErrorAction SilentlyContinue
if ($null -eq $llamaFactoryCommand) {
    throw "llamafactory-cli was not found. Activate the correct Python virtual environment before running this script."
}

Write-Host "Found llamafactory-cli at: $($llamaFactoryCommand.Source)"

Write-Host ""
Write-Host "Checking NVIDIA GPU and VRAM information..."

$nvidiaSmiCommand = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($null -eq $nvidiaSmiCommand) {
    throw "nvidia-smi was not found. Install the NVIDIA driver or ensure nvidia-smi is available on PATH."
}

& nvidia-smi
if ($LASTEXITCODE -ne 0) {
    throw "nvidia-smi failed with exit code $LASTEXITCODE."
}

Write-Host ""
Write-Host "Detected GPU memory:"
& nvidia-smi "--query-gpu=name,memory.total" "--format=csv,noheader,nounits"
if ($LASTEXITCODE -ne 0) {
    throw "Unable to query GPU memory with nvidia-smi."
}

if (-not (Test-Path -LiteralPath $configPath)) {
    throw "Training configuration was not found: $configPath"
}

Write-Host ""
Write-Host "Starting local SFT smoke training..."
& llamafactory-cli train $configPath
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
    $missingArtifacts | ForEach-Object { Write-Error "  $_" }
    exit 1
}

Write-Host ""
Write-Host "Local SFT smoke training completed successfully."
Write-Host "Generated artifacts:"
Write-Host "  $adapterModelPath"
Write-Host "  $adapterConfigPath"
