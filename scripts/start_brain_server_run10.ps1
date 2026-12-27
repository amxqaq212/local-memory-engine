<#
.SYNOPSIS
Launch local Qwen3.5-4B-Q6_K llama-server with the v1.2 run10 F32 LoRA adapter (scale=1.0)
or roll back to the base model with -DisableLora.

.DESCRIPTION
Download `run10_lora_f32.gguf` (17.05 MB) from the GitHub v1.2.0 Release and verify its SHA-256:
  8e9e205a44a511d1b867c97b1704fb2ac5423780f1eea1d5a095af3a28797281

.EXAMPLE
.\scripts\start_brain_server_run10.ps1 `
    -ServerExe "C:\path\to\llama-server.exe" `
    -BaseModel "C:\models\Qwen3.5-4B-Q6_K.gguf" `
    -LoraFile  "C:\models\run10_lora_f32.gguf"

.EXAMPLE
.\scripts\start_brain_server_run10.ps1 `
    -ServerExe "C:\path\to\llama-server.exe" `
    -BaseModel "C:\models\Qwen3.5-4B-Q6_K.gguf" `
    -DisableLora
#>
param(
    [int]$Port = 18080,
    [int]$CtxSize = 4096,
    [int]$GpuLayers = 99,
    [string]$ServerExe = $(if ($env:LLAMA_SERVER_EXE) { $env:LLAMA_SERVER_EXE } else { "llama-server.exe" }),
    [Parameter(Mandatory = $true)]
    [string]$BaseModel,
    [string]$LoraFile = $env:LME_RUN10_LORA,
    [switch]$DisableLora,
    [switch]$SkipShaCheck
)

$ErrorActionPreference = "Stop"
$ExpectedLoraSha256 = "8e9e205a44a511d1b867c97b1704fb2ac5423780f1eea1d5a095af3a28797281"

if (-not (Test-Path $BaseModel)) { throw "Base model not found: $BaseModel" }

$argsList = @(
    "-m", $BaseModel,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--jinja",
    "-c", "$CtxSize",
    "-ngl", "$GpuLayers",
    "-np", "1",
    "-fa", "on",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--reasoning", "off",
    "--reasoning-budget", "0",
    "--reasoning-format", "deepseek"
)

if (-not $DisableLora) {
    if (-not $LoraFile -or -not (Test-Path $LoraFile)) {
        throw "LoRA GGUF not found: '$LoraFile'. Pass -LoraFile or download run10_lora_f32.gguf from GitHub Release v1.2.0."
    }
    if (-not $SkipShaCheck) {
        $actualSha = (Get-FileHash -Algorithm SHA256 -Path $LoraFile).Hash.ToLowerInvariant()
        if ($actualSha -ne $ExpectedLoraSha256) {
            throw "LoRA SHA-256 mismatch! Expected $ExpectedLoraSha256, got $actualSha"
        }
    }
    # IMPORTANT:
    # 1) llama.cpp applies alpha/r=2.0 internally from adapter metadata; runtime scale MUST stay 1.0 (default of --lora).
    # 2) Use --lora (not --lora-scaled) on Windows because --lora-scaled splits on ':' and breaks drive letters like C:\...
    $argsList += @("--lora", $LoraFile)
    Write-Host "[v1.2] Starting Qwen3.5-4B-Q6_K + run10_lora_f32.gguf (scale=1.0) on http://127.0.0.1:$Port"
} else {
    Write-Host "[Rollback] Starting base Qwen3.5-4B-Q6_K (LoRA disabled) on http://127.0.0.1:$Port"
}

& $ServerExe @argsList
exit $LASTEXITCODE
