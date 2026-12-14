# Resumable multi-connection download of Qwen4-35B-A3B GGUF splits to E:\qwen4-s8\models
param(
    [ValidateSet("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS")]
    [string]$Quant = "UD-IQ1_S",
    [string]$OutRoot = "E:\qwen4-s8\models"
)
$ErrorActionPreference = "Stop"

$outDir = Join-Path $OutRoot $Quant
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$baseUrl = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/$Quant"
$files = @(
    "Qwen4-35B-A3B-$Quant-00001-of-00002.gguf",
    "Qwen4-35B-A3B-$Quant-00002-of-00002.gguf"
)

foreach ($f in $files) {
    Write-Host "=== Downloading $f ==="
    & aria2c -c -x 16 -s 16 -k 8M --file-allocation=none `
        --max-tries=0 --retry-wait=5 `
        --console-log-level=notice --summary-interval=30 `
        -d $outDir -o $f "$baseUrl/${f}?download=true"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $f (exit $LASTEXITCODE)" }
}

Write-Host "=== DOWNLOAD COMPLETE ==="
Get-ChildItem $outDir -Filter "*.gguf" | Select-Object Name, @{N='GB';E={[math]::Round($_.Length/1GB,2)}} | Format-Table -AutoSize
