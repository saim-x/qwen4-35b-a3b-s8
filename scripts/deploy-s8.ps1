# Strip and push Galaxy S8 API-28 ARMv8.0-A BigMoeOnEdge binaries + UI assets to /data/local/tmp/bmoe
param(
    [string]$Workspace = $(if ($env:BMOE_WORKSPACE) { $env:BMOE_WORKSPACE } else { Join-Path (Split-Path -Parent $PSScriptRoot) "workspace" }),
    [string]$BuildBin  = "",
    [string]$DistDir   = "",
    [string]$NdkDir    = $(if ($env:ANDROID_NDK_HOME) { $env:ANDROID_NDK_HOME } else { "" })
)
$ErrorActionPreference = "Stop"

if (-not $BuildBin) { $BuildBin = Join-Path $Workspace "build-s8-api28\bin" }
if (-not $DistDir)  { $DistDir  = Join-Path $Workspace "dist-s8" }
if (-not $NdkDir)   { $NdkDir   = Join-Path $Workspace "ndk\android-ndk-r27c" }

if (-not (Test-Path $BuildBin)) {
    throw "Built binaries directory not found: $BuildBin`nRun .\scripts\build-s8-engine.ps1 first or pass -BuildBin."
}

$strip = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe"
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
Copy-Item "$BuildBin\*" $DistDir -Force
if (Test-Path $strip) {
    Get-ChildItem $DistDir -File | ForEach-Object { & $strip --strip-unneeded $_.FullName 2>$null }
}

adb wait-for-device
adb shell "rm -rf /data/local/tmp/bmoe/ui /data/local/tmp/bmoe/libggml-opencl.so /data/local/tmp/bmoe/libOpenCL.so && mkdir -p /data/local/tmp/bmoe /data/local/tmp/bmoe/ui /data/local/tmp/bmoe/ui/fonts /data/local/tmp/models"
Get-ChildItem $DistDir -File | Where-Object { $_.Extension -ne ".apk" -and $_.Extension -ne ".idsig" } | ForEach-Object {
    adb push $_.FullName "/data/local/tmp/bmoe/$($_.Name)"
    if ($LASTEXITCODE -ne 0) { throw "Failed to push $($_.Name)" }
}
$uiRoot = Join-Path (Split-Path -Parent $PSScriptRoot) "ui"
if (Test-Path $uiRoot) {
    Get-ChildItem $uiRoot -File | ForEach-Object {
        adb push $_.FullName "/data/local/tmp/bmoe/ui/$($_.Name)"
        if ($LASTEXITCODE -ne 0) { throw "Failed to push UI file $($_.Name)" }
    }
    $fontsDir = Join-Path $uiRoot "fonts"
    if (Test-Path $fontsDir) {
        Get-ChildItem $fontsDir -File | ForEach-Object {
            adb push $_.FullName "/data/local/tmp/bmoe/ui/fonts/$($_.Name)"
            if ($LASTEXITCODE -ne 0) { throw "Failed to push font $($_.Name)" }
        }
    }
}
adb shell "chmod 755 /data/local/tmp/bmoe/bmoe-cli /data/local/tmp/bmoe/bmoe-server /data/local/tmp/bmoe/bmoe-iobench /data/local/tmp/bmoe/bmoe-membench"
adb shell "LD_LIBRARY_PATH=/data/local/tmp/bmoe:/vendor/lib64 /data/local/tmp/bmoe/bmoe-cli --version"
