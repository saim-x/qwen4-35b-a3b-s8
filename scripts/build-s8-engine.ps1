# Cross-compile BigMoeOnEdge v3 (bmoe-cli, bmoe-server, bmoe-iobench, bmoe-membench) for Galaxy S8 (SM-G950F)
# Target: arm64-v8a, Android 9 (API 28), pure ARMv8.0-A (Exynos 8895 has no dotprod/fp16/i8mm)
# Includes runtime-loaded Mali-G71 OpenCL (arm_dot_acc) accelerator with zero external GPU build dependencies.
param(
    [string]$SrcDir   = "E:\qwen4-s8\src\BigMoeOnEdge",
    [string]$BuildDir = "E:\qwen4-s8\build-s8-api28",
    [string]$NdkDir   = "E:\qwen4-s8\ndk\android-ndk-r27c",
    [switch]$SkipPatches
)
$ErrorActionPreference = "Stop"

function Invoke-Native {
    param([string]$What, [scriptblock]$Cmd)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Cmd } finally { $ErrorActionPreference = $prev }
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}

function Ensure-PatchApplied {
    param([string]$RepoDir, [string]$PatchFile, [string]$Label)
    if (-not (Test-Path $PatchFile)) { return }
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        git -C $RepoDir apply --check --reverse $PatchFile 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Patch already applied ($Label): $(Split-Path -Leaf $PatchFile)"
            return
        }
        git -C $RepoDir apply --check $PatchFile 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "Patch does not apply cleanly to $RepoDir : $PatchFile"
        }
        git -C $RepoDir apply $PatchFile
        if ($LASTEXITCODE -ne 0) { throw "git apply failed for $PatchFile" }
        Write-Host "Applied v3 patch ($Label): $(Split-Path -Leaf $PatchFile)"
    } finally {
        $ErrorActionPreference = $prev
    }
}

if (-not (Test-Path $NdkDir)) {
    throw "NDK directory not found: $NdkDir"
}

if (-not $SkipPatches) {
    $patchDir = Join-Path (Split-Path -Parent $PSScriptRoot) "patches"
    Ensure-PatchApplied -RepoDir $SrcDir -PatchFile (Join-Path $patchDir "01-bmoe-s8-v3.patch") -Label "BigMoeOnEdge"
    Ensure-PatchApplied -RepoDir (Join-Path $SrcDir "third_party\llama.cpp") -PatchFile (Join-Path $patchDir "02-llama-s8-v3.patch") -Label "llama.cpp"
}

$toolchain = Join-Path $NdkDir "build\cmake\android.toolchain.cmake"
Write-Host "Using NDK toolchain: $toolchain"

Invoke-Native "cmake configure" {
    cmake -S $SrcDir -B $BuildDir `
        -G "Ninja" `
        -DCMAKE_TOOLCHAIN_FILE="$toolchain" `
        -DANDROID_ABI="arm64-v8a" `
        -DANDROID_PLATFORM="android-28" `
        -DANDROID_STL="c++_shared" `
        -DCMAKE_BUILD_TYPE="Release" `
        -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -mtune=cortex-a72 -fno-stack-protector -fno-math-errno -fno-trapping-math" `
        -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mtune=cortex-a72 -fno-stack-protector -fno-math-errno -fno-trapping-math" `
        -DGGML_LTO=ON `
        -DBMOE_BACKEND_MODULES=OFF `
        -DBMOE_BUILD_CLI=ON `
        -DBMOE_BUILD_TOOLS=ON `
        -DBMOE_BUILD_SERVER=ON `
        -DBMOE_BUILD_DESKTOP=OFF `
        -DBMOE_BUILD_TESTS=OFF `
        -DGGML_NATIVE=OFF `
        -DGGML_CPU_ARM_ARCH="armv8-a" `
        -DGGML_OPENCL=OFF `
        -DGGML_OPENMP=OFF `
        -DGGML_VULKAN=OFF `
        -DLLAMA_CURL=OFF `
        -DLLAMA_BUILD_MTMD=OFF
}

Invoke-Native "cmake build" {
    cmake --build $BuildDir --target bmoe-cli bmoe-server bmoe-iobench bmoe-membench -j
}

$stl = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\lib\aarch64-linux-android\libc++_shared.so"
if (Test-Path $stl) {
    Copy-Item $stl (Join-Path $BuildDir "bin\libc++_shared.so") -Force
}

Write-Host "=== BUILT BINARIES ==="
Get-ChildItem (Join-Path $BuildDir "bin") | Select-Object Name, @{N='MB';E={[math]::Round($_.Length/1MB,2)}} | Format-Table -AutoSize
