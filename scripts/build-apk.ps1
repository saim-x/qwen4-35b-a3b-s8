# Build and sign the native Android demo APK (Qwen4-S8-Demo.apk) using JDK 17 + Android SDK build-tools 34
param(
    [string]$JdkRoot = "",
    [string]$SdkRoot = "E:\qwen4-s8\android-sdk",
    [string]$OutApk  = "E:\qwen4-s8\dist-s8\Qwen4-S8-Demo.apk",
    [switch]$Install
)
$ErrorActionPreference = "Stop"

function Invoke-Native {
    param([string]$What, [scriptblock]$Cmd)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Cmd } finally { $ErrorActionPreference = $prev }
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}

if (-not $JdkRoot) {
    $d = Get-ChildItem "E:\qwen4-s8\tools" -Directory -Filter "jdk-17*" | Select-Object -First 1
    if (-not $d) { throw "JDK 17 not found under E:\qwen4-s8\tools" }
    $JdkRoot = $d.FullName
}
$env:JAVA_HOME = $JdkRoot
$javac   = Join-Path $JdkRoot "bin\javac.exe"
$keytool = Join-Path $JdkRoot "bin\keytool.exe"

$bt         = Join-Path $SdkRoot "build-tools\34.0.0"
$androidJar = Join-Path $SdkRoot "platforms\android-34\android.jar"
$aapt2      = Join-Path $bt "aapt2.exe"
$d8         = Join-Path $bt "d8.bat"
$zipalign   = Join-Path $bt "zipalign.exe"
$apksigner  = Join-Path $bt "apksigner.bat"

$repoRoot = Split-Path -Parent $PSScriptRoot
$appDir   = Join-Path $repoRoot "android-app"
$buildDir = "E:\qwen4-s8\build-apk"
$genDir   = Join-Path $buildDir "gen"
$objDir   = Join-Path $buildDir "obj"
$resZip   = Join-Path $buildDir "res.zip"
$baseApk  = Join-Path $buildDir "base.apk"
$alignApk = Join-Path $buildDir "aligned.apk"
$keystore = "E:\qwen4-s8\debug.keystore"

Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $buildDir
New-Item -ItemType Directory -Force -Path $genDir, $objDir, (Split-Path $OutApk) | Out-Null

if (-not (Test-Path $keystore)) {
    Invoke-Native "keytool" {
        & $keytool -genkeypair -v -keystore $keystore -storepass android -alias androiddebugkey -keypass android `
            -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Qwen4S8,O=Local,C=US"
    }
}

Write-Host "=== 1. Compiling Android resources (aapt2) ==="
Invoke-Native "aapt2 compile" {
    & $aapt2 compile --dir (Join-Path $appDir "res") -o $resZip
}
Invoke-Native "aapt2 link" {
    & $aapt2 link -o $baseApk -I $androidJar `
        --manifest (Join-Path $appDir "AndroidManifest.xml") `
        --java $genDir `
        -R $resZip --auto-add-overlay
}

Write-Host "=== 2. Compiling Java sources (javac) ==="
$javaFiles = @(Get-ChildItem -Recurse -Path (Join-Path $appDir "src"), $genDir -Filter "*.java" | ForEach-Object { $_.FullName })
Invoke-Native "javac" {
    & $javac -source 11 -target 11 -classpath $androidJar -d $objDir @javaFiles
}

Write-Host "=== 3. Converting bytecode to DEX (d8) ==="
$classFiles = @(Get-ChildItem -Recurse -Path $objDir -Filter "*.class" | ForEach-Object { $_.FullName })
Invoke-Native "d8" {
    & $d8 --min-api 26 --lib $androidJar --output $buildDir @classFiles
}

Write-Host "=== 4. Packaging, aligning, and signing APK ==="
Push-Location $buildDir
Invoke-Native "add classes.dex" {
    & 7z a -tzip $baseApk classes.dex | Out-Null
}
Pop-Location

Invoke-Native "zipalign" {
    & $zipalign -f -p 4 $baseApk $alignApk
}
Invoke-Native "apksigner" {
    & $apksigner sign --ks $keystore --ks-pass pass:android --key-pass pass:android --out $OutApk $alignApk
}

Get-Item $OutApk | Select-Object FullName, @{N='KB';E={[math]::Round($_.Length/1KB,1)}} | Format-Table -AutoSize

if ($Install) {
    Write-Host "=== 5. Installing APK on Galaxy S8 ==="
    adb wait-for-device
    adb install -r $OutApk
}
