[CmdletBinding()]
param(
    [ValidatePattern('^\d+\.\d+\.\d+(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$')]
    [string]$Version,
    [string]$VulkanSdk = $env:VULKAN_SDK,
    [string]$Blender = "$env:ProgramFiles\Blender Foundation\Blender 4.5\blender.exe",
    [string]$Blender52 = "$env:ProgramFiles\Blender Foundation\Blender 5.2\blender.exe",
    [switch]$BuildOnly
)

$ErrorActionPreference = "Stop"
$oldSDK = $env:VULKAN_SDK
Push-Location (Split-Path $PSScriptRoot)
try {
    foreach ($name in "cmake","ninja","ctest","python","git") {
        Get-Command $name -ErrorAction Stop | Out-Null
    }
    if (!$Version) {
        $Version = python -c "from blender.granularity.version import VERSION; print(VERSION)"
    }
    if (!$Version -or $Version -cnotmatch '^\d+\.\d+\.\d+(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$') { throw "Invalid version" }
    if (!$BuildOnly -and (Test-Path -LiteralPath "dist\$Version")) {
        throw "dist\$Version already exists. Move the previous artifacts or choose another version."
    }
    $finder = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = & $finder -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { throw "Install Visual Studio 2022 Desktop development with C++ and the Windows SDK." }
    if (!$VulkanSdk) {
        $VulkanSdk = Get-PSDrive -PSProvider FileSystem | ForEach-Object {
            Get-ChildItem -Path (Join-Path $_.Root "VulkanSDK\*\Bin\glslc.exe") -File -ErrorAction SilentlyContinue
        } | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | ForEach-Object { $_.Directory.Parent.FullName }
    }
    if (!$VulkanSdk -or !(Test-Path "$VulkanSdk\Bin\glslc.exe")) { throw "Supply -VulkanSdk with a Vulkan SDK including glslc." }
    $env:VULKAN_SDK = $VulkanSdk
    if (!(Test-Path "$env:CUDA_PATH_V13_2\bin\nvcc.exe")) { throw "Install CUDA Toolkit 13.2." }
    if (!$BuildOnly) {
        if (!(Test-Path -LiteralPath $Blender)) { throw "Supply Blender 4.5 LTS using -Blender." }
        $info = & $Blender --version
        if ($LASTEXITCODE -or $info[0] -notmatch '^Blender 4\.5\.') { throw "Build sample projects with Blender 4.5 LTS." }
    }
    python -c "import sys,numpy; assert sys.version_info >= (3,10) and __debug__"
    if ($LASTEXITCODE) { throw "Use Python 3.10+ with NumPy and assertions enabled." }
    $submodules = git submodule status
    if ($LASTEXITCODE -or ($submodules -match '^[+U-]')) { throw "Run git submodule update --init --recursive." }
    $build = "build\release-" + [guid]::NewGuid().ToString('N').Substring(0,10)
    Write-Host "Clean build at $build"
    python scripts/source_bundle.py $build $Version
    if ($LASTEXITCODE) { throw "Source preparation failed." }
    Push-Location "$build\source"
    try {
        & ".\scripts\native.bat" $vs ".." $Version
        if ($LASTEXITCODE) { throw "Native build failed." }
    } finally {
        Pop-Location
    }
    $notice = Get-Content -LiteralPath "$build\source\LICENSING.md" -Encoding UTF8 |
        Where-Object { $_.StartsWith('Copyright (c) ') } | Select-Object -First 1
    foreach ($exe in "sand-sim.exe", "sand-bake.exe") {
        $binary = Get-Item -LiteralPath "$build\bin\$exe"
        if (!$notice -or $binary.VersionInfo.LegalCopyright -cne $notice) {
            throw "Missing or incorrect copyright notice in $exe"
        }
    }
    $options = @()
    if ($BuildOnly) { $options += "--build-only" }
    python scripts/release.py $build $Version $Blender $Blender52 @options
    if ($LASTEXITCODE) { throw "Validation failed. Inspect $build and its logs." }
} finally {
    $env:VULKAN_SDK = $oldSDK
    Pop-Location
}
