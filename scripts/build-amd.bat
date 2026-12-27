@echo off
rem Builds Granularity for AMD GPUs into build\amd. HIP_PATH is the folder of AMD's HIP SDK or ROCm for Windows.
setlocal
if not defined HIP_PATH (echo Set HIP_PATH to your HIP SDK folder. & exit /b 1)
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
for /f "tokens=*" %%i in ('vswhere.exe -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VSROOT=%%i"
if not defined VSROOT (echo Install Visual Studio 2022 with C++ tools. & exit /b 1)
if not defined VULKAN_SDK for /f "tokens=*" %%i in ('powershell.exe -NoProfile -Command "Get-PSDrive -PSProvider FileSystem | ForEach-Object {Get-ChildItem (Join-Path $_.Root 'VulkanSDK\*\Bin\glslc.exe') -File -ErrorAction SilentlyContinue} | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | ForEach-Object {$_.Directory.Parent.FullName}"') do set "VULKAN_SDK=%%i"
if not defined VULKAN_SDK (echo Set VULKAN_SDK to your Vulkan SDK folder. & exit /b 1)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0.."
if not exist build\amd\build.ninja (
  cmake -S . -B build\amd -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DSAND_AMD=ON || exit /b 1
)
cmake --build build\amd || exit /b 1
