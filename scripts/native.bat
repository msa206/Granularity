@echo off
rem native.bat VISUAL_STUDIO BUILD VERSION [HIP_SDK] makes a release build, with HIP_SDK the one for AMD GPUs.
setlocal
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%~1\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set GPU=-DCMAKE_CUDA_COMPILER="%CUDA_PATH_V13_2%\bin\nvcc.exe" "-DCMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;90;100-real;120"
if not "%~4"=="" set GPU=-DSAND_AMD=ON "-DROCM_PATH=%~4"
cmake -S . -B "%~2" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl "-DGRANULARITY_VERSION=%~3" %GPU% || exit /b 1
cmake --build "%~2" --parallel 8 || exit /b 1
dumpbin /dependents "%~2\bin\sand-sim.exe" > "%~2\viewer-imports.txt" || exit /b 1
dumpbin /dependents "%~2\bin\sand-bake.exe" > "%~2\worker-imports.txt" || exit /b 1
