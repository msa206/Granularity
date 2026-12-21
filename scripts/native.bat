@echo off
setlocal
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%~1\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cmake -S . -B "%~2" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_CUDA_COMPILER="%CUDA_PATH_V13_2%\bin\nvcc.exe" "-DGRANULARITY_VERSION=%~3" "-DCMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;90;100-real;120" || exit /b 1
cmake --build "%~2" --parallel 8 || exit /b 1
dumpbin /dependents "%~2\bin\sand-sim.exe" > "%~2\viewer-imports.txt" || exit /b 1
dumpbin /dependents "%~2\bin\sand-bake.exe" > "%~2\worker-imports.txt" || exit /b 1
