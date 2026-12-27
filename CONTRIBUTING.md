# Contributing to Granularity

[Report a bug or request a feature](https://github.com/msa206/Granularity/issues/new) · [Discussions](https://github.com/msa206/Granularity/discussions) · [Licensing](LICENSING.md)

## Build on Windows

Requires Windows x64, Visual Studio 2022 (Desktop development with C++ and Windows SDK), CMake 3.29+, Ninja, CUDA Toolkit 13.2 and the Vulkan SDK with glslc.

```powershell
git submodule update --init --recursive
.\build.bat
.\build\bin\sand-sim.exe
```

### For AMD GPUs

Install AMD's HIP SDK or ROCm for Windows, version 7 or newer, in place of the CUDA Toolkit and set `HIP_PATH` to its folder.

```powershell
.\scripts\build-amd.bat
.\build\amd\bin\sand-sim.exe
```

The same source is compiled with HIP. `src/gpu_api.h` gives HIP's functions the names of CUDA's, and `SAND_AMD` marks what has to differ. The programs run on a Radeon RX 5000 or newer. They take the runtime, HIP 6 or 7, from the graphics driver, so install the newest one.

## Tests

Packaging checks require Python 3.10+ and NumPy.

```powershell
python -m unittest discover -s tests/release
python -m unittest discover -s tests/vfx -p "test_package.py"
```

Run simulation tests one at a time on the GPU. For AMD, use `build\amd` and set `GRANULARITY_WORKER` to its `sand-bake.exe`.

```powershell
ctest --test-dir build --output-on-failure
python -m unittest discover -s tests/vfx -p "test_*.py"
```

For local release ZIPs, run `.\scripts\build-release.ps1` from an interactive desktop with Blender 4.5 LTS installed. The script also tests Blender 5.2 if available. Output goes to `dist`.

It makes the ZIPs for NVIDIA and AMD, so it needs the CUDA Toolkit and `HIP_PATH`. Add `-NoAmd` to leave out AMD's. Without an AMD GPU, it can't test those beyond their contents.

## Pull requests

Describe the change and tests. Include a screenshot for UI changes or a reproducible scene for simulation changes. Compare motion through contact. Exclude private assets, personal paths and generated files.
