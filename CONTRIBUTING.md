# Contributing to Granularity

[Report a bug or request a feature](https://github.com/msa206/Granularity/issues/new) · [Discussions](https://github.com/msa206/Granularity/discussions) · [Licensing](LICENSING.md)

## Build on Windows

Requires Windows x64, Visual Studio 2022 (Desktop development with C++ and Windows SDK), CMake 3.25+, Ninja, CUDA Toolkit 13.2 and the Vulkan SDK with glslc.

```powershell
git submodule update --init --recursive
.\build.bat
.\build\bin\sand-sim.exe
```

## Tests

Packaging checks require Python 3.10+ and NumPy.

```powershell
python -m unittest discover -s tests/release
python -m unittest discover -s tests/vfx -p "test_package.py"
```

Run simulation tests one at a time on an NVIDIA GPU.

```powershell
ctest --test-dir build --output-on-failure
python -m unittest discover -s tests/vfx -p "test_*.py"
```

For local release ZIPs, run `.\scripts\build-release.ps1` from an interactive desktop with Blender 4.5 LTS installed. The script also tests Blender 5.2 if available. Output goes to `dist`.

## Pull requests

Describe the change and tests. Include a screenshot for UI changes or a reproducible scene for simulation changes. Compare motion through contact. Exclude private assets, personal paths and generated files.
