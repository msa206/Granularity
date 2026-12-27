# Granularity software license

Copyright (c) 2026 Granularity contributors

SPDX-License-Identifier: GPL-3.0-only

Granularity is free software. You may redistribute and modify it under
version 3 of the GNU General Public License as published by the Free
Software Foundation. This grant applies to version 3 only.

This covers Granularity's original source code, including the solver,
viewer, simulation worker, shaders, Blender add-on, tools, tests and
scripts. The authors retain their copyrights. Granularity comes without
any warranty, including the implied warranties of merchantability and
fitness for a particular purpose.

The full license is in LICENSE in the source tree and GPL-3.0.txt in
the notices folder of each software ZIP.

## Source code

For the Windows and Blender downloads, obtain Granularity-Source.tar.gz
alongside the ZIPs for the same version at no extra charge. It includes
the native source, build instructions and the Blender Python files.
The Blender ZIP also contains the add-on's editable Python files.

If you distribute binaries, you must provide the corresponding source
as described in section 6 of the GPL. For downloads, you can offer the
matching source alongside the binaries. If you change the software,
provide the source for the version you actually distribute.

## Scope

- You can use Granularity for paid work. Using it to create original
  scenes, caches, images or videos does not by itself place them under
  the GPL.
- We dedicate our original Granularity example assets to the public
  domain under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/legalcode.en)
  (CC0-1.0). This includes the gallery projects, meshes, materials,
  lights, cameras, animation, preview images, sample jobs and baked
  data. It also covers examples/drop.json, examples/wall.json, the
  examples/crossing take and docs/images/first-pour.png in the repository.
  The Examples ZIP includes the full terms in CC0-1.0.txt.
- You can reuse, modify and sell these assets without attribution.
  CC0 applies only to rights we hold. It does not cover software,
  third-party rights, trademarks, patents, the logo or unrelated artwork.
  The scripts that generate the examples still use GPL-3.0-only.
- Third-party code and runtime components retain their own licenses.
  See THIRD_PARTY.txt in the source or Dependencies.txt in the notices folder.

## Additional permission under GNU GPL version 3 section 7

The copyright holders of Granularity's original native code grant you
permission to link that code, or a modified version of it, with the
following unmodified runtime object code and to convey the resulting
Granularity Windows application and simulation worker under GPLv3
with this additional permission.

- NVIDIA CUDA Toolkit 13.2 runtime (cudart_static.lib and cudadevrt.lib).
- Microsoft Visual C++ 2022 release runtime (libcmt.lib, libcpmt.lib,
  libvcruntime.lib and delayimp.lib).
- Microsoft Windows SDK Universal CRT (libucrt.lib).
- AMD HIP runtime (amdhip64_6.dll or amdhip64_7.dll) supplied with
  AMD's graphics driver.

You need not provide source for the listed runtime components.
All GPLv3 requirements for Granularity itself, including providing
corresponding source for the version you distribute, remain in effect.
This permission applies only to code the grantors control. It grants
no rights in third-party software. You must have separate permission
under the vendors' terms to distribute their components.
