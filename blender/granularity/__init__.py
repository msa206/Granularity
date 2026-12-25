# SPDX-License-Identifier: GPL-3.0-only
bl_info = {
    "name": "Granularity", "author": "Granularity", "version": (0, 2, 2),
    "blender": (4, 5, 0), "location": "View3D > Sidebar > Granularity",
    "description": "Bake, seek and shade local particle takes", "category": "Physics"
}


def _refresh_loaded_modules():
    # Install from Disk replaces the files, but on re-enable Blender reloads only
    # this package. Refresh imported children after unregister, dependencies first.
    import importlib
    import sys

    for name in ("version", "cache", "effects", "surface", "looks", "sceneio", "skins", "cells", "installation", "upres", "split",
                 "playback", "shutter", "post", "live", "ui"):
        module = sys.modules.get(f"{__name__}.{name}")
        if module is not None:
            importlib.reload(module)


_refresh_loaded_modules()


def register():
    import addon_utils
    if addon_utils.check("sand_sim")[1]:
        raise RuntimeError("Disable the previous Granularity add-on in Preferences → Add-ons before enabling this copy.")

    from . import playback, ui
    playback.register()
    ui.register()


def unregister():
    from . import playback, ui
    ui.unregister()
    playback.unregister()
