// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
// Small grains for the frames of a saved take, whenever Blender shows or renders one.
#pragma once
#include <filesystem>

// Answers one request after the other until there is no more input. See upres.cpp
void serveUpres(const std::filesystem::path& take);
