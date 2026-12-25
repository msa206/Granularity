// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
#pragma once
#include "take.h"
#include <functional>

// Makes surfaces for the grains of a saved take. They replace its `surface` folder once all of them are done.
// Settings, all optional:
//   objects  ids of the objects that get one. Otherwise mud, solids and cloth do
//   smooth   for fluids, in grain radii. More hides the grains better and rounds edges off
//   detail   size of the faces of fluids, in grain radii
void wrapTake(const fs::path& dir, const Json& settings, const std::function<bool()>& cancelled);
