// Builds the starting particles and links for each preset.
#pragma once
#include "sim.h"

enum class Preset : int { SandDrop, SandColumn, WetSand, JellyInSand, ClothCatch, Shatter, Count };

const char* presetName(Preset p);
struct SceneSize { uint32_t particles, links; };
SceneSize sceneBounds(Preset p, uint32_t grains, bool trimCorners = false);
// grains: target number of loose sand grains. Objects add their own particles on top.
Scene buildScene(Preset p, uint32_t grains, uint32_t seed = 7, bool packWall = false);
