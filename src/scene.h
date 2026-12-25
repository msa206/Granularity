// Builds the starting particles and links for each preset.
#pragma once
#include "sim.h"

enum class Preset : int { SandDrop, SandColumn, WetSand, JellyInSand, ClothCatch, Shatter, Mud, Flesh, Count };

const char* presetName(Preset p);
struct SceneSize { uint32_t particles, links; };
SceneSize sceneBounds(Preset p, uint32_t grains, bool trimCorners = false);
// grains: most loose sand grains to add. Objects add their own particles on top.
// fasterSand: softer dry sand that needs half the substeps.
// wholeLayers: leave out the grains that don't fill the top layer, so the sand starts out flat, and keep
// grains from starting inside each other. Projects saved in 0.2.2 need the scene without either.
Scene buildScene(Preset p, uint32_t grains, uint32_t seed = 7, bool packWall = false, bool fasterSand = false,
                 bool wholeLayers = true);
bool hasDrySand(Preset p);
// Where a grip of the scene is after this part of its way, 0 to 1
Pose gripAt(const Scene& s, size_t grip, float part);
