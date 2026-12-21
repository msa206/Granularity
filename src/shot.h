#pragma once
#include "catalog.h"
#include "nlohmann/json.hpp"
using Json = nlohmann::json;
bool touchesStaticMesh(const Collider& grid, Vec3 point, float radius);
Json describe(const PresetMaterial& m);
Scene importShot(const Json& job, Json& materials, Json& sources, bool allowEmitterOnly = false);
