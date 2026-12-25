#pragma once
#include "catalog.h"
#include "nlohmann/json.hpp"
using Json = nlohmann::json;
bool touchesStaticMesh(const Collider& grid, Vec3 point, float radius);
Json describe(const PresetMaterial& m);
// `known` skips the checks between objects of a job that has already run. Its solids are in Scene::solids in the
// order of the job, for their surfaces.
Scene importShot(const Json& job, Json& materials, Json& sources, bool allowEmitterOnly = false, bool known = false);
