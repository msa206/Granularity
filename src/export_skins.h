// The surfaces and small grains of a Blender export, the way the app shows them. blender_export.py reads the files.
#pragma once
#include "scene.h"
#include "split.h"
#include "surface.h"
#include "nlohmann/json.hpp"
#include <filesystem>
#include <fstream>

class SkinExport {
public:
    // The scene is the one of the app, which no longer has the grains of its solids. So these come separately,
    // from a scene of this many grains. `slots` has one bit for each material that gets a surface. There's a file
    // for every frame in the folder. `moving` for an animation, which also tells how fast everything is
    SkinExport(Sim& sim, const Scene& scene, const SimParams& params, uint32_t slots, const std::vector<Solid>& solids, size_t grains,
               const std::filesystem::path& folder, bool moving);
    // To be called before the first frame: there will be `each` small ones for all other grains. Most have this radius
    void split(int each, float radius, const std::vector<Solid>& solids, size_t grains);

    static uint32_t covered(const Scene& scene);       // one bit for each material that has a surface
    // The grains as they are now, in the order of their numbers
    void add(const std::vector<Sim::RenderPoint>& grains, const std::vector<Vec3>& speed);
    uint64_t bytes() const { return written; }
    uint64_t largest() const { return most; }          // of all frames
    nlohmann::json finish() const;                     // describes what's in the files

private:
    struct Array { std::string name; const char* type; std::vector<char> last; };
    struct Part {
        nlohmann::json info;
        std::vector<Array> arrays;
        size_t next = 0;                               // in this frame
    };
    template <class T> void put(Part& part, const char* name, const std::vector<T>& values, bool repeats = true);
    void addSolids();
    void addGrains();
    void addFluid(Part& part, const FluidSkin& skin, std::vector<Vec3>& start,
                  const std::vector<Sim::RenderPoint>& grains, const std::vector<Vec3>& speed);

    Sim& sim;
    const Scene& scene;
    const SimParams& params;
    const uint32_t slots;
    const std::filesystem::path folder;
    const bool moving;
    Surface skin;
    Split fine;
    int each = 1;
    std::vector<FluidSkin> fluids;
    std::vector<SolidSkin> solids;
    std::vector<std::vector<Vec3>> start;              // of the grains of each fluid
    std::vector<Part> parts;                           // solids, then fluids, then the grains of each other material
    std::ofstream out;
    int frame = 0;
    uint64_t written = 0, most = 0;
};
