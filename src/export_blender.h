#pragma once
#include "project.h"
#include <atomic>

struct BlenderExport {
    enum Mode { Still, FromStart, FromHere };
    int mode=Still, frames=48, fps=24;
    std::filesystem::path executable, destination;
    std::atomic<int> progress=0;

    static std::filesystem::path findBlender();
    // Most grains have this radius
    void write(Sim& live, ProjectSettings settings, const ParticleRun& run, const Scene& scene,
               const View& view, bool mapped, float radius);
    void openResult() const;
};
