#pragma once
#include "project.h"
#include <atomic>

struct BlenderExport {
    enum Mode { Still, FromStart, FromHere };
    int mode=Still, frames=48, fps=24;
    std::filesystem::path executable, destination;
    std::atomic<int> progress=0;
    std::atomic<bool> cancel=false;

    static std::filesystem::path findBlender();
    void write(Sim& live, ProjectSettings settings, const ParticleRun& run, const Scene& scene,
               const View& view, bool mapped);
    void openResult() const;
};
