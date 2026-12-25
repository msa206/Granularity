#pragma once
#include "particles.h"
#include "renderer.h"

struct ParticleEditor {
    ParticleSetup setup;
    int selected = 0;
    bool guides = true;
    bool addMesh(const std::filesystem::path& path, std::string& warning);
    void addNozzle();
    void remove();                         // the selected object
    std::string label(int index) const;
    // For the Properties panel. They return true once the simulation has to be set up again
    bool sceneRows(int maxParticles);
    bool objectRows(ParticleRun* live);    // of the selected object
    void overlay(const View& v, const Area& area, bool editing, bool highlight) const;   // the highlight is for the selected object
};

std::filesystem::path chooseMesh(GLFWwindow* window);
