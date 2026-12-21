#pragma once
#include "particles.h"
#include "renderer.h"

struct ParticleEditor {
    ParticleSetup setup;
    int selected = 0;
    bool guides = true;
    bool addMesh(const std::filesystem::path& path, std::string& warning);
    void addNozzle();
    bool settings(int maxParticles, ParticleRun* live);
    void overlay(const View& v, bool editing) const;
};

std::filesystem::path chooseMesh(GLFWwindow* window);
