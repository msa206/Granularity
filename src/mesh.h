#pragma once
#include "sim.h"
#include <array>
#include <filesystem>
#include <memory>
#include <string>

struct ParticleMesh {
    std::string name;
    std::vector<Vec3> points; // Y-up, centered, longest side normalized to one
    std::vector<std::array<uint32_t, 3>> faces;
    bool closed = false;
    bool flat = false;
};

void validateProjectMesh(ParticleMesh& mesh);
std::shared_ptr<const ParticleMesh> readParticleMesh(const std::filesystem::path& file);
