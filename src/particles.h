#pragma once
#include "mesh.h"
#include <random>

enum class ParticleRole { Source, Emitter, Collider };

struct ParticleObject {
    std::shared_ptr<const ParticleMesh> mesh; // a null mesh is a circular nozzle
    ParticleRole role = ParticleRole::Emitter;
    Vec3 center{0,1.5f,0};
    float size = .25f;
    float rotation[3]{};                     // degrees, XYZ
    int material = 1;                        // catalog key
    float friction = .55f;
    int rate = 2500;
    float start = 0, duration = 0;
    float speed = 1.5f, spread = 5;
    bool normals = false, flip = false;

    Vec3 rotate(Vec3 v) const;
    std::vector<Vec3> vertices() const;
    const char* name() const { return mesh ? mesh->name.c_str() : "Round emitter"; }
};

struct ParticleSetup {
    std::vector<ParticleObject> objects;
    float diameter = 14;                      // millimeters
    int limit = 500000;
    bool fasterSand = false;                  // see PresetMaterial::fasterSteps
    float radius() const { return diameter * .0005f; }
};

// Sites are shuffled once. Traversing each site before reusing it limits
// overlaps without a readback of the active GPU simulation.
struct ParticleStream {
    struct Site { Vec3 point, direction; };
    std::vector<Site> sites;
    uint32_t source, slot, start, duration, rate;
    float radius, speed, spread;
    std::mt19937 random;
    size_t next = 0;
    uint32_t carry = 0;
    void tune(const ParticleObject& obj);
};

struct ParticleRun {
    Scene scene;
    std::vector<ParticleStream> streams;
    std::vector<Vec3> colliderFaces;
    std::string notice;
    uint64_t ticks = 0;
    int remaining = 0;
    bool emitting = true;

    void rewind();
    // With `live`, leaves the last part to Sim::work()
    void advance(Sim& sim, const SimParams& params, int steps, int substeps, bool live = false);
};

ParticleRun prepareParticles(const ParticleSetup& setup);
