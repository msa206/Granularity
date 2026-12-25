// Small grains that are drawn in place of the simulated ones. They fill the room around each of them, so a
// simulation looks like one with far more grains, but it costs and moves the same. They are made whenever a
// picture needs them, and the solver never reads them.
#pragma once
#include "sim.h"

#include <functional>
#include <vector>

struct SplitGrain {
    Vec3 position;
    uint32_t color;                        // rgb8, then the radius as a part of the largest simulated one, 1 to 255
};

// The grains of a saved take at some time, to split them without a simulation
struct SavedGrains {
    const char* data = nullptr;            // each starts like a ParticleSample
    uint32_t count = 0, stride = 0;
    bool objects = false;                  // whether `source` is there, or they end before it
    std::vector<uint32_t> hidden;          // objects that something else is drawn for
    std::vector<Vec4> cloth;               // empty, or the way each grain of a cloth faces. 0 for all others
    bool ground = false;
    float floor = 0;
    std::vector<Pose> poses;               // of each collider
    LinkView links;                        // for solids. Then the grains have to be in the order of the scene
};

class Split {
public:
    static constexpr int kMost = 1000;     // small grains for each simulated one
    static constexpr uint32_t kLimit = 20'000'000;   // and in total

    Split();
    ~Split();
    Split(const Split&) = delete;
    Split& operator=(const Split&) = delete;

    void use(CUstream_st* stream);         // the one that computes the grains
    // Told about everything it runs, so live playback can interrupt it for drawing
    std::function<void(const void* kernel, uint32_t rows)> launched;

    // To be called when a scene is loaded. Most of its grains have about this radius
    void setScene(float radius, const std::vector<Solid>& solids, size_t grains);
    // Makes them for the grains as they are now, about `each` for every one. Fewer for all of them if there would
    // be more than `most` in total. That stays the same until the scene starts over, so they don't change their size
    // on the way. `hidden` has one bit for each material that something else is drawn for. `parents` to keep which
    // grain each of them belongs to. Throws std::runtime_error if the graphics memory runs out.
    void make(Sim& sim, const SimParams& p, ColorMode mode, uint32_t hidden, int each, uint32_t most, bool parents = false);
    void startOver();
    // The same for a saved take, whose colliders are told once. Always as many as wanted, or it returns false if that
    // is more than `most`. all: the grains that nobody can see are split too, so there are about as many at any time
    void setWalls(const std::vector<Collider>& colliders);
    bool make(const SavedGrains& from, int each, uint32_t most, bool all);
    // Their places, velocities, radii, numbers, materials and objects, one list after the other, with z up like in
    // Blender and in units of `scale` meters. The number of a small grain stays the same, as long as it exists
    static constexpr size_t kSavedBytes = 40;
    void write(char* to, float scale) const;
    void release();                        // gives the memory back. The scene stays

    uint32_t count() const;                // of all that have to be drawn, with the ones that stayed whole
    int each() const;                      // small grains for each simulated one that make() went for
    float radius() const;                  // the one from setScene()
    uint64_t memory() const;
    // About how much graphics memory it takes to make so many small ones and draw them
    static uint64_t bytes(uint64_t grains, uint64_t small);
    void write(void* shared) const;        // count() of them
    void read(std::vector<SplitGrain>& out) const;
    void readParents(std::vector<uint32_t>& out) const;      // where they are in Sim::grains()

private:
    struct Impl;
    Impl* d;
};
