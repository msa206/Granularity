// Vulkan renderer. Reads grain positions straight from memory that the solver writes to.
#pragma once
#include "sim.h"
#include <string>

struct GLFWwindow;
struct ImDrawData;

struct View {
    Vec3 eye, right, up, fwd;
    float fovY = 0.7f;                     // radians
    Vec3 boxMin, boxMax;
    Vec3 castMin, castMax;                 // around everything that casts a shadow, keeps the shadow map tight
    float rMax = 0.01f;
    float ao = 1.0f;
    bool showBox = false;
    uint32_t count = 0;
    int grains = 0;                        // which of the shared buffers of each kind they are in
    bool split = false;                    // these are small ones in place of the simulated grains
    uint32_t skinVertices = 0, skinIndices = 0;
    uint64_t particleRevision = 0;
    Vec3 ball{};
    float ballRadius = 0;                  // 0 = not shown
};

// Where the scene goes in the window, in pixels. An empty one is the whole window.
struct Area { float x = 0, y = 0, width = 0, height = 0; };

class Renderer {
public:
    static constexpr int kFrames = 2;      // frames in flight, and shared buffers of each kind
    static constexpr int kSkinSlot = kFrames, kSplitSlot = 2 * kFrames;   // of the first one for surfaces, and for small grains

    // window == nullptr renders offscreen at the given size.
    Renderer(GLFWwindow* window, int width, int height);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    const uint8_t* deviceUuid() const;
    const char* deviceName() const;
    uint32_t grainLimit() const;
    void prepareShadows(uint32_t size);    // at startup or when switching memory modes between frames
    void setColliders(const std::vector<Vec3>& triangles);
    void resizeGrains(Sim& sim, uint32_t count);
    // Makes room in the buffer of a slot that isn't on screen. False if there's no memory left
    bool reserve(Sim& sim, int slot, uint64_t bytes);
    void release(Sim& sim, int slot);      // both of that kind
    uint64_t sharedBytes(int slot) const;
    bool copies() const;                   // the driver can't share some of them, so they go through system memory
    void finish();
    // Nothing can be drawn after this. It has to come before the end of the simulation: when HIP stops while a picture
    // is still on its way to the window, AMD's driver hangs until Windows resets it.
    void closeWindow();
#if GPU_SEMAPHORES
    void* semaphoreHandle();
#endif

    void setVsync(bool on);
    void setScale(float s);                // internal resolution relative to the area
    // The images only follow the size of the area once it is settled. Until then they are stretched to it.
    void setArea(const Area& a, bool settled = true);

    int beginFrame();                      // waits for a free slot and returns it, -1 = minimized
    void waitDrawn();                      // until the GPU has finished the last frame
    void draw(const View& v, uint64_t simValue, ImDrawData* ui);   // without GPU_SEMAPHORES, only after Sim::await(simValue)
    bool savePng(const std::string& path); // the frame drawn last; offscreen only
    float gpuMs() const;                   // drawing time of the last finished frame
    struct Cost { float scene = 0, shadow = 0; };
    Cost cost() const;                     // ms the last time each was drawn

private:
    struct Impl;
    Impl* d;
};
