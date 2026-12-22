// Vulkan renderer. Reads grain positions straight from memory CUDA writes to.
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
    int grains = 0;                        // the shared buffer they are in
    uint64_t particleRevision = 0;
    Vec3 ball{};
    float ballRadius = 0;                  // 0 = not shown
};

class Renderer {
public:
    static constexpr int kFrames = 2;      // frames in flight, and shared grain buffers

    // window == nullptr renders offscreen at the given size.
    Renderer(GLFWwindow* window, uint32_t maxGrains, int width, int height);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    const uint8_t* deviceUuid() const;
    const char* deviceName() const;
    uint32_t grainLimit() const;
    void setColliders(const std::vector<Vec3>& triangles);
    void resizeGrains(Sim& sim, uint32_t count);
    void finish();
    void* grainBufferHandle(int buffer, uint64_t* bytes);   // Win32 handles for CUDA
    void* semaphoreHandle();

    void setVsync(bool on);
    void setScale(float s);                // internal resolution relative to the window

    int beginFrame();                      // waits for a free slot and returns it, -1 = minimized
    void waitDrawn();                      // until the GPU has finished the last frame
    void draw(const View& v, uint64_t simValue, ImDrawData* ui);
    bool savePng(const std::string& path); // the frame drawn last; offscreen only
    float gpuMs() const;                   // drawing time of the last finished frame
    struct Cost { float scene = 0, shadow = 0; };
    Cost cost() const;                     // ms the last time each was drawn

private:
    struct Impl;
    Impl* d;
};
