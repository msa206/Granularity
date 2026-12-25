#pragma once
#include "particle_ui.h"
#include "scene.h"
#include "state_io.h"
#include <cstdio>

enum class Tool : int { Grab, Ball, Pour };

struct Camera {
    Vec3 target{0, .3f, 0};
    float yaw=.6f, pitch=.42f, dist=4;
    void orbit(float deltaYaw, float deltaPitch);
    void apply(View& v) const;
};

constexpr int kShortestShot=10, kLongestShot=36000;   // frames
struct Hold { int frame; float seconds; };   // playback stays there for a while

// Editable settings are independent of any window, CUDA buffers or active drag.
struct ProjectSettings {
    Preset preset=Preset::SandDrop;
    int grains=250000;
    bool custom=false, editing=false;
    ParticleEditor editor;
    SimParams params;
    int substeps=96;
    bool fasterSand=false;
    bool wholeLayers=true;     // false for a scene saved in 0.2.2, see buildScene()
    float speed=1;
    int length=600;            // of the shot on the timeline, in frames of 1/60 s
    bool loop=false;           // from there back to the first frame
    std::vector<Hold> holds;   // in order
    uint32_t usedMask=0;
    Camera cam;
    ColorMode color=ColorMode::Material;
    bool surfaces=false;       // around materials that have one, instead of their grains
    int split=1;               // small grains that each of the others is shown as
    float ao=1, renderScale=1;
    Tool tool=Tool::Grab;
    float ballRadius=.15f, pourWidth=.08f, grabRadius=.12f;
    double pourOwed=0;
    float pullSpeed=1, pulled=0;      // of the grips in scenes that have some: relative to the usual, and part of the way
    std::mt19937 rng{11};
};

class ProjectFile final : public StateIO {
public:
    enum Mode { Open, Save };
    ProjectFile(const std::filesystem::path& path, Mode mode);
    ~ProjectFile() override;
    ProjectFile(const ProjectFile&)=delete;
    ProjectFile& operator=(const ProjectFile&)=delete;

    void settings(ProjectSettings& project);
    void playback(ParticleRun& run, int substeps);
    void bytes(void* data, size_t size) override;
    void complete();
private:
    std::filesystem::path target, temporary;
    std::FILE* file=nullptr;
    uint32_t crc=0;
    uint64_t remaining=0;
    void mesh(ParticleObject& object);
};
