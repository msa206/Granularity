// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
// Window, camera, mouse and the panels around the 3D view.
#include "catalog.h"
#include "fatal.h"
#include "cancel.h"
#include "hardware.h"
#include "progress.h"
#include "renderer.h"
#include "project.h"
#include "export_blender.h"
#include "export_skins.h"
#include "scene.h"
#include "split.h"
#include "surface.h"
#include "timeline.h"
#include "ui.h"
#include "viewer.h"

#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_WIN32
#define NOMINMAX
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#include <commdlg.h>
#ifdef SAND_AMD
#include <dxgi1_4.h>
#endif
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <imgui_internal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>

static Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static Vec3 normalize(Vec3 a) { return a * (1.0f / std::sqrt(dot(a, a))); }

void Camera::orbit(float deltaYaw, float deltaPitch) {
    yaw += deltaYaw;
    pitch = std::clamp(pitch + deltaPitch, 0.02f, 1.55f);
}
void Camera::apply(View& v) const {
    Vec3 back = {std::cos(pitch) * std::sin(yaw), std::sin(pitch), std::cos(pitch) * std::cos(yaw)};
    v.eye = target + back * dist;
    v.eye.y = std::max(v.eye.y, 0.02f);
    v.fwd = normalize(target - v.eye);
    v.right = normalize(cross(v.fwd, {0, 1, 0}));
    v.up = cross(v.right, v.fwd);
}

constexpr int kMinGrains = 5000, kStressGrains = 2000000;

// Reads 250000, 250,000, 300k or 1.5M. Returns 0 for anything else.
static int parseGrains(const char* text) {
    std::string s;
    for (; *text; ++text) if (*text != ',' && *text != ' ') s += *text;
    if (s.empty() || s.find_first_not_of("0123456789.kKmM") != std::string::npos) return 0;
    char* end;
    double n = strtod(s.c_str(), &end);
    if (end == s.c_str()) return 0;
    if (*end == 'k' || *end == 'K') { n *= 1e3; ++end; }
    else if (*end == 'm' || *end == 'M') { n *= 1e6; ++end; }
    return *end || n < 1 ? 0 : (int)std::clamp(n + 0.5, (double)kMinGrains, 2e9);
}
constexpr ImGuiSliderFlags kLog = ImGuiSliderFlags_Logarithmic;

// Graphics memory that no app is using. CUDA on Windows leaves out what other apps take. If a scene
// needs more than this, Windows keeps moving memory out of the GPU and back, which freezes playback.
#ifdef SAND_AMD
static uint64_t unusedGpuMemory() {
    static IDXGIAdapter3* const adapter = [] {   // the one that simulates
        IDXGIAdapter3* found = nullptr;
        int device = 0;
        cudaDeviceProp gpu{};
        IDXGIFactory1* factory = nullptr;
        if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&gpu, device) != cudaSuccess ||
            FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return found;
        IDXGIAdapter1* at = nullptr;
        for (UINT i = 0; !found && SUCCEEDED(factory->EnumAdapters1(i, &at)); ++i) {
            DXGI_ADAPTER_DESC1 about{};
            if (SUCCEEDED(at->GetDesc1(&about)) && !memcmp(&about.AdapterLuid, gpu.luid, sizeof about.AdapterLuid))
                at->QueryInterface(IID_PPV_ARGS(&found));
            at->Release();
        }
        factory->Release();
        return found;
    }();
    DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
    if (!adapter || FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory)) || !memory.Budget) return UINT64_MAX / 2;
    return memory.Budget > memory.CurrentUsage ? memory.Budget - memory.CurrentUsage : 0;
}
#else
static uint64_t unusedGpuMemory() {
    struct Memory { unsigned long long total, free, used; };
    static const HMODULE library = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!library) return UINT64_MAX / 2;
    const auto start = (int (*)())GetProcAddress(library, "nvmlInit_v2");
    const auto find = (int (*)(const char*, void**))GetProcAddress(library, "nvmlDeviceGetHandleByPciBusId_v2");
    const auto read = (int (*)(void*, Memory*))GetProcAddress(library, "nvmlDeviceGetMemoryInfo");
    static const bool ready = start && find && read && !start();
    int device = 0;
    char bus[32];
    void* gpu = nullptr;
    Memory memory{};
    const bool known = ready && cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetPCIBusId(bus, sizeof bus, device) == cudaSuccess
                    && !find(bus, &gpu) && !read(gpu, &memory);
    return known ? memory.free : UINT64_MAX / 2;
}
#endif

// What the Properties panel shows
struct Selection {
    enum Kind { Scene, Material, Object, World, View } kind = Scene;
    int index = 0;                         // of the material or object
    bool operator==(const Selection&) const = default;
};

struct App : ProjectSettings {
    bool holding = false;                  // ball or pour active
    float holdHeight = 0;                  // plane the held tool slides on
    Vec3 holdAt{};                         // where the mouse points on that plane
    Preset loadedPreset = Preset::Count;
    int loadedGrains = 0, pendingGrains = 0;
    uint32_t loadedCapacity = 0;           // capacity of the preset before any extra room for drawing
    char grainText[32] = {};               // the Grains box, while someone types in it
    bool typingGrains = false;
    bool loadedFasterSand = false;
    Renderer* renderer = nullptr;
    GLFWwindow* window = nullptr;
    std::string title;
    ViewerMemory memory;
    bool automaticLowMemory = false;
    std::optional<bool> lowMemorySetting;  // absent means check this PC again on the next launch
    uint32_t renderCapacity = 0;           // allocate with the first scene
    bool mapped = false, canMap = false;
    std::string warning;
    ViewerPlan pendingPlan;
    uint32_t initialMask = 0;
    Scene scene;
    Sim sim;
    Timeline timeline{sim};
    std::string noFrames;                  // why it keeps none
    bool keepFrames = true;                // off only to measure what it costs
    double simulated = 0;                  // frames since the start, for when it doesn't
    struct Player {
        bool live = true;                  // on screen is the newest state, and playing simulates on from it
        double frame = 0;                  // or this one from the past
        int held = -1;                     // the hold that playback is at or was at last
        double holdLeft = 0;               // seconds
        bool baking = false, ended = false;   // ended: it played to the end of the shot by itself
    } player;
    int bakedFrom = 0;                     // the oldest frame when the bake started
    Timeline::Frame past;                  // the one on screen
    bool paused = false, vsync = true, stepOnce = false;
    PlaybackClock clock;
    float physicsMs = 0;
    std::chrono::steady_clock::time_point pictureDone{};
    float pictureMs = 0;                   // between the last two finished pictures
    View drawn;                            // the camera of the last frame
    int refreshRate = 60, refreshAge = 0;
    uint64_t tick = 0;
    struct Picture { uint64_t revision = 0, tick = 0; uint32_t count = 0; int buffer = 0; uint32_t skinVertices = 0, skinIndices = 0; int split = 1; bool fine = false; };
    Picture picture, staged;               // the grains on screen, and those for a later frame
    bool stepped = false;                  // since the last picture was staged
    int shownFor = 0;                      // frames that show the same picture
    uint32_t shownStart = 0;
    struct { Vec3 eye, fwd, ray; } aim{};  // under the mouse
    bool clicked = false, letGo = false, newHold = false;
    Vec3 grabHit{};
    float rMax = 0.01f;                    // of the loaded scene
    uint32_t linkMask = 0;   // materials present, materials with links

    Surface skin;
    uint64_t skinRevision = 0;             // of the grains it goes around
    float skinMs = 0;                      // to make it
    bool skinFits = true;                  // in graphics memory

    Split fine;                            // grains in place of the simulated ones
    uint64_t fineRevision = 0;            // of those they were made from
    float fineMs = 0;
    int fineSplit = 0;                    // the number that this was measured for:
    uint32_t fineMost = 0;                // that fit in graphics memory. 0 = not enough to split anything

    ParticleRun run;
    std::filesystem::path projectPath;
    std::string projectStatus;
    double statusUntil=0;
    bool userInteraction=false;            // something to save since the project was opened, saved or started
    bool openExport=false;
    std::vector<std::filesystem::path> dropped;

    Area area;                             // the 3D view, between the panels. Empty without them
    Selection sel;
    bool showScene=true, showProperties=true, showTimeline=true, showPerformance=false, resetLayout=false;
    float layoutScale=0;                   // display scale that the panels have their sizes for
    std::string alert;                     // what went wrong, for a dialog
    std::set<std::string> dismissed;       // warnings that were clicked away
    double smoothAt=0;                     // when playback last kept up with real time

    App() {
        skin.use(sim.stream());
        skin.launched = [this](const void* kernel, uint32_t rows) { sim.launched(kernel, rows); };
        fine.use(sim.stream());
        fine.launched = skin.launched;
        sim.afterStep([this] {
            const uint32_t slots = wrapped();
            if (slots) wrap(slots);
            if (splits(slots) && fineSplit == split) splitGrains(slots);
        });
    }
    ~App() {
        sim.finish();
        if (renderer) renderer->closeWindow();
    }

    // Material slots that can have a surface around them
    uint32_t wrappable() const {
        uint32_t slots = 0;
        for (int i = 0; i < scene.matCount; ++i) if (scene.mat[i].look != Look::None) slots |= 1u << i;
        return editing ? 0 : slots & usedMask;
    }
    // And those that show it instead of their grains. The other colors tell something about each grain.
    uint32_t wrapped() const { return surfaces && skinFits && color == ColorMode::Material ? wrappable() : 0; }
    void wrap(uint32_t slots) {
        cudaStreamSynchronize(sim.stream());   // measure only this
        const double start = sim.busyTime();
        try {
            skin.clear();
            const SceneSkins skins = skinsOf(scene, shownParams(), slots);
            for (const FluidSkin& around : skins.fluids) skin.add(sim.grains(), around);
            if (!skins.solids.empty()) skin.add(sim.grains(), sim.links(), skins.solids);
            cudaStreamSynchronize(sim.stream());
            skinRevision = sim.revision();
        } catch (const std::runtime_error&) {  // out of graphics memory
            skin.release();
            skinFits = false;
        }
        skinMs = float(1000 * (sim.busyTime() - start));
    }

    // Whether small grains take the place of the ones that aren't in a surface
    bool splits(uint32_t slots) const { return split > 1 && !editing && usedMask & ~slots && (fineMost || fineSplit != split); }
    bool splitGrains(uint32_t slots) {
        cudaStreamSynchronize(sim.stream());
        const double start = sim.busyTime();
        fineRevision = 0;
        try {
            fine.make(sim, shownParams(), color, slots, split, fineMost);
            cudaStreamSynchronize(sim.stream());
            fineRevision = sim.revision();
        } catch (const std::runtime_error&) { fine.release(); }   // out of graphics memory
        fineMs = float(1000 * (sim.busyTime() - start));
        return fineRevision;
    }
    // Puts them in a buffer for drawing. False if there aren't any
    bool splitFor(int buffer, uint32_t slots) {
        if (!splits(slots)) return false;
        if (std::exchange(fineSplit, split) != split) {
            fineMost = roomToSplit();
            fine.startOver();
            fineRevision = 0;
        }
        const uint64_t revision = sim.revision(shownParams(), color, slots);
        while (fineMost) {
            if ((fineRevision == revision || splitGrains(slots)) && renderer->reserve(sim, Renderer::kSplitSlot + buffer, sizeof(SplitGrain) * uint64_t(fine.count())))
                break;
            fineRevision = 0;             // try again with fewer
            fine.release();
            fineMost = fineMost / 2 > sim.count() ? fineMost / 2 : 0;
        }
        if (!fineMost || !fine.count()) return false;
        fine.write(sim.sharedBuffer(Renderer::kSplitSlot + buffer));
        return true;
    }
    void joinGrains() {                    // gives their memory back
        fine.release();
        renderer->release(sim, Renderer::kSplitSlot);
        fineSplit = 0;
        fineRevision = 0;
    }
    uint32_t roomToSplit() {
        uint64_t scene, host;
        sim.memoryUsage(scene, host);
        const uint64_t rest = scene + renderer->sharedBytes(0) + renderer->sharedBytes(Renderer::kSkinSlot) + skin.memory() + Split::bytes(sim.count(), 0)
                            + (timeline.on() ? Timeline::shownBytes(sim.count() + sim.room()) : 0), gpu = budget().gpu;
        const uint64_t most = gpu > rest ? (gpu - rest) / Split::bytes(0, 1) : 0;
        return most > sim.count() ? uint32_t(std::min<uint64_t>(most, Split::kLimit)) : 0;
    }

    ViewerBudget budget() {
        size_t free, total;
        MEMORYSTATUSEX ram{sizeof(MEMORYSTATUSEX)};
        if (cudaMemGetInfo(&free, &total) != cudaSuccess || !GlobalMemoryStatusEx(&ram))
            throw std::runtime_error("Cannot check free memory. Restart Granularity and try again.");
        uint64_t oldGpu, oldHost;
        sim.memoryUsage(oldGpu, oldHost);
        uint64_t ours = oldGpu + skin.memory() + fine.memory();
        for (int slot : {0, Renderer::kSkinSlot, Renderer::kSplitSlot}) ours += renderer->sharedBytes(slot);
        return {
            memory.gpuBudget(total, free + ours, unusedGpuMemory() + ours),
            memory.ramBudget(ram.ullTotalPhys, std::min(ram.ullAvailPhys, ram.ullAvailPageFile)),
            oldHost + timeline.memory(), renderer->grainLimit(), canMap, memory};
    }

    ViewerPlan plan(int requested) { return planScene(preset, requested, budget()); }

    void editParticles() {
        endTimeline();
        if (params.grabbing) sim.grabEnd();
        if (!custom) {
            cam = {};
            cam.target = {0, .83f, 0};
            cam.dist = 4.5f;
            if (loadedPreset != Preset::Count) params = {};   // the world of a built-in scene stays there
        }
        params.grabbing = params.ball = holding = false;
        pendingGrains = 0;
        warning.clear();
        paused = custom = editing = true;
        stepOnce = false;
        clock = {};
        renderer->setColliders({});
    }

    void setProjectName(const std::filesystem::path& path) {
        projectPath=path;
        auto name=path.filename().u8string();
        title=std::string(name.begin(),name.end())+(name.empty() ? "" : " - ")+"Granularity " GRANULARITY_VERSION;
        if (window) glfwSetWindowTitle(window,title.c_str());
    }

    // Runs a job on another thread while the window keeps responding. Shows a progress window if it takes
    // a while. Returns false if it was cancelled, which is only possible with a cancel flag.
    std::atomic<bool> cancelJob = false;
    template <class Job>
    bool runJob(const std::function<Progress()>& status, Job job, std::atomic<bool>* cancel = nullptr) {
        if (!window) { job(); return true; }
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("Cannot select the " GPU_VENDOR " GPU.");
        if (cancel) *cancel = false;
        auto task = std::async(std::launch::async, [&] {
            cancelFlag = cancel;
            if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("Cannot select the " GPU_VENDOR " GPU.");
            job();
        });
        auto done = [&] { return task.wait_for(std::chrono::seconds(0)) == std::future_status::ready; };
        const double start = glfwGetTime();
        while (!done()) {
            glfwWaitEventsTimeout(0.04);
            if (glfwGetTime() - start > 0.4 && glfwGetWindowAttrib(window, GLFW_VISIBLE) && !done())
                showProgress(glfwGetWin32Window(window), done, status, cancel);
        }
        try { task.get(); }
        catch (const Cancelled&) { return false; }
        return true;
    }
    template <class Job>
    bool runJob(std::string text, Job job, std::atomic<bool>* cancel = nullptr) {
        return runJob([text] { return Progress{text}; }, std::move(job), cancel);
    }

    BlenderExport blender;
    bool blendReady=false, blendSurfaces=false;
    uint32_t blendGrains=0;                // outside of surfaces, or the small ones in their place
    std::string blendMessage;

    std::filesystem::path chooseBlenderFile(bool destination) {
        if (!window) return {};
        wchar_t path[32768]{};
        OPENFILENAMEW dialog{sizeof(OPENFILENAMEW)};
        dialog.hwndOwner=glfwGetWin32Window(window);
        dialog.lpstrTitle=destination ? L"Export to Blender - choose a new name" : L"Select your installed Blender application";
        dialog.lpstrFilter=destination ? L"Blender project (*.blend)\0*.blend\0" : L"Blender (blender.exe)\0blender.exe\0";
        dialog.lpstrDefExt=destination ? L"blend" : L"exe";
        if (destination) {
            auto name=projectPath.empty() ? std::wstring(L"Granularity") : projectPath.stem().wstring();
            wcscpy_s(path,(name+L".blend").c_str());
        }
        dialog.lpstrFile=path;
        dialog.nMaxFile=DWORD(std::size(path));
        dialog.Flags=OFN_EXPLORER|OFN_PATHMUSTEXIST|OFN_NOCHANGEDIR|OFN_HIDEREADONLY|
                     (destination ? 0 : OFN_FILEMUSTEXIST);
        if (destination ? GetSaveFileNameW(&dialog) : GetOpenFileNameW(&dialog)) return path;
        if (CommDlgExtendedError()) throw std::runtime_error("Couldn't open the file picker. Try again.");
        return {};
    }

    bool exportScene() {
        if (blender.mode!=BlenderExport::Still) goLive();   // past frames can't be simulated on
        shareSettings();
        auto settings=static_cast<const ProjectSettings&>(*this);
        settings.grains=custom ? 250000 : loadedGrains;
        if (!custom) settings.editor={};
        View camera=view();
        blender.progress=0;
        const int frames=blender.mode==BlenderExport::Still ? 1 : blender.frames;
        auto status=[&,frames]() -> Progress {
            const int frame=blender.progress;
            if (frame<0) return {"Building the Blender scene"};
            if (!frame) return {"Preparing particles"};
            return {"Exporting frame "+std::to_string(frame)+" of "+std::to_string(frames),float(frame-1)/frames};
        };
        return runJob(status,[&] { blender.write(sim,std::move(settings),run,scene,camera,mapped,fine.radius()); },&cancelJob);
    }

    void exportDialog() {
        if (std::exchange(openExport, false)) {
            paused=true;
            stepOnce=player.baking=false;
            blendReady=false;
            blendMessage.clear();
            if (blender.executable.empty()) blender.executable=BlenderExport::findBlender();
            if (!sim.count()) blender.mode=BlenderExport::FromStart;
            const auto counts=sim.countMaterials();
            const uint32_t wrapped=surfaces ? SkinExport::covered(scene) : 0;
            blendGrains=0;
            blendSurfaces=false;
            for (uint32_t i=0;i<counts.size();++i) {
                if (wrapped>>i&1) blendSurfaces|=counts[i]>0;
                else blendGrains+=counts[i];
            }
            if (picture.fine) blendGrains=picture.count;
            ImGui::OpenPopup("Export to Blender");
        }
        bool open=true;
        if (!beginDialog("Export to Blender",&open)) return;
        const float width=ui::px(430);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX()+width);
        ImGui::Dummy({width,0});
        if (!blendReady) {
            const bool animation=blender.mode!=BlenderExport::Still;
            const auto grains=withCommas(blendGrains)+(split>1 ? " small grains" : " grains");
            if (ui::beginRows("export")) {
                ui::rowChoice("Export",&blender.mode,"Current frame\0Animation from beginning\0Animation from here\0");
                if (animation) {
                    ui::row("Frames");
                    ImGui::InputInt("##frames",&blender.frames,1,24);
                    blender.frames=std::clamp(blender.frames,2,10000);
                    ui::row("Frames per second");
                    ImGui::InputInt("##fps",&blender.fps);
                    blender.fps=std::clamp(blender.fps,1,120);
                    char text[64];
                    snprintf(text,sizeof text,"%.2f seconds",double(blender.frames)/blender.fps);
                    ui::rowText("Length",text);
                    if (blendGrains) {
                        // Small grains have a speed and size in every frame. Their number changes
                        const double size=(split>1 ? 25.6 : 12.)*blendGrains*blender.frames/1e6;
                        snprintf(text,sizeof text,"%.1f MB%s",size,blendSurfaces ? " plus the surfaces" : "");
                        ui::rowText("Motion file",text,split>1 ? "For the small grains that are there now. The file gets smaller with Upres off."
                                                               : "For the grains that are there now.");
                    }
                }
                ui::row("Blender");
                const auto folder=blender.executable.parent_path().filename().u8string();
                if (ImGui::Button(blender.executable.empty() ? "Choose Blender 4.5 or newer..." :
                                  (std::string(folder.begin(),folder.end())+"##blender").c_str(),{-FLT_MIN,0})) {
                    try {
                        auto path=chooseBlenderFile(false);
                        if (!path.empty()) blender.executable=path;
                    } catch (const std::exception& e) { blendMessage=e.what(); }
                }
                ui::tip("Choose another blender.exe");
                ui::endRows();
            }
            ImGui::Dummy({0,ui::px(2)});
            ImGui::PushStyleColor(ImGuiCol_Text,ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            if (animation) {
                ImGui::TextWrapped("%s",blender.mode==BlenderExport::FromStart ?
                    "Reruns the original setup with your current settings. Mouse gestures are not recorded." :
                    player.live ? "Starts from what you see now and simulates forward." : "Starts from the newest frame and simulates forward.");
                ImGui::TextWrapped("Keep the %s files together. You can cancel at any time.", split>1 ? ".blend and .usdc" :
                                   !blendSurfaces ? ".blend and .pc2" : blendGrains ? ".blend, .pc2 and .usdc" : ".blend and .usdc");
            } else ImGui::TextWrapped("One .blend file with %s, a camera, lights and editable materials.",
                                      !blendSurfaces ? grains.c_str() : blendGrains ? (grains+", the surfaces").c_str() : "the surfaces");
            ImGui::PopStyleColor();
        } else {
            auto name=blender.destination.filename().u8string();
            ImGui::TextWrapped("Saved %s",std::string(name.begin(),name.end()).c_str());
            if (blender.mode!=BlenderExport::Still)
                ImGui::TextWrapped("Keep the files with the same name beside the .blend. Press Space in Blender to play.");
            ImGui::TextWrapped("Press F12 in Blender to render a frame.");
        }
        if (!blendMessage.empty()) ui::note(ui::kWarn,blendMessage.c_str());
        ImGui::Dummy({0,ui::px(4)});
        ImGui::BeginDisabled(blender.executable.empty());
        if (ui::primary(blendReady?"Open in Blender":"Choose file and export...")) {
            try {
                if (blendReady) {
                    blender.openResult();
                    ImGui::CloseCurrentPopup();
                } else {
                    auto output=chooseBlenderFile(true);
                    if (!output.empty()) {
                        blender.destination=output;
                        blendMessage.clear();
                        blendReady=exportScene();
                        if (!blendReady) blendMessage="Export cancelled. Your simulation is unchanged.";
                    }
                }
            } catch (const std::bad_alloc&) {
                blendMessage="Not enough memory. Export fewer grains or choose Current frame.";
            } catch (const std::exception& e) { blendMessage=e.what(); }
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button(blendReady?"Close":"Cancel",{ui::px(96),0}) || escape()) ImGui::CloseCurrentPopup();
        ImGui::PopTextWrapPos();
        ImGui::EndPopup();
    }

    // In the middle of the window. Call ImGui::EndPopup() if it's open
    static bool beginDialog(const char* name,bool* open=nullptr) {
        ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetWorkCenter(),ImGuiCond_Always,{.5f,.5f});
        return ImGui::BeginPopupModal(name,open,ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoMove);
    }
    // Closes a dialog, but not while it leaves a text box or a list inside of it
    static bool escape() { return ImGui::IsWindowFocused() && !ImGui::GetCurrentContext()->ActiveIdPreviousFrame && ImGui::IsKeyPressed(ImGuiKey_Escape,false); }

    void dialogs() {
        const ImVec2 button(ui::px(96),0);
        if (asked.open && !ImGui::IsPopupOpen("Unsaved changes")) ImGui::OpenPopup("Unsaved changes");
        if (beginDialog("Unsaved changes")) {
            ImGui::TextUnformatted(asked.action==FileAction::Open ? "Save the current simulation before opening another project?"
                                                                  : "Save the current simulation before starting a new project?");
            ImGui::Dummy({ui::px(330),ui::px(8)});
            const bool save=ui::primary("Save",button.x);
            ImGui::SameLine();
            const bool skip=ImGui::Button("Don't save",button);
            ImGui::SameLine();
            const bool cancel=ImGui::Button("Cancel",button) || escape();
            if (save || skip || cancel) {
                asked.open=false;
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
            if (skip || (save && projectAction(FileAction::Save))) projectAction(asked.action,asked.path,false);
        }
        if (!alert.empty() && !ImGui::IsPopupOpen("Granularity##alert")) ImGui::OpenPopup("Granularity##alert");
        if (beginDialog("Granularity##alert")) {
            ImGui::PushTextWrapPos(ui::px(460));
            ImGui::TextUnformatted(alert.c_str());
            ImGui::PopTextWrapPos();
            ImGui::Dummy({ui::px(330),ui::px(8)});
            if (ui::primary("OK",button.x) || escape() || ImGui::IsKeyPressed(ImGuiKey_Enter,false)) {
                alert.clear();
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
        exportDialog();
    }

    bool saveProject(const std::filesystem::path& path) {
        auto saved=static_cast<const ProjectSettings&>(*this);
        // A typed but unconfirmed particle count isn't part of the live simulation.
        saved.grains=custom ? 250000 : loadedGrains;
        if (!custom) saved.editor={};
        const bool saving=runJob("Saving the project",[&] {
            ProjectFile file(path,ProjectFile::Save);
            file.settings(saved);
            if (!editing) {
                if (custom) file.playback(run,substeps);
                sim.checkpoint(file);
            }
            file.complete();
        },&cancelJob);
        if (!saving) return false;
        setProjectName(path);
        userInteraction=false;
        projectStatus="Saved";
        return true;
    }

    void openProject(const std::filesystem::path& path) {
        ProjectSettings saved;
        std::unique_ptr<ProjectFile> file;
        runJob("Opening the project",[&] {
            file=std::make_unique<ProjectFile>(path,ProjectFile::Open);
            file->settings(saved);
            if (saved.editing) file->complete();
        });
        if (saved.editing) {
            if (!renderCapacity) allocate(1, false);   // empty editor still needs a bound buffer
            editParticles();
            run={};
            loadedPreset=Preset::Count;
        } else if (saved.custom) {
            buildParticles(file.get(),&saved);
        } else {
            const auto allocation=planScene(saved.preset,saved.grains,budget());
            if (allocation.problem) throw std::runtime_error(allocation.problem);
            preset=saved.preset;
            grains=saved.grains;
            fasterSand=saved.fasterSand;
            restart(false,false,saved.wholeLayers);
            if (!warning.empty()) throw std::runtime_error(warning);
            renderer->setColliders({});
            run={};
        }

        static_cast<ProjectSettings&>(*this)=std::move(saved);
        params.dt=1.f/60.f/substeps;
        pendingGrains=0;
        stepOnce=holding=false;
        paused=true;
        clock={};
        warning.clear();
        if (!editing) {
            try {
                runJob("Restoring the particles",[&] {
                    sim.checkpoint(*file);
                    file->complete();
                });
            } catch (...) {
                // A future incompatible checkpoint must never run partially restored.
                sim.reset();
                run.rewind();
                projectPath.clear();
                throw;
            }
        }
        setProjectName(path);
        sel=editing && !editor.setup.objects.empty() ? Selection{Selection::Object,editor.selected} : Selection{};
        userInteraction=false;
        projectStatus=editing ? "Setup opened" : "Opened paused";
    }

    // Back to the scene and settings the app starts with
    void newProject() {
        ProjectSettings fresh;
        fresh.grains = memory.grains();
        const auto allocation=planScene(fresh.preset,fresh.grains,budget());
        if (allocation.problem) throw std::runtime_error(allocation.problem);
        if (params.grabbing) sim.grabEnd();
        fresh.wholeLayers=wholeLayers;     // describes the loaded scene until restart() replaces it
        static_cast<ProjectSettings&>(*this)=std::move(fresh);
        renderer->setColliders({});
        run={};
        paused=stepOnce=false;
        setProjectName({});
        restart(false,false);
        substeps=scene.substeps;
        if (!warning.empty()) throw std::runtime_error(warning);
        sel={};
        userInteraction=false;
        projectStatus="New project";
    }

    std::filesystem::path chooseProject(bool save) {
        if (!window) return {};
        wchar_t path[32768]{};
        OPENFILENAMEW dialog{sizeof(OPENFILENAMEW)};
        dialog.hwndOwner=glfwGetWin32Window(window);
        dialog.lpstrTitle=save ? L"Save Granularity project" : L"Open Granularity project";
        dialog.lpstrFilter=L"Granularity project (*.gran)\0*.gran\0";
        dialog.lpstrDefExt=L"gran";
        if (save) wcscpy_s(path,L"Untitled.gran");
        dialog.lpstrFile=path;
        dialog.nMaxFile=DWORD(std::size(path));
        dialog.Flags=OFN_EXPLORER|OFN_PATHMUSTEXIST|OFN_NOCHANGEDIR|OFN_HIDEREADONLY|
                     (save ? OFN_OVERWRITEPROMPT : OFN_FILEMUSTEXIST);
        if (!(save ? GetSaveFileNameW(&dialog) : GetOpenFileNameW(&dialog))) {
            if (CommDlgExtendedError()) throw std::runtime_error("Couldn't open the project file picker.");
            return {};
        }
        std::filesystem::path result(path);
        if (_wcsicmp(result.extension().c_str(),L".gran"))
            throw std::runtime_error("Choose a Granularity project with the .gran extension.");
        return result;
    }

    enum class FileAction { New, Open, Save, SaveAs };
    struct { FileAction action; std::filesystem::path path; bool open=false; } asked;   // waits for an answer about unsaved changes
    // False if it was cancelled, failed or has to wait for that answer
    bool projectAction(FileAction action,std::filesystem::path path={},bool ask=true) {
        try {
            if (action==FileAction::New || action==FileAction::Open) {
                const bool open=action==FileAction::Open;
                if (open && path.empty()) path=chooseProject(false);
                if (open && path.empty()) return false;
                if (ask && userInteraction) { asked={action,path,true}; return false; }
                if (open) openProject(path); else newProject();
            } else {
                auto current=action==FileAction::Save ? projectPath : std::filesystem::path();
                if (current.empty()) current=chooseProject(true);
                if (current.empty() || !saveProject(current)) return false;
            }
            statusUntil=ImGui::GetTime()+3;
        } catch (const std::exception& e) {
            alert=dynamic_cast<const std::bad_alloc*>(&e) ?
                "Not enough memory for this project. Close other apps and try again." : e.what();
        }
        warning.clear();
        return alert.empty();
    }

    void importMesh(const std::filesystem::path& path) {
        if (!editor.addMesh(path, warning)) return;
        editParticles();
        userInteraction=true;
        sel={Selection::Object, editor.selected};
    }

    void allocate(uint32_t capacity, bool useRam) {
        capacity = memory.renderCapacity(capacity);
        sim.finish();
        endTimeline();
        skin.release();
        renderer->release(sim, Renderer::kSkinSlot);
        fine.setScene(0, {}, 0);
        joinGrains();
        if ((renderCapacity && capacity != renderCapacity) || mapped || useRam) sim.releaseScene();
        if (capacity != renderCapacity) {
            renderCapacity = 0;
            renderer->resizeGrains(sim, capacity);
            renderCapacity = capacity;
        }
        mapped = useRam;
    }

    void resetPlayback() {
        if (!custom && projectPath.empty()) { restart(true); return; }
        if (editing) return;
        userInteraction = true;
        sim.reset();
        pulled = 0;
        if (custom) run.rewind();
        params.grabbing = params.ball = holding = stepOnce = player.baking = false;
        clock = {};
        pourOwed = 0;
        rng.seed(11);
        paused = true;
        warning.clear();
    }

    // Back to an empty custom scene and its setup, after its particles or those of another scene are gone
    void clearScene() {
        sim.releaseScene();
        loadedPreset = Preset::Count;
        allocate(1, false);
        editParticles();
        projectPath.clear();
    }

    bool buildParticles(ProjectFile* input=nullptr, ProjectSettings* saved=nullptr) {
        ParticleSetup setup = saved ? saved->editor.setup : editor.setup;
        setup.fasterSand = saved ? saved->fasterSand : fasterSand;
        bool replacing = false;
        try {
            auto available = budget();
            uint32_t limit = setup.limit;
            if (!limit || limit > std::min(available.renderLimit, kMaxIndexedParticles))
                throw std::runtime_error("Reduce the particle limit for this GPU.");
            // Imported shots need two identity buffers, the reset IDs and
            // collision fields in addition to the usual grain storage.
            const auto cells = gridBuckets(limit, limit <= kMaxParticles ? limit * kCloudCellsPerGrain : 0);
            const uint64_t hot = 168ull * limit + 4ull * (cells+1) + 32ull * memory.renderCapacity(limit);
            const uint64_t start = 28ull * limit, cold = 5ull * sizeof(uint32_t) * kMaxNear * limit + start;
            auto moved = [&](uint64_t gpu) {       // to system RAM, as in planScene()
                return gpu + cold <= available.gpu ? 0 : gpu + cold - start <= available.gpu && available.canMap ? start : cold;
            };
            auto fits = [&](uint64_t gpu) {
                const uint64_t ram = moved(gpu);
                return gpu <= available.gpu && (!ram || (available.canMap && ram <= available.ram + available.reclaimableRam));
            };
            if (!fits(hot))
                throw std::runtime_error("Not enough memory. Reduce Particle limit or close other apps.");

            ParticleRun next;
            const auto cancel = input ? nullptr : &cancelJob;   // an opened project replaces everything
            if (!runJob("Preparing the particles", [&] { next = prepareParticles(setup); }, cancel)) {
                paused = true;
                return false;
            }
            if (input) input->playback(next, saved->substeps);
            auto& s = next.scene;
            uint64_t required = hot + 8ull * s.pos.size();
            for (const auto& g : s.colliders) required += g.distance.size()*sizeof(float);
            const bool useRam = moved(required) == cold;
            if (!fits(required))
                throw std::runtime_error("Not enough memory for these meshes. Increase Grain size or reduce Particle limit.");
            replacing = true;
            const bool loaded = runJob("Loading the scene", [&] {
                allocate(limit, useRam);
                sim.load(s, true, {limit, useRam, setup.radius(), moved(required) > 0});
                skin.setSolids({}, 0);
                fine.setScene(s.pos.empty() ? 0.91f * setup.radius() : usualRadius(s), {}, 0);
            }, cancel);
            if (!loaded) {
                clearScene();
                return false;
            }
            renderer->setColliders(next.colliderFaces);
            const SimParams previous = params;
            scene = {};
            scene.boxMin = s.boxMin;
            scene.boxMax = s.boxMax;
            scene.substeps = substeps = s.substeps;
            scene.matCount = s.matCount;
            usedMask = (1u << s.matCount)-1;
            linkMask = 0;
            params = {};
            params.gravity = previous.gravity;
            params.wallFriction = previous.wallFriction;
            params.airDrag = previous.airDrag;
            params.sleeping = previous.sleeping;
            for (int i = 0; i < scene.matCount; ++i) {
                scene.mat[i] = params.mat[i] = s.mat[i];
                scene.matName[i] = s.matName[i];
            }
            rMax = setup.radius();
            next.scene = {};
            std::vector<Vec3>().swap(next.colliderFaces);
            run = std::move(next);
            loadedPreset = Preset::Count;
            grains = memory.grains();
            editing = false;
            warning.clear();
            pourOwed = 0;
            rng.seed(11);
            clock = {};
            if (run.streams.empty() && !sim.count()) tool = Tool::Pour;
            return true;
        } catch (const std::exception& e) {
            if (replacing) clearScene();
            if (!window || input) throw;
            warning = dynamic_cast<const std::bad_alloc*>(&e) ?
                "Not enough memory. Use a simpler mesh or larger grains." : e.what();
            // Match the controls in this editor while keeping the worker's diagnostics.
            if (auto pos = warning.find("Particle budget exceeded."); pos != std::string::npos)
                warning.replace(pos, std::string::npos, "Too many grains. Increase Particle limit or Grain size.");
            else if (auto start = warning.find("No particles fit."); start != std::string::npos)
                warning.replace(start, std::string::npos, "No grains fit inside. Reduce Grain size or increase Size.");
            paused = true;
            return false;
        }
    }

    // ---- timeline. Frames are 1/60 s of simulated time. The past ones are only pictures: tools and settings
    // act on the newest state, and simulating goes on from there

    SimStats shownStats() { return sim.showsPast() ? past.stats : sim.stats(); }
    SimParams shownParams() const {
        SimParams p = params;
        if (!sim.showsPast()) return p;
        p.grabbing = false;
        p.ball = past.ballRadius > 0;
        p.ballRadius = past.ballRadius;
        p.ballFrom = p.ballTo = past.ball;
        return p;
    }

    uint64_t timelineLimit() const {
        MEMORYSTATUSEX ram{sizeof ram};
        if (!GlobalMemoryStatusEx(&ram)) return 0;
        // Frames we already have count towards the new limit.
        return memory.timelineLimit(std::min(ram.ullAvailPhys, ram.ullAvailPageFile) + timeline.memory());
    }

    void toggleLowMemory() {
        const ViewerMemory next{!memory.low};
        try {
            renderer->prepareShadows(next.shadowSize());
        } catch (const MemoryError& e) {
            warning = e.what();
            return;
        }
        memory = next;
        if (timeline.on()) timeline.setLimit(timelineLimit());
        // The current drawing buffers still hold the live scene. Size the next set in allocate().
        if (memory.low == automaticLowMemory) lowMemorySetting.reset();
        else lowMemorySetting = memory.low;
        ImGui::MarkIniSettingsDirty();
        projectStatus = memory.low ? "Low memory mode on" : "Low memory mode off";
        statusUntil = ImGui::GetTime() + 3;
    }

    void startTimeline() {
        player = {};
        simulated = 0;
        noFrames.clear();
        timeline.stop();
        if (!keepFrames || editing) return;
        const uint64_t most = uint64_t(sim.count()) + sim.room();
        try {
            const uint64_t skins = skinFits && wrappable() ? 450ull * sim.count() : 0;
            if (Timeline::deviceBytes(most) + Timeline::shownBytes(most) + skins > roomOnGpu()) throw std::runtime_error("Not enough graphics memory");
            const uint64_t limit = timelineLimit();
            if (!limit) throw MemoryError("Not enough system memory");
            timeline.start(limit);
        } catch (const std::exception&) {      // plays without it
            timeline.stop();
            noFrames = "Not enough free memory to keep the frames of this scene.";
        }
    }
    void endTimeline() {
        timeline.stop();
        player = {};
    }
    uint64_t roomOnGpu() {
        uint64_t used, host;
        sim.memoryUsage(used, host);
        used += skin.memory() + fine.memory();
        for (int slot : {0, Renderer::kSkinSlot, Renderer::kSplitSlot}) used += renderer->sharedBytes(slot);
        const uint64_t all = budget().gpu;
        return all > used ? all - used : 0;
    }

    double playhead() const {
        if (!player.live) return player.frame;
        if (!timeline.on()) return simulated;
        return timeline.newest() + (sim.betweenFrames() ? 1 - double(sim.substepsToFrame(substeps)) / substeps : 0);
    }
    void leaveLive(double frame) {
        if (std::exchange(player.live, false)) {
            if (params.grabbing) letGo = true;
            params.grabbing = params.ball = holding = clicked = stepOnce = false;
            staged = {};
            stepped = false;
        }
        player.frame = std::clamp(frame, double(timeline.first()), double(timeline.newest()));
    }
    void goLive() {
        if (std::exchange(player.live, true)) return;
        player.baking = false;
        timeline.hide();
        staged = {};
        stepped = false;
        clock = {};
    }
    // The newest whole frame is only shown as one from the past if there's something after it
    void seek(double frame) {
        player.held = -1;
        player.holdLeft = 0;
        player.ended = false;
        if (!timeline.on()) return;
        const int newest = timeline.newest();
        if (player.baking || frame < newest || (frame == newest && sim.betweenFrames())) leaveLive(frame);
        else goLive();
    }
    void pauseAt(double frame) {
        if (!timeline.on()) return;
        paused = true;
        stepOnce = false;
        seek(frame);
    }
    void toNewest() { if (!player.live) pauseAt(timeline.newest() + 1); }
    void stepBack() {
        const double at = playhead(), whole = std::floor(at + 1e-6);
        pauseAt(at - whole > 1e-6 ? whole : whole - 1);
    }
    void stepForward() {
        if (player.live) {
            userInteraction = true;
            if (editing && !buildParticles()) return;
            player.held = -1;
            player.holdLeft = 0;
            player.ended = false;
            stepOnce = paused = true;
        } else pauseAt(std::floor(player.frame + 1e-6) + 1);
    }

    void play() {
        stepOnce = false;
        if (editing) {
            userInteraction = true;
            if (buildParticles()) paused = false;
            return;
        }
        paused = !paused;
        if (paused) return;
        if (player.live && player.ended) seek(timeline.first());   // watch it again
        else if (player.live) userInteraction = true;
        player.ended = false;
        player.held = -1;
        player.holdLeft = 0;
    }
    bool baked() const { return timeline.newest() >= length; }
    void bake() {
        if (editing || player.baking || !timeline.on() || baked()) return;
        userInteraction = true;
        player.baking = true;
        player.ended = false;
        bakedFrom = timeline.first();
        if (player.live) leaveLive(timeline.newest());
    }
    // Simulates whole frames for about that long. The past is on screen in the meantime
    void bakeFor(float ms) {
        const auto start = std::chrono::steady_clock::now();
        auto left = [&] { return ms - std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count(); };
        params.dt = 1.0f / 60.0f / substeps;
        while (sim.work(std::max(left(), 0.5f)) && player.baking) {
            if (std::exchange(letGo, false)) sim.grabEnd();
            if (baked()) player.baking = false;
            else if (timeline.first() > bakedFrom) {
                player.baking = false;
                warning = "The memory for past frames is full, so the bake stopped at frame " + std::to_string(timeline.newest()) + ". Use fewer grains or a shorter shot.";
            } else if (left() < 0.5f) break;
            else simulate(sim.substepsToFrame(substeps), true);
        }
    }

    const Hold* holdAfter(int frame) const {
        for (const Hold& h : holds) if (h.frame > frame) return &h;
        return nullptr;
    }
    Hold* holdOn(int frame) {
        for (Hold& h : holds) if (h.frame == frame) return &h;
        return nullptr;
    }
    // Moves the playhead over the past, up to where the simulation goes on
    void replay(double dt) {
        if (paused) return;
        dt = std::min(dt, 0.1);
        if (player.holdLeft > 0) {
            player.holdLeft -= dt;
            if (player.holdLeft > 0) return;
            dt = -std::exchange(player.holdLeft, 0);
        }
        const int newest = timeline.newest();
        double move = dt * 60 * speed;
        // While a bake is only a few frames ahead, slow down instead of stopping and starting
        if (player.baking) move *= std::clamp((newest - player.frame) / 4, 0.0, 1.0);
        const double next = std::min(player.frame + move, double(newest));
        for (const Hold& h : holds) {
            if (h.frame == player.held || h.frame < player.frame - 1e-9 || h.frame > next) continue;
            player.frame = player.held = h.frame;
            player.holdLeft = h.seconds;
            return;
        }
        if (loop && next >= length) player.frame = timeline.first(), player.held = -1;
        else if (next < newest || player.baking) player.frame = next;
        else {
            goLive();
            if (newest == length && !sim.betweenFrames()) paused = player.ended = true;
        }
    }
    // Shows the past and simulates the rest of a bake. False if it's time to go on with the newest state
    bool playPast(double dt, float ms) {
        const auto start = std::chrono::steady_clock::now();
        auto left = [&] { return ms - std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count(); };
        clock = {};
        smoothAt = ImGui::GetTime();
        if (!sim.showsPast() && !sim.work(ms)) return true;   // first finish the step that is under way
        if (std::exchange(letGo, false)) sim.grabEnd();
        replay(dt);
        if (player.live) return false;
        player.frame = std::max(player.frame, double(timeline.first()));
        try { past = timeline.show(player.frame); }
        catch (const std::runtime_error&) {
            goLive();
            paused = true;
            warning = "Not enough graphics memory to show past frames.";
            return false;
        }
        if (stage()) show();
        if (player.baking) bakeFor(left());
        else if (sim.busy()) sim.work(std::max(left(), 0.5f));
        return true;
    }

    // Links between different parts of an object keep the same proportions to each other
    void shareSettings() {
        for (int i = 0; i < scene.matCount; ++i) {
            if (scene.partOf[i] < 0) continue;
            const Material &now = params.mat[scene.partOf[i]], &was = scene.mat[scene.partOf[i]];
            params.mat[i].linkStiffness = scene.mat[i].linkStiffness * now.linkStiffness / was.linkStiffness;
            params.mat[i].linkBreak = scene.mat[i].linkBreak * now.linkBreak / was.linkBreak;
            params.mat[i].linkDamping = now.linkDamping;
        }
    }
    void simulate(int steps, bool live = false) {   // live: sim.work() does the rest
        if (editing || !steps) return;
        simulated += double(steps) / substeps;
        if (!scene.grips.empty()) pullGrips(scene, params, pulled, pullSpeed, steps);
        shareSettings();
        if (custom) run.advance(sim, params, steps, substeps, live);
        else if (live) sim.begin(params, steps);
        else sim.step(params, steps);
    }

    // False if the wall needs more memory than planned. Sets `replaced` once the old scene is gone.
    bool load(const ViewerPlan& allocation, bool& replaced, bool layers) {
        Scene next = buildScene(preset, grains, 7, true, fasterSand, layers);
        if (next.wall.count && next.wall.deviceBytes(next.pos.size()) > allocation.wallBytes) return false;
        stopIfCancelled();
        replaced = true;
        skinFits = allocation.surfaces;
        allocate(allocation.storage.capacity, allocation.storage.mapped);
        sim.load(next, numbersGrains(next), allocation.storage);
        try { skin.setSolids(skinFits ? next.solids : std::vector<Solid>(), next.pos.size()); }
        catch (const std::runtime_error&) { skin.release(); skinFits = false; }
        try { fine.setScene(usualRadius(next), next.solids, next.pos.size()); }
        catch (const std::runtime_error&) { fine.setScene(usualRadius(next), {}, 0); }
        scene = std::move(next);
        return true;
    }

    // Loads the scene with this many grains. Asks first if it takes very long or a lot of memory.
    void setGrains(int count) {
        pendingGrains = 0;
        warning.clear();
        if (count == loadedGrains) return;
        if (count <= int(kMaxParticles)) {
            loadGrains(count);
            return;
        }
        pendingPlan = plan(count);
        if (pendingPlan.problem) warning = pendingPlan.problem;
        else pendingGrains = count;
    }

    void loadGrains(int count) {
        userInteraction = true;
        grains = count;
        restart(false);
    }

    // Goes on with the scene that was there before. If that's gone already, it starts over.
    void undoLoad(bool replaced) {
        if (loadedPreset == Preset::Count) { clearScene(); return; }
        preset = loadedPreset;
        grains = loadedGrains;
        fasterSand = loadedFasterSand;
        if (!replaced) return;
        sim.releaseScene();
        loadedGrains = 0;
        try { restart(true, false); }
        catch (const std::exception&) {
            preset = Preset::SandDrop;
            grains = 50000;
            restart(false, false);
        }
    }

    // layers: false only to open a project from 0.2.2, see buildScene()
    void restart(bool keepCamera, bool canCancel = true, bool layers = true) {
        pendingGrains = 0;
        warning.clear();
        grains = std::max(grains, kMinGrains);
        if (preset == loadedPreset && grains == loadedGrains && fasterSand == loadedFasterSand && layers == wholeLayers &&
            renderCapacity == memory.renderCapacity(loadedCapacity)) {
            sim.reset();
        } else {
            const ViewerPlan allocation = plan(grains);
            if (allocation.problem) {
                if (!window || !loadedGrains) throw MemoryError(allocation.problem);
                warning = allocation.problem;
                grains = loadedGrains;
                preset = loadedPreset;
                fasterSand = loadedFasterSand;
                return;
            }
            try {
                bool loaded = false, replaced = false;
                auto job = [&] { loaded = load(allocation, replaced, layers); };
                if (allocation.storage.capacity > kMaxParticles || allocation.storage.mapped || mapped) {
                    if (!runJob("Loading " + withCommas(grains) + " grains", job, canCancel ? &cancelJob : nullptr)) {
                        undoLoad(replaced);
                        return;
                    }
                } else job();
                if (!loaded) {
                    warning = "The wall needs more memory than estimated. Try fewer grains.";
                    if (!window || !loadedGrains) throw std::runtime_error(warning);
                    grains = loadedGrains;
                    preset = loadedPreset;
                    fasterSand = loadedFasterSand;
                    return;
                }
            } catch (const std::exception& e) {
                if (!window || !loadedGrains) throw;
                // Windows may decline to pin RAM even after a successful preflight.
                sim.releaseScene();
                preset = Preset::SandDrop;
                grains = 50000;
                loadedGrains = 0;
                restart(false);
                warning = dynamic_cast<const std::bad_alloc*>(&e) ?
                    "Windows ran out of memory. Try fewer grains." : e.what();
                return;
            }
            rMax = 0;
            initialMask = 0;
            linkMask = scene.wall.materials;
            for (auto& p : scene.pos) rMax = std::max(rMax, p.w);
            for (uint32_t p : scene.phase) initialMask |= 1u << (p & 0xff);
            for (auto& l : scene.links) linkMask |= 1u << l.material;
            loadedPreset = preset;
            loadedGrains = grains;
            loadedCapacity = allocation.storage.capacity;
            loadedFasterSand = fasterSand;
            wholeLayers = layers;
            // Only scene metadata is needed by the panel and camera now.
            std::vector<Vec4>().swap(scene.pos);
            std::vector<Vec4>().swap(scene.vel);
            std::vector<uint32_t>().swap(scene.phase);
            std::vector<Link>().swap(scene.links);
            for (Solid& s : scene.solids) {
                std::vector<int>().swap(s.grain);
                std::vector<uint32_t>().swap(s.paint);
                if (!s.shift.empty()) std::vector<Vec3>(1).swap(s.shift);
            }
            scene.wall = {};
        }
        usedMask = initialMask;
        pulled = 0;
        params = {};
        std::copy(scene.mat, scene.mat + kMaxMaterials, params.mat);
        holding = false;
        clock = {};
        if (!keepCamera) {
            float w = scene.boxMax.x - scene.boxMin.x;
            cam.target = {0, 0.08f * w, 0};
            cam.dist = 1.55f * w;
            if (scene.distance > 0) {
                cam.target = scene.focus;
                cam.dist = scene.distance;
            }
        }
    }

    bool usesDrySand() const {
        if (!custom) return hasDrySand(preset);
        for (int i = 0; i < scene.matCount; ++i)
            if (!strcmp(scene.matName[i], presetByKey(1)->name)) return true;
        return false;
    }

    // Starts over, since colliders and emitters are timed in substeps. Keeps the other settings.
    void setFasterSand(bool faster) {
        const SimParams kept = params;
        const Preset before = preset;
        userInteraction = true;
        fasterSand = faster;
        if (custom) {
            if (!buildParticles()) { fasterSand = !faster; return; }
        } else {
            restart(true);
            if (fasterSand != faster || preset != before) return;
            substeps = scene.substeps;
        }
        params = kept;
        params.grabbing = params.ball = false;
        for (int i = 0; i < scene.matCount; ++i) params.mat[i].contactSpeed = scene.mat[i].contactSpeed;
    }

    int windowRefresh() const {
        int x, y, w, h, count = 0;
        glfwGetWindowPos(window, &x, &y);
        glfwGetWindowSize(window, &w, &h);
        GLFWmonitor** all = glfwGetMonitors(&count);
        for (int i = 0; i < count; ++i) {
            int left, top;
            glfwGetMonitorPos(all[i], &left, &top);
            const GLFWvidmode* mode = glfwGetVideoMode(all[i]);
            const int cx = x + w / 2 - left, cy = y + h / 2 - top;
            if (mode && cx >= 0 && cy >= 0 && cx < mode->width && cy < mode->height) return mode->refreshRate;
        }
        return 60;
    }

    // Physics of one displayed frame, in the time that drawing leaves of it. A step that doesn't fit
    // goes on in the next frames, and new grains only appear every few frames, at an even beat. So a
    // heavy scene plays in slow motion while the view and the panel keep up.
    void playFrame(double realDt) {
        if (refreshAge++ % 120 == 0) refreshRate = windowRefresh();
        clock.tick(realDt, speed);
        timeWanted += paused || !player.live ? 0 : realDt * speed;
        renderer->waitDrawn();             // from here on the GPU is all ours
        const auto start = std::chrono::steady_clock::now();
        pictureMs = std::chrono::duration<float, std::milli>(start - std::exchange(pictureDone, start)).count();
        auto spent = [&] { return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count(); };
        const Renderer::Cost cost = renderer->cost();
        const float redraw = cost.scene + cost.shadow, smooth = smoothFrameMs(refreshRate, vsync);
        const float picturing = redraw + (wrapped() ? skinMs : 0) + (splits(wrapped()) ? fineMs : 0);
        const float refresh = vsync ? std::min(1000.0f / refreshRate, smooth) : smooth;
        constexpr float least = 2;
        View v;
        cam.apply(v);
        const bool turned = memcmp(&v, &drawn, sizeof v) != 0;
        drawn = v;
        PlaybackClock::Budget budget{refresh - 1.5f, picturing, turned ? cost.scene : 0.0f, (int)std::lround(smooth / refresh)};
        budget.most = std::max(budget.most, (int)std::ceil(2 * picturing / budget.frame));   // half of the time for physics

        if (std::exchange(shownStart, sim.starts()) != sim.starts()) {   // don't wait for the first step of a new scene
            picture = staged = {};
            fineSplit = 0;
            stepped = false;
            dismissed.clear();
            startTimeline();
            stage();
            shownFor = clock.every;
        }
        const bool waits = player.holdLeft > 0 || (holdOn(timeline.newest()) && player.held != timeline.newest());
        if (player.live && !paused && loop && baked() && timeline.first() < length && !waits && !holding && !params.grabbing) seek(timeline.first());
        if (!player.live) {
            const bool idle = !player.baking && !sim.busy();
            // Nobody sees that a picture that stands still is drawn less often
            const bool still = player.baking && paused && !turned && !ImGui::IsAnyMouseDown();
            const bool shown = playPast(realDt, std::max(budget.frame - redraw, still ? 30 : least));
            physicsMs = idle ? 0 : spent();
            if (shown) return;
        }
        if (!paused && player.holdLeft > 0) player.holdLeft -= realDt;
        ++shownFor;
        const bool heavy = sim.busy(), due = shownFor >= clock.every, late = due && show();   // late: finished in an earlier frame
        const float share = std::max(budget.frame - (late ? redraw : budget.view), least);
        const float fresh = late || !due ? share : std::max(budget.frame - redraw, least);   // new grains by then can still be drawn
        float limit = share;
        for (bool begun = false;;) {
            if (sim.busy() && !sim.work(limit - spent())) break;
            useClick();
            const SimStats s = sim.stats();
            if (s.gpuSubsteps) clock.measure(s.gpuMs / s.gpuSubsteps);
            if (spent() < fresh + least) limit = fresh;
            if (!stage() || begun) break;  // no more than one step ahead of the picture that waits
            const int steps = advance(budget);
            if (!steps) break;
            applyTool(steps);
            simulate(steps, true);
            stepped = begun = true;
        }
        if (due && !late && spent() < fresh + least) show();
        physicsMs = heavy || sim.busy() ? spent() : sim.stats().gpuMs;
    }
    int advance(const PlaybackClock::Budget& budget) {
        params.dt = 1.0f / 60.0f / substeps;
        if (stepOnce) { stepOnce = false; clock = {}; return sim.substepsToFrame(substeps); }
        if (paused) { clock = {}; return 0; }
        const int newest = timeline.newest();
        if (timeline.on() && !sim.betweenFrames() && newest != player.held)
            if (const Hold* h = holdOn(newest)) { player.held = newest; player.holdLeft = h->seconds; }
        if (player.holdLeft > 0) { clock = {}; return 0; }
        int run = clock.take(substeps, speed, budget, renderCapacity > kMaxParticles);
        if (const Hold* h = holdAfter(newest); h && timeline.on())
            run = (int)std::min<int64_t>(run, sim.substepsToFrame(substeps) + int64_t(h->frame - newest - 1) * substeps);
        if (loop && timeline.on() && newest < length) run = (int)std::min<int64_t>(run, sim.substepsToFrame(substeps) + int64_t(length - newest - 1) * substeps);
        timeRun += run * (double)params.dt;
        if (run && (custom || !projectPath.empty())) userInteraction = true;   // no longer what was saved
        return run;
    }

    View view() {
        View v;
        cam.apply(v);
        if (editing) {
            v.boxMin = {-1.5f,0,-1.5f};
            v.boxMax = {1.5f,3,1.5f};
            v.castMin = v.boxMin;
            v.castMax = {1.5f,1,1.5f};
            v.rMax = editor.setup.radius();
            return v;
        }
        v.boxMin = scene.boxMin;
        v.boxMax = scene.boxMax;
        const SimStats s = shownStats();
        const Vec3 ball = sim.showsPast() ? past.ball : params.ballTo;
        const float ballRadius = sim.showsPast() ? past.ballRadius : params.ball ? this->ballRadius : 0;
        float top = std::max(s.maxY, ballRadius > 0 ? ball.y + ballRadius : 0.0f);
        Vec3 lo = {s.minX - rMax, 0, s.minZ - rMax}, hi = {s.maxX + rMax, 0, s.maxZ + rMax};
        if (ballRadius > 0) {
            const Vec3 b = ball;
            lo = {std::min(lo.x, b.x - ballRadius), 0, std::min(lo.z, b.z - ballRadius)};
            hi = {std::max(hi.x, b.x + ballRadius), 0, std::max(hi.z, b.z + ballRadius)};
        }
        // Follow sand that leaves the scene box in steps that double, so a rolling grain doesn't make every shadow crawl
        const float step = (scene.boxMax.x - scene.boxMin.x) / 16;
        auto room = [&](float over) { return over > 0 ? step * std::exp2(std::ceil(std::log2(std::max(over / step, 1.0f)))) : 0; };
        auto below = [&](float at, float edge) { return edge - room(edge - at); };
        auto above = [&](float at, float edge) { return edge + room(at - edge); };
        v.castMin = {below(lo.x, scene.boxMin.x), scene.boxMin.y, below(lo.z, scene.boxMin.z)};
        v.castMax = {above(hi.x, scene.boxMax.x), above(top + rMax, scene.boxMin.y), above(hi.z, scene.boxMax.z)};
        v.rMax = rMax;
        v.ao = ao;
        v.count = picture.count;
        v.grains = picture.buffer;
        v.skinVertices = picture.skinVertices;
        v.skinIndices = picture.skinIndices;
        v.split = picture.fine;
        v.particleRevision = picture.tick;
        v.ball = ball;
        v.ballRadius = ballRadius;
        return v;
    }
    // Copies the grains for drawing to the buffer that isn't on screen. The next step can start right
    // away, even if there is no time left to draw them in this frame. Returns false if they have to
    // wait because that buffer still holds an earlier picture.
    bool stage() {
        if (editing) return true;
        if (staged.revision) return !stepped;
        stepped = false;
        if (split == 1 && !picture.fine && fineSplit) joinGrains();
        const int buffer = 1 - picture.buffer;
        uint32_t slots = wrapped();
        const SimParams shown = shownParams();
        if (slots && sim.revision(shown, color, slots) != skinRevision) wrap(slots);   // changed without a step
        if (slots && (!skinFits || !renderer->reserve(sim, Renderer::kSkinSlot + buffer, skin.drawBytes()))) {
            skinFits = false;
            skin.release();
            slots = 0;
        }
        if (sim.revision(shown, color, slots) == picture.revision && split == picture.split) return true;
        const bool splitting = splitFor(buffer, slots);
        const uint64_t revision = splitting ? sim.revision() : sim.writeRender(buffer, shown, color, slots);
        if (slots) skin.writeDraw(sim.sharedBuffer(Renderer::kSkinSlot + buffer));
        sim.signal(++tick);
        staged = {revision, tick, splitting ? fine.count() : usedMask & ~slots ? sim.count() : 0, buffer,
                  slots ? skin.vertices() : 0, slots ? 6 * skin.quads() : 0, split, splitting};
        return true;
    }
    bool show() {
        if (!staged.revision) return false;
        picture = std::exchange(staged, {});
        shownFor = 0;
        return true;
    }
    void draw(Renderer& ren) {
        View v = view();
        if (editing) v.particleRevision = UINT64_MAX;
#if !GPU_SEMAPHORES
        sim.await(picture.tick);
#endif
        ren.draw(v, picture.tick, ImGui::GetDrawData());
    }
    // The 3D view, or the whole window without panels
    Area canvas() const {
        const ImVec2 all = ImGui::GetIO().DisplaySize;
        return area.width > 0 ? area : Area{0, 0, all.x, all.y};
    }
    void mouse() {
        ImGuiIO& io = ImGui::GetIO();
        const Area at = canvas();
        if (params.grabbing && !io.MouseDown[0]) { params.grabbing = false; letGo = true; }
        if (!io.WantCaptureMouse) {
            bool pan = io.MouseDown[2] || (io.MouseDown[1] && io.KeyShift);
            View v;
            cam.apply(v);
            float perPx = 2 * cam.dist * std::tan(v.fovY / 2) / at.height;
            if (pan) cam.target = cam.target - v.right * (io.MouseDelta.x * perPx) + v.up * (io.MouseDelta.y * perPx);
            else if (io.MouseDown[1]) cam.orbit(-io.MouseDelta.x * 0.006f, io.MouseDelta.y * 0.006f);
            if (io.MouseWheel && holding) holdHeight = std::clamp(holdHeight + 0.04f * io.MouseWheel, scene.boxMin.y, scene.boxMax.y);
            else if (io.MouseWheel) cam.dist = std::clamp(cam.dist * std::pow(0.88f, io.MouseWheel), 0.15f, 40.0f);
        }
        View v;
        cam.apply(v);
        float ty = std::tan(v.fovY / 2), tx = ty * at.width / at.height;
        Vec3 ray = normalize(v.fwd + v.right * ((2 * (io.MousePos.x - at.x) / at.width - 1) * tx) +
                             v.up * ((1 - 2 * (io.MousePos.y - at.y) / at.height) * ty));
        if (editing) return;
        aim = {v.eye, v.fwd, ray};
        if (ImGui::IsMouseClicked(0) && !io.WantCaptureMouse && player.live) userInteraction = clicked = true;
        if (!io.MouseDown[0]) clicked = holding = params.ball = false;
        useClick();
        dragTool();
    }

    // A click waits for the step that is going on, rather than holding up the view for it.
    void useClick() {
        if (sim.busy()) return;
        if (std::exchange(letGo, false)) sim.grabEnd();
        if (!std::exchange(clicked, false)) return;
        if (tool == Tool::Grab) params.grabbing = sim.grabBegin(aim.eye, aim.ray, grabRadius, &grabHit);
        else {
            Vec3 hit;                      // start on the sand, or on the floor if there is none
            holdHeight = sim.pick(aim.eye, aim.ray, &hit) ? hit.y : scene.boxMin.y;
            if (tool == Tool::Ball) holdHeight += 0.5f * ballRadius;
            holding = newHold = true;
        }
        dragTool();
    }
    void dragTool() {
        if (holding && aim.ray.y < -0.02f) {   // slides on a level plane, the wheel moves it up and down
            holdAt = aim.eye + aim.ray * ((holdHeight - aim.eye.y) / aim.ray.y);
            if (std::exchange(newHold, false)) params.ballTo = holdAt;
        }
        if (params.grabbing) {             // drag in the plane that faces the camera
            float t = dot(grabHit - aim.eye, aim.fwd) / std::max(0.05f, dot(aim.ray, aim.fwd));
            Vec3 p = aim.eye + aim.ray * t;
            p.y = std::max(p.y, scene.boxMin.y);
            params.grabPoint = p;
        }
    }

    // Moves the ball and drops new grains. Runs right before the physics of this frame.
    void applyTool(int steps) {
        if (!holding || !steps) return;
        float dt = steps * params.dt;
        if (tool == Tool::Ball) {
            params.ball = true;
            params.ballRadius = ballRadius;
            params.ballFrom = params.ballTo;
            Vec3 go = holdAt - params.ballFrom;
            float len = std::sqrt(dot(go, go)), most = 4.0f * dt;   // faster would punch through
            params.ballTo = len > most ? params.ballFrom + go * (most / len) : holdAt;
        }
        if (tool == Tool::Pour) {
            const float fall = 1.5f, gap = 2.2f * rMax;   // a layer of grains each time the last one cleared
            std::vector<Vec4> pos, vel;
            std::vector<uint32_t> phase;
            auto rnd = [&] { return std::uniform_real_distribution<float>(0, 1)(rng); };
            for (pourOwed += dt * fall / gap; pourOwed >= 1; pourOwed -= 1) {
                float a = 6.2832f * rnd(), ca = std::cos(a), sa = std::sin(a), y = holdHeight + 0.45f + gap * (float)pourOwed;
                int n = (int)(pourWidth / gap) + 1;
                for (int i = -n; i <= n; ++i)
                    for (int k = -n; k <= n; ++k) {
                        float x = i * gap, z = k * gap;
                        if (x * x + z * z > pourWidth * pourWidth) continue;
                        pos.push_back({holdAt.x + x * ca - z * sa, y, holdAt.z + x * sa + z * ca, rMax * (0.8f + 0.2f * rnd())});
                        vel.push_back({0, -fall, 0, 0});
                        phase.push_back(makePhase(0, 0, rng() & 0xffff));
                    }
            }
            sim.add(pos, vel, phase);
            usedMask |= 1;                 // pours material 0, sand
        }
    }

    // Every scene, switching between small and 2M, with each tool in use at 2M.
    // Level 2 stays 10 s at 2M, level 3 stays 5 s with the heaviest settings.
    int stressAt = -1, stressFrame = 0;
    double stressUntil = 0, timeWanted = 0, timeRun = 0;   // simulated seconds
    bool stress(int level, float fps) {
        const int scenes = (int)Preset::Count;
        const double now = glfwGetTime();
        ++stressFrame;
        if (now >= stressUntil) {
            if (stressAt >= 0) printf("   ok, %.0f fps, %u particles, %u bad, ran at %.0f%% of real time, now %.1f ms per 1/60 s\n", fps, sim.count(),
                                      sim.stats().badParticles, 100 * timeRun / std::max(timeWanted, 1e-9),
                                      sim.stats().gpuMs / std::max(1, sim.stats().gpuSubsteps) * substeps);
            if (++stressAt >= scenes * 2) return false;
            grains = stressAt % 2 ? kStressGrains : 250000;
            preset = (Preset)(stressAt / 2);
            printf("%s at %d ...", presetName(preset), grains);
            fflush(stdout);
            auto t = std::chrono::steady_clock::now();
            restart(false);
            substeps = scene.substeps;
            stressFrame = 0;
            timeWanted = timeRun = 0;
            stressUntil = glfwGetTime() + (grains < kStressGrains ? 0.4 : level == 1 ? 1.0 : level == 2 ? 10.0 : 5.0);
            if (level == 3) {
                substeps = 64;
                speed = 2;
                for (Material& m : params.mat) { m.stick = 1; m.stickBreak = 0.5f; }
            }
            printf(" loaded in %.1f s,", std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
            fflush(stdout);
        } else if (grains == kStressGrains) {
            int f = stressFrame % 240;
            if (f == 8) sim.grabEnd(), params.grabbing = false;
            if (f == 2) { View v; cam.apply(v); params.grabbing = sim.grabBegin(v.eye, v.fwd, 0.3f, &grabHit); params.grabPoint = grabHit; }
            if (f > 10) demo(f < 100 ? 2 : 1, f < 100 ? f : f - 10);
            if (f == 99) holding = false;
        }
        return true;
    }

    // Uses the timeline the way a person would. False once it's done
    int tourAt = 0, tourFrames = 0, tourMark = 0;
    double tourStart = 0, tourWas = 0, tourBake = 0;   // frames per second
    bool tour() {
        ImGuiIO& io = ImGui::GetIO();
        const double now = glfwGetTime(), at = playhead();
        const int newest = timeline.newest(), f = tourFrames++;
        auto need = [&](bool ok, const char* what) {
            if (!ok) fatal("Timeline, step %d: %s. Playhead %.2f, newest %d, %s, %s%s", tourAt, what, at, newest, paused ? "paused" : "playing",
                           player.live ? "live" : "past", player.baking ? ", baking" : "");
        };
        auto next = [&] { ++tourAt; tourFrames = 0; tourStart = now; tourMark = timeline.newest(); tourWas = playhead(); return true; };
        need(noFrames.empty() && warning.empty(), "it isn't kept");
        need(f < 3 || now - tourStart < 20, "takes too long");
        if (!f && !tourAt) tourStart = now;
        switch (tourAt) {
            case 0:                        // simulate
                length = 90;
                if (newest < 25) return true;
                need(player.live && !paused && !sim.showsPast(), "isn't live");
                play();
                return next();
            case 1:                        // paused: a step can finish, but no other one starts
                if (f < 20) { tourMark = newest; tourWas = at; return true; }
                if (f == 20 || f == 30) {
                    const bool low = memory.low;
                    const auto count = sim.count(), starts = sim.starts();
                    const float scale = renderScale;
                    toggleLowMemory();
                    need(memory.low != low && sim.count() == count && sim.starts() == starts && renderScale == scale,
                         "switching memory modes changed the scene");
                }
                if (f < 40) { need(newest == tourMark && at == tourWas, "moved while paused"); return true; }
                stepBack();
                return next();
            case 2:
                if (f < 3) return true;
                need(!player.live && sim.showsPast() && at == std::floor(at) && at <= newest && at >= newest - 1, "didn't go back");
                stepBack();
                need(playhead() == at - 1, "didn't go back again");
                stepForward();
                need(playhead() == at, "didn't go forward");
                pauseAt(timeline.first());
                return next();
            case 3:
                if (f < 3) return true;
                need(at == 0 && sim.showsPast() && newest == tourMark, "isn't at the first frame");
                speed = 2;
                play();
                return next();
            case 4:                        // plays the past and simulates on from there
                if (player.live) {
                    need(newest < tourMark + 5 && !paused, "went live too early");
                    if (newest < tourMark + 5) { tourMark = newest; ++tourAt; tourFrames = 0; }
                } else need(at >= tourWas && !paused && picture.count == sim.count(), "goes backwards");
                tourWas = at;
                return true;
            case 5:
                if (newest < tourMark + 5) return true;
                need(player.live && !sim.showsPast(), "didn't go on");
                speed = 1;
                holds = {{newest + 3, 0.5f}};
                return next();
            case 6:                        // the simulation waits at a hold
                if (newest < holds[0].frame) return true;
                if (player.holdLeft > 0) { need(newest == holds[0].frame && !sim.betweenFrames(), "holds at another frame"); tourWas = -1; return true; }
                if (newest < holds[0].frame + 2) return true;
                need(tourWas == -1 && now - tourStart > 0.5, "didn't hold");
                holds.clear();
                play();
                stepForward();
                return next();
            case 7:                        // finishes the frame it is in
                if (f < 20) return true;
                need(paused && !sim.betweenFrames() && at == newest && newest - tourMark < 3, "didn't finish the frame");
                pauseAt(10);
                bake();
                return next();
            case 8:
                need(at == 10 && !player.live, "the bake moves the playhead");
                if (player.baking) return true;
                need(newest == length, "the bake stopped early");
                tourBake = (newest - tourMark) / (now - tourStart);
                return next();
            case 9:                        // clicks on the track
                if (f == 0) io.AddMousePosEvent(track.x + track.width * 0.5f, track.y + track.height * 0.6f);
                if (f == 2) io.AddMouseButtonEvent(0, true);
                if (f == 5) io.AddMousePosEvent(track.x + track.width * 0.8f, track.y + track.height * 0.6f);
                if (f == 5) need(at == 45, "a click didn't move the playhead");
                if (f == 8) io.AddMouseButtonEvent(0, false);
                if (f < 11) return true;
                need(at == 72 && paused && past.stats.awake <= sim.count(), "dragging didn't move the playhead");
                io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
                loop = true;
                play();
                return next();
            case 10:                       // around once
                if (at >= tourWas) { tourWas = at; return true; }
                need(at < 5 && tourWas > 85 && !player.live, "didn't repeat");
                loop = false;
                return next();
            case 11:
                if (!player.live) return true;
                need(paused && player.ended && newest == length && at == length, "didn't stop at the end");
                play();
                return next();
            case 12:
                if (f < 5) return true;
                need(!player.live && at < 30, "didn't play again");
                resetPlayback();
                paused = true;
                return next();
            case 13:                       // playback can follow a bake
                if (f < 5) return true;
                need(player.live && !newest && !at, "didn't start over");
                bake();
                play();
                return next();
            case 14:
                need(!player.live || !player.baking, "went live during the bake");
                need(at <= newest, "is ahead of the bake");
                if (!player.live) return true;
                need(paused && newest == length && now - tourStart > 1, "didn't follow the bake");
                printf("Timeline OK, %u grains, %.0f MB for %d frames, baked %.0f per second\n", sim.count(), timeline.memory() / 1e6, newest, tourBake);
                return false;
        }
        return false;
    }

    // Clicks the grain box and types into it, the way a person would.
    ImVec2 grainBoxMin, grainBoxMax, loadButton;
    void typeGrains(const char* text, int f) {
        ImGuiIO& io = ImGui::GetIO();
        if (f == 5) io.AddMousePosEvent(grainBoxMin.x + 60, 0.5f * (grainBoxMin.y + grainBoxMax.y));
        if (f == 7) io.AddMouseButtonEvent(0, true);
        if (f == 9) io.AddMouseButtonEvent(0, false);
        if (f == 12) io.AddInputCharactersUTF8(text);
        if (f == 15) io.AddKeyEvent(ImGuiKey_Enter, true);
        if (f == 17) io.AddKeyEvent(ImGuiKey_Enter, false);
        if (f == 19 && pendingGrains) io.AddMousePosEvent(loadButton.x, loadButton.y);
        if (f == 20 && pendingGrains) io.AddMouseButtonEvent(0, true);
        if (f == 21) io.AddMouseButtonEvent(0, false);
    }

    void demo(int which, int f) {          // scripted mouse for offscreen tests
        float h = scene.boxMax.x, t = (f - 90) / 60.0f;
        if (which == 3) {
            View v;
            cam.apply(v);
            if (f == 60) params.grabbing = sim.grabBegin(v.eye, v.fwd, 0.25f * h, &grabHit);
            params.grabPoint = grabHit;
            params.grabPoint.y += std::clamp((f - 60) / 60.0f, 0.0f, 1.0f) * 0.5f * h;
            return;
        }
        if (which == 1 && f < 90) return;
        tool = which == 1 ? Tool::Ball : Tool::Pour;
        ballRadius = 0.14f * h;
        holdAt = which == 1 ? Vec3{std::min(-0.9f + 0.8f * t, 0.4f) * h, 0.12f * h, 0.15f * h} : Vec3{0, 0, 0};
        if (which == 1 && f == 90) params.ballTo = holdAt;
        holdHeight = holdAt.y;
        holding = true;
        applyTool(substeps);
    }

    void keys() {
        const ImGuiIO& io = ImGui::GetIO();
        if (io.WantCaptureKeyboard) return;
        if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_S,false)) {
            projectAction(io.KeyShift ? FileAction::SaveAs : FileAction::Save);
            return;
        }
        if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_N,false)) {
            projectAction(FileAction::New);
            return;
        }
        if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_O,false)) {
            projectAction(FileAction::Open);
            return;
        }
        int horizontal = ImGui::IsKeyDown(ImGuiKey_RightArrow) - ImGui::IsKeyDown(ImGuiKey_LeftArrow);
        int vertical = ImGui::IsKeyDown(ImGuiKey_UpArrow) - ImGui::IsKeyDown(ImGuiKey_DownArrow);
        if (horizontal || vertical) {
            // Use wall time so orbit also works while paused. Limit jumps after a stall.
            constexpr float rate = std::numbers::pi_v<float> / 2; // 90 degrees per second
            float angle = rate * std::min(io.DeltaTime, 0.1f);
            cam.orbit(horizontal * angle, vertical * angle);
        }
        for (int i = 0; i < 3; ++i)
            if (ImGui::IsKeyPressed((ImGuiKey)(ImGuiKey_1 + i), false)) tool = (Tool)i;
        if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) play();
        if (ImGui::IsKeyPressed(ImGuiKey_R, false)) resetPlayback();
        if (ImGui::IsKeyPressed(ImGuiKey_Comma)) stepBack();
        if (ImGui::IsKeyPressed(ImGuiKey_Period)) stepForward();
        if (ImGui::IsKeyPressed(ImGuiKey_Home, false)) pauseAt(timeline.first());
        if (ImGui::IsKeyPressed(ImGuiKey_End, false)) toNewest();
        if (ImGui::IsKeyPressed(ImGuiKey_B, false)) bake();
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) player.baking = false;
    }

    // ---- around the 3D view: menus, status bar and docked panels

    void dock(float fps) {
        menus();
        statusBar(fps);
        const ImGuiID id = ImGui::GetID("dock");
        const float scale = ui::px(1), was = std::exchange(layoutScale, scale);
        if (std::exchange(resetLayout, false) || !ImGui::DockBuilderGetNode(id)) layout(id);
        else if (was > 0 && was != scale)  // another monitor, or a layout that was saved on one
            for (const auto& node : ImGui::GetCurrentContext()->DockContext.Nodes.Data)
                if (auto* n = static_cast<ImGuiDockNode*>(node.val_p)) n->SizeRef = {n->SizeRef.x * scale / was, n->SizeRef.y * scale / was};
        ImGui::DockSpaceOverViewport(id, nullptr, ImGuiDockNodeFlags_PassthruCentralNode | ImGuiDockNodeFlags_NoDockingOverCentralNode);
        const ImGuiDockNode* middle = ImGui::DockBuilderGetCentralNode(id);
        area = {middle->Pos.x, middle->Pos.y, std::max(middle->Size.x, 1.0f), std::max(middle->Size.y, 1.0f)};
        renderer->setArea(area, !ImGui::IsMouseDown(0));   // not while the edge of a panel is dragged
    }

    void layout(ImGuiID id) {
        showScene = showProperties = showTimeline = true;
        showPerformance = false;
        const ImVec2 size = ImGui::GetMainViewport()->WorkSize;
        ImGui::DockBuilderRemoveNode(id);
        ImGui::DockBuilderAddNode(id, ImGuiDockNodeFlags_DockSpace);
        ImGui::DockBuilderSetNodeSize(id, size);
        // The panels keep a readable width on any screen. The 3D view gets the rest
        const float right = std::clamp(ui::px(330) / size.x, 0.15f, 0.34f), left = std::clamp(ui::px(250) / size.x, 0.11f, 0.26f);
        ImGuiID middle = id;
        const ImGuiID bottom = ImGui::DockBuilderSplitNode(middle, ImGuiDir_Down, std::min(ui::px(128) / size.y, 0.3f), nullptr, &middle);
        const ImGuiID properties = ImGui::DockBuilderSplitNode(middle, ImGuiDir_Right, right, nullptr, &middle);
        ImGuiID list = ImGui::DockBuilderSplitNode(middle, ImGuiDir_Left, left / (1 - right), nullptr, &middle);
        const ImGuiID performance = ImGui::DockBuilderSplitNode(list, ImGuiDir_Down, 0.45f, nullptr, &list);
        ImGui::DockBuilderDockWindow("Scene", list);
        ImGui::DockBuilderDockWindow("Performance", performance);
        ImGui::DockBuilderDockWindow("Properties", properties);
        ImGui::DockBuilderDockWindow("Timeline", bottom);
        ImGui::DockBuilderFinish(id);
    }

    // Keeps the switches of the View menu in the same file as the places of the panels
    void rememberSwitches() {
        ImGuiSettingsHandler h;
        h.TypeName = "Granularity";
        h.TypeHash = ImHashStr(h.TypeName);
        h.UserData = this;
        h.ReadOpenFn = [](ImGuiContext*, ImGuiSettingsHandler* self, const char*) { return self->UserData; };
        h.ReadLineFn = [](ImGuiContext*, ImGuiSettingsHandler*, void* entry, const char* line) {
            App& a = *static_cast<App*>(entry);
            int on, percent;
            if (sscanf_s(line, "Scale=%d", &percent) == 1) a.layoutScale = percent * 0.01f;
            if (sscanf_s(line, "Scene=%d", &on) == 1) a.showScene = on != 0;
            if (sscanf_s(line, "Properties=%d", &on) == 1) a.showProperties = on != 0;
            if (sscanf_s(line, "Timeline=%d", &on) == 1) a.showTimeline = on != 0;
            if (sscanf_s(line, "Playback=%d", &on) == 1) a.resetLayout = true;   // from before there was a timeline
            if (sscanf_s(line, "Performance=%d", &on) == 1) a.showPerformance = on != 0;
            if (sscanf_s(line, "LowMemory=%d", &on) == 1 && (on == 0 || on == 1)) a.lowMemorySetting = on != 0;
        };
        h.WriteAllFn = [](ImGuiContext*, ImGuiSettingsHandler* self, ImGuiTextBuffer* out) {
            const App& a = *static_cast<App*>(self->UserData);
            out->appendf("[%s][View]\nScene=%d\nProperties=%d\nTimeline=%d\nPerformance=%d\nScale=%ld\n", self->TypeName,
                         a.showScene, a.showProperties, a.showTimeline, a.showPerformance, std::lround(100 * a.layoutScale));
            if (a.lowMemorySetting) out->appendf("LowMemory=%d\n", *a.lowMemorySetting);
            out->append("\n");
        };
        ImGui::AddSettingsHandler(&h);
    }

    // Bars and panels need a few frames to find their places
    void settle(float drawMs) {
        for (int i = 0; i < 4; ++i) {
            ImGui_ImplVulkan_NewFrame();
            if (window) ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            dock(0);
            panels(drawMs);
            ImGui::EndFrame();
        }
    }

    void menus() {
        if (!ImGui::BeginMainMenuBar()) return;
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("New", "Ctrl+N")) projectAction(FileAction::New);
            if (ImGui::MenuItem("Open...", "Ctrl+O")) projectAction(FileAction::Open);
            ImGui::Separator();
            if (ImGui::MenuItem("Save", "Ctrl+S")) projectAction(FileAction::Save);
            if (ImGui::MenuItem("Save as...", "Ctrl+Shift+S")) projectAction(FileAction::SaveAs);
            ImGui::Separator();
            if (ImGui::MenuItem("Import mesh...")) pickMesh();
            if (ImGui::MenuItem("Export to Blender...", nullptr, false, !editing)) openExport = true;
            ui::tip(editing ? "Simulate first" : "Saves a render-ready Blender scene with the current camera and materials");
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("View")) {
            bool changed = ImGui::MenuItem("Scene", nullptr, &showScene);
            changed |= ImGui::MenuItem("Properties", nullptr, &showProperties);
            changed |= ImGui::MenuItem("Timeline", nullptr, &showTimeline);
            changed |= ImGui::MenuItem("Performance", nullptr, &showPerformance);
            if (changed) ImGui::MarkIniSettingsDirty();
            ImGui::Separator();
            if (ImGui::MenuItem("Low memory mode", nullptr, memory.low)) toggleLowMemory();
            ui::tip("Use smaller shadows and keep fewer frames in memory. New projects start with 50,000 grains. The current grain count and render scale stay the same.");
            ImGui::Separator();
            if (ImGui::MenuItem("Reset layout")) resetLayout = true;
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Help")) {
            static constexpr const char* controls[][2] = {
                {"Left-drag", "Use the selected tool"}, {"Right-drag, arrow keys", "Orbit"}, {"Middle-drag", "Pan"},
                {"Scroll", "Zoom, or raise a held ball or stream"}, {"1  2  3", "Grab, Push ball, Pour"},
                {"Space", "Play or pause"}, {",  .", "One frame back or forward"}, {"Home  End", "First or newest frame"},
                {"B", "Bake the shot"}, {"R", "Start over"},
                {"Double-click a value", "Type a number"}};
            ui::heading("Controls");
            for (auto& [input, action] : controls) {
                ImGui::TextUnformatted(input);
                ImGui::SameLine(ui::px(170));
                ImGui::TextDisabled("%s", action);
            }
            ImGui::Separator();
#ifdef SAND_AMD
            ImGui::TextDisabled("Granularity %s for AMD GPUs", GRANULARITY_VERSION);
#else
            ImGui::TextDisabled("Granularity %s for NVIDIA GPUs", GRANULARITY_VERSION);
#endif
            ImGui::TextDisabled("%s", GRANULARITY_COPYRIGHT);
            ImGui::TextDisabled("GPLv3. No warranty. See the notices folder.");
            ImGui::EndMenu();
        }
        ImGui::EndMainMenuBar();
    }

    // The first warning that wasn't clicked away. Its key is empty if there is none
    std::pair<std::string, std::string> problem() {
        std::pair<std::string, std::string> first;
        auto warn = [&](const std::string& key, bool on, const std::string& text) {
            if (!on) dismissed.erase(key);
            else if (first.first.empty() && !dismissed.contains(key)) first = {key, text};
        };
        char text[128];
        if (!warning.empty()) first = {"warning", warning};
        const SimStats s = shownStats();
        const bool live = !editing, bad = live && s.badParticles;
        warn("bad", bad, withCommas(s.badParticles) + " grains are invalid or more than 1 km away. Try Reset.");
        warn("room", live && !sim.room() && (tool == Tool::Pour || !run.streams.empty()),
             custom ? "Particle limit reached. Reset to refill." : "Grain limit reached. Press Reset.");
        for (const ParticleStream& stream : run.streams) {
            const size_t i = stream.source - 1;
            const bool capped = live && i < editor.setup.objects.size() && stream.rate < uint32_t(editor.setup.objects[i].rate);
            warn("flow" + std::to_string(i), capped, !capped ? "" : editor.label(int(i)) + ": flow capped at " + withCommas(stream.rate) +
                 " grains per second. Widen the outlet or increase launch speed.");
        }
        int weak = 0;
        while (weak < scene.matCount && !((usedMask >> weak & 1) && params.mat[weak].weakened(1.0f / (60 * substeps), rMax))) ++weak;
        const bool tooWeak = live && weak < scene.matCount;
        warn("sticky", tooWeak, tooWeak ? std::string(scene.matName[weak]) + " needs a higher Quality under World to reach full stickiness." : "");
        warn("surfaces", wrappable() && !skinFits, "Not enough graphics memory for surfaces. Try fewer grains.");
        const bool splitting = live && fineSplit == split && split > 1, all = splitting && fineMost && picture.count;
        warn("split memory", splitting && !fineMost, "Not enough graphics memory for upres.");
        warn("split", all && !picture.fine, "This scene has too many grains for upres.");
        snprintf(text, sizeof text, "Upres is at %dx. More would be too many grains to draw.", fine.each());
        warn("split less", all && picture.fine && fine.each() < split, text);
        // This one can come and go all the time. It has to last, and once dismissed it stays away until the next scene
        if (!live || paused || clock.rate >= 0.97f) smoothAt = ImGui::GetTime();
        snprintf(text, sizeof text, "Too heavy for real time. Running at %.*f%% of this speed.", clock.rate < 0.01f ? 2 : clock.rate < 0.1f ? 1 : 0, 100 * clock.rate);
        if (ImGui::GetTime() - smoothAt > 1.5) warn("heavy", true, text);
        return first;
    }

    void statusBar(float fps) {
        const float height = ImGui::GetFrameHeight();
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {ui::px(10), 0});
        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImGui::GetStyleColorVec4(ImGuiCol_MenuBarBg));
        const bool open = ImGui::BeginViewportSideBar("##status", ImGui::GetMainViewport(), ImGuiDir_Down, height,
                                                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking);
        ImGui::PopStyleColor();
        ImGui::PopStyleVar();
        if (open) {
            const SimStats s = shownStats();
            const bool bad = !editing && s.badParticles, slow = !editing && mapped;
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float r = ui::px(4);
            ImGui::BeginGroup();
            ImGui::GetWindowDrawList()->AddCircleFilled({p.x + r, p.y + height * 0.5f}, r, ImGui::GetColorU32(bad ? ui::kBad : slow ? ui::kWarn : ui::kGood));
            ImGui::Dummy({2 * r, height});
            ImGui::SameLine(0, ui::px(7));
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(renderer->deviceName());
            ImGui::EndGroup();
            ui::tip(slow ? "This graphics card runs the simulation. The scene doesn't fit in its memory, so part of it is in system RAM and playback is slow."
                         : "This graphics card runs the simulation.");
            auto item = [](const ImVec4& color, const std::string& text) {
                ImGui::SameLine(0, ui::px(22));
                ImGui::TextColored(color, "%s", text.c_str());
            };
            const ImVec4 plain = ImGui::GetStyleColorVec4(ImGuiCol_Text);
            if (!editing) {
                item(plain, withCommas(sim.count()) + " grains");
                item(plain, withCommas(std::min(s.awake, sim.count())) + " moving");
            }
            if (fps > 0) item(plain, std::to_string(std::lround(fps)) + " fps");
            if (ImGui::GetTime() < statusUntil) item(ui::kGood, projectStatus);
            if (const auto [key, text] = problem(); !key.empty()) {
                // Comes last, but in a narrow window it covers the numbers instead of falling off the edge
                ImGui::SameLine(0, ui::px(22));
                const ImVec2 size = ImGui::CalcTextSize(text.c_str());
                const float end = ImGui::GetWindowWidth() - ui::px(12);
                const float from = std::max(0.0f, std::min(ImGui::GetCursorPosX(), end - std::min(size.x, ui::px(420))));
                ImGui::SetCursorPosX(from);
                const float top = ImGui::GetStyle().FramePadding.y, width = std::min(size.x, end - from);
                const ImVec2 at = ImGui::GetCursorScreenPos(), to(at.x + width, at.y + top + size.y);
                ImDrawList* d = ImGui::GetWindowDrawList();
                d->AddRectFilled({at.x - ui::px(8), at.y}, {at.x + end - from + ui::px(12), at.y + height}, ImGui::GetColorU32(ImGuiCol_MenuBarBg));
                if (ImGui::InvisibleButton("warning", {width, height})) {
                    if (key == "warning") warning.clear(); else dismissed.insert(key);
                }
                ui::tip((text + "\n\nClick to dismiss.").c_str());
                ImGui::PushStyleColor(ImGuiCol_Text, ui::kWarn);
                ImGui::RenderTextEllipsis(d, {at.x, at.y + top}, to, to.x, to.x, text.c_str(), nullptr, &size);
                ImGui::PopStyleColor();
            }
        }
        ImGui::End();
    }

    void pickMesh() {
        try { importMesh(chooseMesh(window)); }
        catch (const std::exception& e) { warning = e.what(); }
    }
    void addEmitter() {
        editor.addNozzle();
        editParticles();
        userInteraction = true;
        sel = {Selection::Object, editor.selected};
    }

    // ---- panels

    // Everything but the bars. The mouse has been used in the 3D view by now
    void panels(float drawMs) {
        const int objects = (int)editor.setup.objects.size();
        if ((sel.kind == Selection::Material && (editing || sel.index >= scene.matCount || !(usedMask >> sel.index & 1))) ||
            (sel.kind == Selection::Object && (!custom || sel.index >= objects))) sel = {};
        if (sel.kind == Selection::Object) editor.selected = sel.index;
        if (showScene) scenePanel();
        if (showProperties) propertiesPanel();
        if (showTimeline) timelinePanel();
        if (showPerformance) performancePanel(drawMs);
        toolbar();
        if (custom) editor.overlay(view(), canvas(), editing, sel.kind == Selection::Object);
        hint();
        // Only changed values count as an edit, not a selection, a moved panel or an open menu
        if (ui::takeEdits()) userInteraction = true;
        dialogs();
        ui::takeEdits();
    }

    static bool beginPanel(const char* name, bool* open) {
        ImGuiWindowClass plain;            // the tab has a button to close it already
        plain.DockNodeFlagsOverrideSet = ImGuiDockNodeFlags_NoCloseButton;
        ImGui::SetNextWindowClass(&plain);
        ImGui::SetNextWindowSize({ui::px(300), ui::px(260)}, ImGuiCond_FirstUseEver);
        const bool shown = ImGui::Begin(name, open);
        if (!*open) ImGui::MarkIniSettingsDirty();
        // A panel pulled loose is as long as the side it came from, so it would hang off the window
        bool* docked = ImGui::GetStateStorage()->GetBoolRef(ImGui::GetID("docked"));
        if (*docked && !ImGui::IsWindowDocked()) {
            const ImVec2 size = ImGui::GetWindowSize();
            ImGui::SetWindowSize({std::min(size.x, ui::px(420)), std::min(size.y, ui::px(360))});
        }
        *docked = ImGui::IsWindowDocked();
        return shown;
    }

    void scenePanel() {
        if (!beginPanel("Scene", &showScene)) { ImGui::End(); return; }
        if (ImGui::Button("Add")) ImGui::OpenPopup("add");
        ImGui::SetNextWindowPos({ImGui::GetItemRectMin().x, ImGui::GetItemRectMax().y + ui::px(2)});
        if (ImGui::BeginPopup("add")) {
            if (ImGui::MenuItem("Import mesh...")) pickMesh();
            ui::tip("An OBJ or STL. You can also drop a file here");
            if (ImGui::MenuItem("Emitter")) addEmitter();
            ui::tip("A round outlet that releases grains. Rotate it to aim the stream");
            ImGui::EndPopup();
        }
        if (!ImGui::BeginTable("list", 1, ImGuiTableFlags_ScrollY | ImGuiTableFlags_NoPadOuterX)) { ImGui::End(); return; }
        Selection next = sel;
        int remove = -1;
        auto line = [&](Selection what, int depth, ui::Icon icon, const std::string& name, const char* kind = nullptr, const float* color = nullptr) {
            ImGui::PushID(what.kind * 1000 + what.index);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            const float height = ImGui::GetFrameHeight(), width = ImGui::GetContentRegionAvail().x;
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const bool chosen = sel == what;
            if (chosen) ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
            if (ImGui::Selectable("##row", chosen, ImGuiSelectableFlags_SpanAllColumns, {0, height})) next = what;
            if (chosen) ImGui::PopStyleColor();
            if (what.kind == Selection::Object && ImGui::BeginPopupContextItem("menu")) {
                next = what;
                if (ImGui::MenuItem("Remove")) remove = what.index;
                ImGui::EndPopup();
            }
            ImDrawList* d = ImGui::GetWindowDrawList();
            const float size = ui::px(11), x = p.x + ui::px(6 + 16.0f * depth), from = x + size + ui::px(7), y = p.y + (height - ImGui::GetFontSize()) * 0.5f;
            const ImU32 mark = color ? ImGui::GetColorU32({color[0], color[1], color[2], 1}) : chosen ? ImGui::GetColorU32(ui::kAccent) : IM_COL32(150, 156, 164, 255);
            ui::drawIcon(d, icon, {x + size * 0.5f, p.y + height * 0.5f}, size, mark);
            float end = p.x + width - ui::px(6);
            const float text = ImGui::CalcTextSize(name.c_str()).x, note = kind ? ImGui::CalcTextSize(kind).x : 0;
            if (kind && from + text + ui::px(12) + note < end) {
                d->AddText({end - note, y}, ImGui::GetColorU32(ImGuiCol_TextDisabled), kind);
                end -= note + ui::px(12);
            }
            const ImVec2 full(text, ImGui::GetFontSize());
            ImGui::RenderTextEllipsis(d, {from, y}, {end, y + full.y}, end, end, name.c_str(), nullptr, &full);
            if (from + text > end) ui::tip(name.c_str());
            ImGui::PopID();
        };
        line({Selection::Scene}, 0, ui::Icon::Scene, custom ? "Custom scene" : presetName(preset));
        if (!editing)
            for (int i = 0; i < scene.matCount; ++i)
                if (usedMask >> i & 1) line({Selection::Material, i}, 1, ui::Icon::Material, scene.matName[i], nullptr, params.mat[i].color);
        if (custom)
            for (int i = 0; i < (int)editor.setup.objects.size(); ++i) {
                static constexpr ui::Icon icons[] = {ui::Icon::Source, ui::Icon::Emitter, ui::Icon::Collider};
                static constexpr const char* kinds[] = {"Source", "Emitter", "Collider"};
                const ParticleObject& o = editor.setup.objects[i];
                line({Selection::Object, i}, 1, icons[(int)o.role], editor.label(i), o.mesh ? kinds[(int)o.role] : nullptr);
            }
        line({Selection::World}, 0, ui::Icon::World, "World");
        line({Selection::View}, 0, ui::Icon::View, "View");
        ImGui::EndTable();
        ImGui::End();
        sel = next;
        if (remove >= 0) {
            editor.selected = remove;
            removeObject();
        }
    }
    void removeObject() {                  // the selected one
        editor.remove();
        editParticles();
        userInteraction = true;
        sel = {};
    }

    void propertiesPanel() {
        if (beginPanel("Properties", &showProperties)) {
            ImGui::PushID(sel.kind * 1000 + sel.index);
            switch (sel.kind) {
                case Selection::Scene: sceneProperties(); break;
                case Selection::Material: materialProperties(sel.index); break;
                case Selection::Object: objectProperties(); break;
                case Selection::World: worldProperties(); break;
                case Selection::View: viewProperties(); break;
            }
            ImGui::PopID();
        }
        ImGui::End();
    }

    void choosePreset(Preset p) {
        if (custom) {
            // Check before discarding a custom setup. Preset::Count
            // marks the custom scene and has no built-in geometry.
            auto check = planScene(p, grains, budget());
            if (check.problem) { warning = check.problem; return; }
            renderer->setColliders({});
            run = {};
            paused = editing = custom = false;
        }
        userInteraction = true;
        preset = p;
        restart(false);
        substeps = scene.substeps;
    }

    void sceneProperties() {
        if (!ui::beginRows("scene")) return;
        ui::row("Preset");
        if (ImGui::BeginCombo("##preset", custom ? "Custom scene" : presetName(preset))) {
            if (ImGui::Selectable("Custom scene", custom) && !custom) editParticles();
            for (int i = 0; i < (int)Preset::Count; ++i)
                if (ImGui::Selectable(presetName((Preset)i), !custom && preset == (Preset)i)) choosePreset((Preset)i);
            ImGui::EndCombo();
        }
        if (custom) {
            if (editor.sceneRows(int(std::min(kMaxIndexedParticles, renderer->grainLimit())))) editParticles();
        } else {
            grainsRow();
            if (pendingGrains) {
                ui::endRows();
                loadQuestion();
                if (!ui::beginRows("more")) return;
            }
        }
        ui::row("Upres", &split, 1, Split::kMost, split > 1 ? "%dx" : "off",
                "Shows each grain as this many small ones, so it looks like far more grains. The physics stay the same and don't take longer.", kLog);
        if (!editing && picture.fine) ui::rowText("Shown as", withCommas(picture.count) + " grains");
        if (!editing && usesDrySand()) {
            int choice = fasterSand;
            static constexpr const char* names[] = {"Realistic", "Faster"};
            static constexpr const char* tips[] = {"Dry sand barely squashes or bounces when it lands. Changing this restarts the scene.",
                                                   "Dry sand is a bit softer and needs half the physics steps. Changing this restarts the scene."};
            ui::row("Dry sand");
            if (ui::segments("dry sand", &choice, names, tips, 2)) setFasterSand(choice != 0);
        }
        if (custom && !editing && !run.streams.empty()) ui::row("Emit grains", &run.emitting, "Turn this off to stop all emitters.");
        if (!editing && !scene.grips.empty())
            ui::row("Pull speed", &pullSpeed, 0.0f, 5.0f, "%.2fx", "How fast the clamps move apart. 0 holds them still.");
        ui::endRows();
    }
    void grainsRow() {
        if (!typingGrains) snprintf(grainText, sizeof grainText, "%s", withCommas(grains).c_str());
        ui::row("Grains");
        const float gap = ImGui::GetStyle().ItemInnerSpacing.x;
        ImGui::SetNextItemWidth(-ImGui::GetFrameHeight() - gap);
        ImGui::InputText("##grains", grainText, sizeof grainText, ImGuiInputTextFlags_AutoSelectAll);
        const bool typed = ImGui::IsItemDeactivatedAfterEdit();
        typingGrains = ImGui::IsItemActive();
        if (!typingGrains) ui::tip("Type a count such as 300k or 1.5M and press Enter. This restarts the scene. More grains can slow playback.");
        grainBoxMin = ImGui::GetItemRectMin();
        grainBoxMax = ImGui::GetItemRectMax();
        if (typed) {
            if (const int n = parseGrains(grainText)) setGrains(n);
            else warning = "Type a number of grains, such as 300k or 1.5M.";
        }
        ImGui::SameLine(0, gap);
        if (ImGui::BeginCombo("##common grains", "", ImGuiComboFlags_NoPreview | ImGuiComboFlags_PopupAlignLeft)) {
            for (int n : {50000, 100000, 250000, 500000, 1000000, 2000000, int(kMaxParticles)})
                if (n <= int(renderer->grainLimit()) && ImGui::Selectable(withCommas(n).c_str(), n == loadedGrains)) setGrains(n);
            ImGui::EndCombo();
        }
    }
    void loadQuestion() {
        ImGui::Dummy({0, ui::px(2)});
        ImGui::TextWrapped("Load %s grains?", withCommas(pendingGrains).c_str());
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        ImGui::TextWrapped("Needs about %.1f GB of graphics memory and %.1f GB of RAM.%s", pendingPlan.gpu / 1e9, pendingPlan.ram / 1e9,
                           pendingPlan.storage.mapped ? " Part of it runs from system RAM, so expect slow playback." : "");
        ImGui::PopStyleColor();
        const float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) / 2;
        const int wanted = pendingGrains;
        const bool load = ui::primary("Load", half);
        loadButton = ImGui::GetItemRectMin();
        loadButton.x += 15;
        loadButton.y += 8;
        ImGui::SameLine();
        if (ImGui::Button("Cancel", {half, 0})) pendingGrains = 0;
        ImGui::Dummy({0, ui::px(2)});
        if (load) loadGrains(wanted);
    }

    void materialProperties(int i) {
        Material& m = params.mat[i];
        const bool linked = linkMask >> i & 1, moves = !(scene.gripped >> i & 1);   // grips move by themselves
        const bool mud = scene.mat[i].model == Model::Mud;    // has its own law between its grains
        if (ui::beginRows("material")) {
            ui::rowColor("Color", m.color);
            if (mud) ui::row("Thickness", &m.yield, 50.0f, 10000.0f, "%.0f Pa",
                             "How hard you have to push before the mud flows. Low is runny and spreads out, high keeps its shape.", kLog);
            else ui::row("Friction", &m.friction, 0.0f, 1.5f, "%.2f");
            if (moves && !linked && !mud)
                ui::row("Rolling resistance", &m.rolling, 0.0f, 1.5f, "%.2f",
                        "How much the shape of the grains keeps them from rolling. 0 is a smooth ball, 0.3 is sand.");
            if (moves) ui::row("Density", &m.density, 0.1f, 10.0f, "%.2f", nullptr, kLog);
            ui::endRows();
        }
        if (!moves) return;
        if (linked && ui::section("Links") && ui::beginRows("links")) {
            ui::row("Stiffness", &m.linkStiffness, 1e3f, 1e9f, "%.1e", "Of the links that hold the grains together.", kLog);
            ui::row("Damping", &m.linkDamping, 0.0f, 0.95f, "%.2f", "How fast the links stop swinging.");
            ui::row("Breaks at", &m.linkBreak, 0.0f, scene.mat[i].model == Model::Flesh ? 4.0f : 1.0f, m.linkBreak > 0 ? "%.3f stretch" : "never",
                    "How far a link can stretch before it breaks.", kLog);
            ui::endRows();
        }
        if (!mud && ui::section("Sticking") && ui::beginRows("stickiness")) {
            ui::row("Stickiness", &m.stick, 0.0f, 1.0f, m.stick > 0 ? "%.2f" : "dry");
            if (m.stick > 0) ui::row("Tears at", &m.stickBreak, 0.005f, 0.5f, "%.3f stretch", nullptr, kLog);
            ui::endRows();
        }
    }

    void objectProperties() {
        ImGui::PushTextWrapPos(0);
        ui::heading(editor.label(editor.selected).c_str());
        ImGui::PopTextWrapPos();
        if (editor.objectRows(editing ? nullptr : &run)) editParticles();
        ImGui::Dummy({0, ui::px(2)});
        if (ImGui::Button("Remove")) removeObject();
    }

    void worldProperties() {
        if (ui::beginRows("world")) {
            ui::row("Gravity", &params.gravity, -5.0f, 25.0f, "%.1f m/s\xC2\xB2");
            ui::row("Floor grip", &params.wallFriction, 0.0f, 1.5f, "%.2f");
            ui::row("Air drag", &params.airDrag, 0.0f, 5.0f, "%.2f");
            ui::endRows();
        }
        if (editing || !ui::section("Simulation") || !ui::beginRows("simulation")) return;   // a new setup picks its own quality
        ImGui::BeginDisabled(custom && !run.streams.empty());
        ui::row("Quality", &substeps, 6, kMaxSubsteps, "%d substeps", "Physics steps per 1/60 s. Too few make sand squash and bounce.", kLog);
        ImGui::EndDisabled();
        ui::row("Rest when still", &params.sleeping, "Grains at rest are skipped until something disturbs them.");
        ui::endRows();
    }

    static constexpr const char* kShow[] = {"Grains", "Surfaces"};
    static constexpr const char* kShowTips[] = {"Show every grain.",
        "Wrap mud and solids in a skin instead of showing their grains. The physics stay the same. Needs Color by set to Material."};
    void showSwitch() {
        int choice = surfaces;
        ImGui::BeginDisabled(color != ColorMode::Material || !skinFits);
        if (ui::segments("show", &choice, kShow, kShowTips, 2)) {
            surfaces = choice != 0;
            userInteraction = true;
        }
        ImGui::EndDisabled();
    }

    void viewProperties() {
        if (ui::beginRows("view")) {
            int c = (int)color;
            if (ui::rowChoice("Color by", &c, "Material\0Speed\0Pressure\0Awake or resting\0")) color = (ColorMode)c;
            if (wrappable()) { ui::row("Show"); showSwitch(); }
            ui::row("Crevice shading", &ao, 0.0f, 2.0f, "%.2f");
            if (custom && !editing && !run.streams.empty()) ui::row("Show emitters", &editor.guides);
            ui::endRows();
        }
        if (!ui::section("Drawing") || !ui::beginRows("drawing")) return;
        ui::row("Render scale", &renderScale, 0.5f, 2.0f, "%.2fx", "Above 1 smooths edges, costs drawing time.");
        ImGui::PushID("vsync");            // belongs to this computer, not to the project
        ui::row("Vsync", "Shows each picture for a whole refresh of the screen, so it never tears.");
        ImGui::Checkbox("##v", &vsync);
        ImGui::PopID();
        ui::endRows();
    }

    void timelinePanel() {
        if (!beginPanel("Timeline", &showTimeline)) { ImGui::End(); return; }
        const float tight = ui::px(2), apart = ui::px(14);
        const double at = playhead();
        const int frame = wholeFrame(at);
        const char* none = noFrames.empty() ? "" : noFrames.c_str();
        auto button = [&](const char* id, ui::Icon icon, const char* text, bool enabled, bool active = false, float width = 0) {
            ImGui::BeginDisabled(!enabled);
            const bool pressed = ui::iconButton(id, icon, enabled || !*none ? text : none, active, width);
            ImGui::EndDisabled();
            ImGui::SameLine(0, tight);
            return pressed;
        };
        const bool ready = !editing || !editor.setup.objects.empty();
        if (button("start", ui::Icon::Start, "First frame (Home)", timeline.on())) pauseAt(timeline.first());
        if (button("back", ui::Icon::Back, "One frame back ( , )", timeline.on())) stepBack();
        if (button("play", paused ? ui::Icon::Play : ui::Icon::Pause, editing ? "Start from this setup (Space)" : !paused ? "Pause (Space)" :
                   player.live && !player.ended ? "Simulate (Space)" : "Play (Space)", ready, !paused, ui::px(44))) play();
        if (button("forward", ui::Icon::Forward, "One frame forward ( . )", ready)) stepForward();
        if (button("end", ui::Icon::End, "The newest frame, where the simulation goes on (End)", timeline.on() && !player.live)) toNewest();
        if (button("loop", ui::Icon::Loop, "Repeat the shot", timeline.on() || editing, loop)) { loop = !loop; userInteraction = true; }

        ImGui::SameLine(0, apart);
        const float width = ui::px(84);
        if (editing) {
            ImGui::BeginDisabled(!ready);
            if (ui::primary("Simulate###bake", width)) play();
            ImGui::EndDisabled();
            ui::tip("Start from this setup (Space)");
        } else if (player.baking) {
            if (ImGui::Button("Cancel###bake", {width, 0})) player.baking = false;
            ui::tip("Stop simulating (Esc). The finished frames stay");
        } else {
            ImGui::BeginDisabled(!timeline.on() || baked());
            if (ui::primary("Bake###bake", width)) bake();
            ImGui::EndDisabled();
            ui::tip(*none ? none : baked() ? "All frames of the shot are there" : "Simulate the rest of the shot as fast as possible, then play it smoothly (B)");
        }
        ImGui::SameLine(0, ui::px(6));
        ImGui::BeginDisabled(editing);
        if (ImGui::Button("Reset")) resetPlayback();
        ImGui::EndDisabled();
        ui::tip("Start over and forget all frames (R)");

        ImGui::SameLine(0, apart);
        ImGui::AlignTextToFramePadding();
        // Keeps its place while the number gets longer
        const float digits = ImGui::CalcTextSize(std::to_string(frame).c_str()).x, start = ImGui::GetCursorPosX(), end = start + std::max(ImGui::CalcTextSize("0000").x, digits);
        ImGui::SetCursorPosX(end - digits);
        ui::heading(std::to_string(frame).c_str());
        ImGui::SameLine(end + ui::px(6));
        ImGui::TextDisabled("/");
        ImGui::SameLine(0, ui::px(5));
        ImGui::SetNextItemWidth(ui::px(52));
        ui::drag("##length", &length, 2, kShortestShot, kLongestShot);
        ui::tip("Frames in the shot, 60 for each second. Bake simulates that many and Repeat goes back from there. Drag it, or double-click to type");
        auto room = [&](float after) {         // for the next item. What doesn't fit is left out
            ImGui::SameLine(0, after);
            return ImGui::GetContentRegionAvail().x;
        };
        const float slider = ui::px(120), label = ImGui::CalcTextSize("Speed").x + ImGui::GetStyle().ItemSpacing.x, clockWidth = ImGui::CalcTextSize("000.000 s").x;
        if (room(ui::px(8)) > clockWidth + slider + 2 * apart) {
            const float x = ImGui::GetCursorPosX();
            ImGui::TextDisabled("%.3f s", at / 60);
            ImGui::SameLine(x + clockWidth);
        }
        if (room(apart) > slider + label + ui::px(110)) {
            ImGui::TextDisabled("Speed");
            ImGui::SameLine();
        }
        ImGui::SetNextItemWidth(std::min(slider, std::max(ImGui::GetContentRegionAvail().x - ui::px(42), ui::px(40))));
        if (ui::slider("##speed", &speed, 0.05f, 2.0f, "%.2fx", kLog))
            for (float nice : {0.1f, 0.25f, 0.5f, 1.0f}) if (std::abs(speed / nice - 1) < 0.05f) speed = nice;
        ui::tip("Slow motion or fast forward");
        Hold* held = timeline.on() ? holdOn(frame) : nullptr;
        if (room(ui::px(10)) > ui::px(30)) {
            if (button("hold", ui::Icon::Hold, held ? "Remove the hold on this frame" : "Hold playback on this frame for a second", timeline.on(), held)) {
                userInteraction = true;
                if (held) holds.erase(holds.begin() + (held - holds.data()));
                else {
                    holds.push_back({frame, 1});
                    std::sort(holds.begin(), holds.end(), [](const Hold& a, const Hold& b) { return a.frame < b.frame; });
                    if (!paused && player.held != frame) { player.held = frame; player.holdLeft = 1; }
                }
                held = holdOn(frame);
            }
            if (held && room(tight) > ui::px(64)) {
                ImGui::SetNextItemWidth(ui::px(60));
                ui::drag("##holdtime", &held->seconds, 0.02f, 0.05f, 60, "%.2f s");
                ui::tip("How long playback stays here");
            }
        }
        if (const float left = room(apart); player.baking && left > ui::px(90)) {
            const std::string text = "Frame " + std::to_string(timeline.newest()) + " of " + std::to_string(length);
            ImGui::ProgressBar(float(timeline.newest()) / length, {std::min(left, ui::px(200)), 0}, text.c_str());
            ImGui::SameLine();
        }
        ImGui::NewLine();
        frameTrack(at);
        ImGui::End();
    }

    // The frames there are, when links broke, how much was moving, holds and the playhead
    void frameTrack(double at) {
        const ImVec2 p = ImGui::GetCursorScreenPos(), size(std::max(ImGui::GetContentRegionAvail().x, 50.0f), std::max(ImGui::GetContentRegionAvail().y, ui::px(38)));
        ImGui::InvisibleButton("track", size);
        track = {p.x + ui::px(8), p.y, size.x - 2 * ui::px(8), size.y};
        ImDrawList* d = ImGui::GetWindowDrawList();
        const float mouse = ImGui::GetIO().MousePos.x, top = p.y + ui::px(17), bottom = p.y + size.y, pad = ui::px(8), left = track.x, span = track.width;
        const int first = std::max(timeline.first(), 0), newest = std::max(timeline.newest(), 0);
        // One shot, or as many as it takes when playing went on
        const int from = first / length * length;
        int shots = 1;
        while (from + int64_t(shots) * length < std::max(double(newest), at)) shots *= 2;
        const double frames = double(shots) * length;
        const auto xOf = [&](double f) { return left + float((f - from) / frames) * span; };
        const auto frameAt = [&](float x) { return from + int(std::lround((x - left) / span * frames)); };
        const ImU32 faint = ImGui::GetColorU32(ImGuiCol_TextDisabled);
        d->AddRectFilled({p.x, top}, {p.x + size.x, bottom}, IM_COL32(24, 25, 27, 255), ui::px(4));
        d->PushClipRect(p, {p.x + size.x, bottom}, true);
        if (timeline.on()) {
            d->AddRectFilled({xOf(first), top}, {xOf(std::max<double>(newest, player.live ? at : 0)), bottom}, IM_COL32(255, 255, 255, 13));
            // A bar for each frame, or for a few of them when they get too thin. Broken links are on a square root scale,
            // so that single cracks show next to an impact
            const auto& activity = timeline.activity();
            const int last = std::min(newest, int(activity.size()) - 1);
            const float step = span / float(frames), floor = bottom - ui::px(6), room = floor - top - ui::px(6);
            const int each = std::max(1, int(std::ceil(ui::px(2) / step)));
            const float wide = each * step;
            struct Bar { float moving = 0, broken = 0; int frame = 0; };
            static std::vector<Bar> bars;
            bars.clear();
            Bar most{1, 1};
            for (int f = first / each * each; f <= last; f += each) {
                Bar bar;
                bar.frame = f;
                int n = 0;
                for (int k = std::max(f, first); k <= std::min(f + each - 1, last); ++k, ++n) {
                    bar.moving += activity[k].moving;
                    bar.broken += activity[k].broken;
                }
                bar.moving /= std::max(n, 1);
                most = {std::max(most.moving, bar.moving), std::max(most.broken, bar.broken)};
                bars.push_back(bar);
            }
            for (const Bar& bar : bars) {
                const float x = xOf(bar.frame - 0.5), x0 = std::max(x, xOf(first)), x1 = std::min(x + wide, xOf(last));
                if (bar.moving > 0) d->AddRectFilled({x0, floor - bar.moving / most.moving * room}, {x1, floor}, IM_COL32(255, 255, 255, 20));
                if (bar.broken <= 0) continue;
                const float h = std::max(2.0f, std::sqrt(bar.broken / most.broken) * room), gap = wide > ui::px(3) ? wide * 0.14f : 0;
                d->AddRectFilled({x0 + gap, floor - h}, {x1 - gap, floor}, IM_COL32(240, 106, 44, 175));
            }
            d->AddRectFilled({xOf(first), bottom - ui::px(3)}, {xOf(newest), bottom - ui::px(1)}, ImGui::GetColorU32(baked() ? ui::kGood : ui::kWarn));
            if (from + frames > length && from < length) d->AddLine({xOf(length), top}, {xOf(length), bottom}, IM_COL32(255, 255, 255, 50));
        }
        int every = 1;
        for (int n : {1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 3000, 6000, 12000, 30000, 60000, 600000})
            if (span / frames * (every = n) > ui::px(42)) break;
        const float tiny = ImGui::GetFontSize() * 0.8f;
        for (int64_t f = (from + every - 1) / every * every; f <= from + frames; f += every) {
            const std::string text = std::to_string(f);
            const float x = xOf(double(f)), wide = ImGui::GetFont()->CalcTextSizeA(tiny, FLT_MAX, 0, text.c_str()).x;
            d->AddLine({x, top - ui::px(4)}, {x, top}, IM_COL32(255, 255, 255, 70));
            d->AddText(ImGui::GetFont(), tiny, {std::min(x + ui::px(2), p.x + size.x - wide), p.y}, faint, text.c_str());
        }
        for (const Hold& h : holds) {
            const float x = xOf(h.frame);
            d->AddLine({x, top}, {x, bottom}, IM_COL32(240, 200, 90, 160), ui::px(1.5f));
            ui::drawIcon(d, ui::Icon::Hold, {x, bottom - ui::px(12)}, ui::px(11), IM_COL32(240, 200, 90, 255));
        }
        if (timeline.on()) {
            const float x = xOf(at);
            const ImU32 color = ImGui::GetColorU32(ui::kAccent);
            d->AddLine({x, top}, {x, bottom}, color, ui::px(2));
            d->AddRectFilled({x - ui::px(5), top - ui::px(7)}, {x + ui::px(5), top + ui::px(2)}, color, ui::px(2));
        } else {
            const char* text = editing ? "Simulate to fill the timeline." : noFrames.c_str();
            const ImVec2 wide = ImGui::CalcTextSize(text);
            d->AddText({p.x + std::max((size.x - wide.x) / 2, pad), (top + bottom - wide.y) / 2}, faint, text);
        }
        d->PopClipRect();
        if (!timeline.on()) return;
        if (ImGui::IsItemActive()) {
            const int f = std::max(frameAt(mouse), first);
            if (f >= newest && !player.baking) paused = true, toNewest();   // where the tools work
            else if (f != wholeFrame(at) || !paused) pauseAt(f);
        } else if (const int f = frameAt(mouse); f >= first && f <= newest && f < int(timeline.activity().size()) && ImGui::BeginItemTooltip()) {
            const Timeline::Activity now = timeline.activity()[f];
            ImGui::Text("Frame %d, %.3f s", f, f / 60.0);
            ImGui::TextDisabled("%s grains moving", withCommas(now.moving).c_str());
            if (now.broken) ImGui::TextDisabled("%s links broke", withCommas(now.broken).c_str());
            ImGui::EndTooltip();
        }
    }
    Area track;                            // on the screen, from its first frame to the last
    static int wholeFrame(double at) { return int(at + 1e-6); }

    void performancePanel(float drawMs) {
        if (beginPanel("Performance", &showPerformance) && ui::beginRows("performance", false)) {
            const SimStats s = shownStats();
            char text[64];
            auto ms = [&](float value) { snprintf(text, sizeof text, "%.1f ms", value); return std::string(text); };
            uint64_t device, host;
            sim.memoryUsage(device, host);
            auto size = [&](uint64_t bytes) { snprintf(text, sizeof text, "%.2f GB", bytes / 1e9); return std::string(text); };
            ui::rowText("Physics", ms(window ? physicsMs : s.gpuMs), "Time per frame that the graphics card simulates");
            ui::rowText("Drawing", ms(drawMs), "Time per frame that the graphics card draws");
            if (memory.low) ui::rowText("Low memory", "On", "Smaller shadows and a shorter timeline. You can still change Grains and Render scale.");
            if (sim.linkCount()) ui::rowText("Links", withCommas(sim.linkCount()) + ", " + withCommas(s.brokenLinks) + " broken", "They hold the grains of solids together");
            ui::rowText("Stuck contacts", withCommas(s.stickyLinks), "Grains that stick to each other");
            ui::rowText("GPU memory", size(device), "Of this simulation");
            ui::rowText("System RAM", host ? size(host) : "Not used", "Used by scenes that don't fit in graphics memory. They play much slower");
            ui::rowText("Timeline", timeline.on() ? size(timeline.memory()) : "Off", "System RAM for past frames. The oldest ones go when it gets too much");
            ui::endRows();
        }
        ImGui::End();
    }

    // Over the top of the 3D view. What doesn't fit in one line goes on in the next
    void toolbar() {
        const float margin = ui::px(10), room = area.width - 2 * margin;
        if (room < ui::px(60)) return;
        ImGui::SetNextWindowPos({area.x + margin, area.y + margin});
        ImGui::SetNextWindowSizeConstraints({0, 0}, {room, std::max(area.height - 2 * margin, 1.0f)});
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
        ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, {1, 1});
        ImGui::PushStyleColor(ImGuiCol_FrameBg, IM_COL32(44, 45, 48, 225));
        ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(44, 45, 48, 225));
        ImGui::Begin("##tools", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                         ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoFocusOnAppearing);
        ImGui::PopStyleVar(2);             // tooltips and lists keep theirs
        float used = 0;
        auto place = [&](float width) {
            width = std::min(width, room);
            if (used > 0 && used + margin + width <= room) { ImGui::SameLine(0, margin); used += margin + width; }
            else used = width;
            ImGui::SetNextItemWidth(width);
        };
        ImGui::BeginDisabled(editing || !player.live);
        static constexpr const char* names[] = {"Grab", "Push ball", "Pour"};
        static constexpr const char* tips[] = {"Drag grains with the left mouse button (1)", "Push a ball through the grains with the left mouse button (2)",
                                               "Hold the left mouse button to pour grains (3)"};
        int t = (int)tool;
        place(ui::segmentsWidth(names, 3));
        if (ui::segments("tool", &t, names, tips, 3)) tool = (Tool)t;
        place(ui::px(130));
        if (tool == Tool::Grab) ui::slider("##grab", &grabRadius, 0.03f, 0.6f, "Size %.2f m");
        if (tool == Tool::Ball) ui::slider("##ball", &ballRadius, 0.04f, 0.6f, "Size %.2f m");
        if (tool == Tool::Pour) ui::slider("##stream", &pourWidth, 0.02f, 0.3f, "Width %.2f m");
        ui::tip(tool == Tool::Grab ? "Radius of what you grab" : tool == Tool::Ball ? "Radius of the ball" : "Radius of the stream");
        ImGui::EndDisabled();
        ImGui::BeginDisabled(editing);
        static constexpr const char* colors[] = {"Color by material", "Color by speed", "Color by pressure", "Awake or resting"};
        place(ui::px(160));
        if (ImGui::BeginCombo("##color", colors[(int)color])) {
            for (int i = 0; i < 4; ++i)
                if (ImGui::Selectable(colors[i], (int)color == i) && (int)color != i) {
                    color = (ColorMode)i;
                    userInteraction = true;
                }
            ImGui::EndCombo();
        }
        if (wrappable()) {
            place(ui::segmentsWidth(kShow, 2));
            showSwitch();
        }
        ImGui::EndDisabled();
        ImGui::End();
        ImGui::PopStyleColor(2);
    }

    // What to do next, at the bottom of the 3D view
    void hint() const {
        const char* text = !player.live ? paused && !player.baking ? "This is an earlier frame. Tools and settings work on the newest one, press End to go there." : "" :
                           !custom ? "" : !editing ? (sim.count() ? "" : run.notice.c_str()) : editor.setup.objects.empty() ? "Drop an OBJ or STL here, or choose Add in the Scene panel." :
                           "Simulate starts from this setup. Right-drag to orbit, middle-drag to pan.";
        const float wrap = area.width - ui::px(44);
        if (!*text || wrap < ui::px(60)) return;
        const ImVec2 size = ImGui::CalcTextSize(text, nullptr, false, wrap), at(area.x + ui::px(18), area.y + area.height - size.y - ui::px(15));
        ImDrawList* d = ImGui::GetBackgroundDrawList();
        d->AddRectFilled({at.x - ui::px(8), at.y - ui::px(5)}, {at.x + size.x + ui::px(8), at.y + size.y + ui::px(5)}, IM_COL32(18, 19, 21, 205), ui::px(5));
        d->AddText(ImGui::GetFont(), ImGui::GetFontSize(), at, ImGui::GetColorU32(ImGuiCol_Text), text, nullptr, wrap);
    }

    static std::string withCommas(uint32_t v) {
        std::string s = std::to_string(v);
        for (int i = (int)s.size() - 3; i > 0; i -= 3) s.insert(i, ",");
        return s;
    }
};

// The monitor plugged into the card that simulates: presenting there avoids copying every
// frame to the other graphics chip. A processor with graphics can be from AMD as well.
static GLFWmonitor* monitorOf(const char* gpu) {
    int n = 0;
    GLFWmonitor** m = glfwGetMonitors(&n);
#ifdef SAND_AMD
    for (const char* name : {gpu, "Radeon"})
#else
    for (const char* name : {"NVIDIA"})
#endif
    for (int i = 0; i < n; ++i) {
        const char* adapter = glfwGetWin32Adapter(m[i]);
        DISPLAY_DEVICEA dd{};
        dd.cb = sizeof dd;
        for (DWORD k = 0; EnumDisplayDevicesA(nullptr, k, &dd, 0); ++k)
            if (!strcmp(dd.DeviceName, adapter) && strstr(dd.DeviceString, name)) return m[i];
    }
    return glfwGetPrimaryMonitor();
}

// Where the panels are is kept beside the crash log
static std::string layoutPath() {
    wchar_t base[32768];
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, 32768);
    if (!n || n >= 32768) return {};
    const std::filesystem::path folder = std::filesystem::path(base) / L"Granularity";
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    const auto path = (folder / L"layout.ini").u8string();
    return ec ? std::string() : std::string(path.begin(), path.end());
}

int wmain(int argc, wchar_t** argv) try {
    auto utf8 = [](const wchar_t* value) {
        int n = WideCharToMultiByte(CP_UTF8, 0, value, -1, nullptr, 0, nullptr, nullptr);
        std::string text(n, 0);
        WideCharToMultiByte(CP_UTF8, 0, value, -1, text.data(), n, nullptr, nullptr);
        text.pop_back();
        return text;
    };
    // --shot file.png --seconds s renders offscreen and exits. The rest works in both modes.
    // --stress 1 switches scenes, grain counts and tools in the window by itself, then quits.
    // --stress 4 exercises a requested count in the live loop, then shrinks it.
    // --stress 5 orbits the camera for --seconds of live playback and prints how long frames took.
    // --stress 6 goes back and forth on the timeline and checks where it ends up.
    // --frame n shows this frame from the past after --seconds (with --shot).
    // --timeline 0 keeps no past frames.
    // --low-memory 1 uses the smaller defaults even on a machine with plenty of memory.
    // --type text types into the grain box (with --shot).
    // --panel 0 leaves everything but the 3D view out of the picture (with --shot).
    // --surfaces 1 shows surfaces instead of grains where a material has one.
    // --demo 1 sweeps the push ball through the scene after 1.5 s, --demo 2 pours at the center,
    // --demo 3 grabs what is in the middle of the picture and lifts it.
    std::string shot, typed, title = "Granularity " GRANULARITY_VERSION;
    std::vector<std::pair<std::filesystem::path,ParticleRole>> imports;
    std::filesystem::path openFile,saveFile;
    BlenderExport output;
    if (argc==2 && !_wcsicmp(std::filesystem::path(argv[1]).extension().c_str(),L".gran")) openFile=argv[1];
    float seconds = 2.0f;
    int width = 1920, height = 1080, preset = 0, grains = 250000, colorMode = 0, demo = 0, stress = 0, split = 1;
    float yaw = 0.6f, pitch = 0.42f, zoom = 1.0f, scale = 1.0f, uiScale = 1.0f;
    bool panel = true, surfaces = false, keepFrames = true;
    bool lowMemory = false, grainsSet = false, scaleSet = false;
    double frame = -1;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = utf8(argv[i]), value = utf8(argv[i+1]);
        const char* v = value.c_str();
        if (k == "--shot") shot = v;
        else if (k == "--export-blend") output.destination=argv[i+1];
        else if (k == "--blender") output.executable=argv[i+1];
        else if (k == "--blend-frames") output.frames=atoi(v);
        else if (k == "--blend-fps") output.fps=atoi(v);
        else if (k == "--blend-mode") output.mode=atoi(v);
        else if (k == "--open-project") openFile=argv[i+1];
        else if (k == "--save-project") saveFile=argv[i+1];
        else if (k == "--source") imports.emplace_back(argv[i+1],ParticleRole::Source);
        else if (k == "--collider") imports.emplace_back(argv[i+1],ParticleRole::Collider);
        else if (k == "--emitter") imports.emplace_back(value=="round" ? L"" : argv[i+1],ParticleRole::Emitter);
        else if (k == "--title") title = v;
        else if (k == "--seconds") seconds = (float)atof(v);
        else if (k == "--preset") preset = std::clamp(atoi(v), 0, (int)Preset::Count - 1);
        else if (k == "--grains") { grains = atoi(v); grainsSet = true; }
        else if (k == "--size") sscanf(v, "%dx%d", &width, &height);
        else if (k == "--yaw") yaw = (float)atof(v);
        else if (k == "--pitch") pitch = (float)atof(v);
        else if (k == "--zoom") zoom = (float)atof(v);
        else if (k == "--scale") { scale = (float)atof(v); scaleSet = true; }
        else if (k == "--low-memory") lowMemory = atoi(v) != 0;
        else if (k == "--ui-scale") uiScale = std::clamp((float)atof(v), 0.5f, 4.0f);
        else if (k == "--type") typed = v;
        else if (k == "--panel") panel = atoi(v) != 0;
        else if (k == "--stress") stress = atoi(v);
        else if (k == "--demo") demo = atoi(v);
        else if (k == "--color") colorMode = atoi(v);
        else if (k == "--timeline") keepFrames = atoi(v) != 0;
        else if (k == "--frame") frame = atof(v);
        else if (k == "--surfaces") surfaces = atoi(v) != 0;
        else if (k == "--split") split = std::clamp(atoi(v), 1, Split::kMost);
        else { fprintf(stderr, "Unknown option %s\n", k.c_str()); return 1; }
    }

    setFatalQuiet(!shot.empty() || stress);
    logUnhandledExceptions();
    Hardware hw;
    hw.require(512ull << 20);              // plus the driver reserve, before the viewer checks the actual scene
    MEMORYSTATUSEX ram{sizeof ram};
    if (!GlobalMemoryStatusEx(&ram)) throw std::runtime_error("Cannot check free memory. Restart Granularity and try again.");
    auto memory = ViewerMemory::detect(hw.total, std::min<uint64_t>(hw.available, unusedGpuMemory()),
                                       ram.ullTotalPhys, std::min(ram.ullAvailPhys, ram.ullAvailPageFile));
    if (!LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32))
        fatal("Windows is missing the Vulkan graphics runtime. Reinstall the " GPU_VENDOR " driver and restart.");
    GLFWwindow* window = nullptr;
    if (shot.empty()) {
        if (!glfwInit()) fatal("Cannot start the display. Check the graphics driver and try a local Windows session.");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        int x, y, w, h;
        glfwGetMonitorWorkarea(monitorOf(hw.gpu.name), &x, &y, &w, &h);
        width = std::min(1920, w * 9 / 10);
        height = std::min(1080, h * 9 / 10);
        window = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
        if (!window) fatal("Cannot open a window. Check the monitor and graphics driver.");
        glfwSetWindowPos(window, x + (w - width) / 2, y + (h - height) / 2 + 12);
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    // Smaller than this and controls would no longer fit
    auto limitSize = [&] { glfwSetWindowSizeLimits(window, int(640 * uiScale), int(360 * uiScale), GLFW_DONT_CARE, GLFW_DONT_CARE); };
    if (window) {
        glfwGetWindowContentScale(window, &uiScale, nullptr);
        limitSize();
    }
    ui::loadFonts(uiScale);
    ui::setScale(uiScale);
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigWindowsMoveFromTitleBarOnly = true;
    const std::string layoutFile = window && !stress ? layoutPath() : "";   // tests always start from the usual layout
    io.IniFilename = layoutFile.empty() ? nullptr : layoutFile.c_str();
    if (window) ImGui_ImplGlfw_InitForVulkan(window, true);

    {
        Renderer ren(window, width, height);
#ifndef SAND_AMD
        if (!Sim::selectDevice(ren.deviceUuid())) fatal("Cannot share graphics memory with %s. Update the NVIDIA driver.", ren.deviceName());
#endif
        auto app = std::make_unique<App>();
#if GPU_SEMAPHORES
        HANDLE sem = ren.semaphoreHandle();
        app->sim.importSemaphore(sem);
        CloseHandle(sem);
#endif
        app->renderer = &ren;
        app->window = window;
        app->title = title;
        app->canMap = hw.gpu.canMapHostMemory;
        app->preset = (Preset)preset;
        app->automaticLowMemory = memory.low;
        app->color = (ColorMode)colorMode;
        app->surfaces = surfaces;
        app->split = split;
        app->keepFrames = keepFrames;
        if (scaleSet) app->renderScale = scale;
        app->rememberSwitches();
        // Read the preference before allocating the first scene. A command-line request is temporary.
        if (io.IniFilename) ImGui::LoadIniSettingsFromDisk(io.IniFilename);
        app->memory.low = lowMemory || app->lowMemorySetting.value_or(memory.low);
        if (!openFile.empty()) {
            ren.prepareShadows(app->memory.shadowSize());
            app->openProject(openFile);
        } else if (imports.empty()) {
            auto load = [&](int count) {
                if (app->renderCapacity) { // a previous attempt ran out of memory partway through loading
                    app->sim.releaseScene();
                    ren.release(app->sim, 0);
                    app->renderCapacity = 0;
                }
                ren.prepareShadows(app->memory.shadowSize());
                app->grains = count;
                app->restart(false);
            };
            if (!grainsSet && app->preset == Preset::SandDrop) {
                const bool startedLow = app->memory.low;
                app->memory.startDefault(load);
                if (!startedLow && app->memory.low) app->lowMemorySetting.reset();
            } else load(grainsSet ? grains : app->memory.grains());
            app->substeps = app->scene.substeps;
        } else {
            ren.prepareShadows(app->memory.shadowSize());
            for (auto& [file,role] : imports) {
                if (file.empty() && role==ParticleRole::Emitter) app->editor.addNozzle();
                else if (!app->editor.addMesh(file,app->warning)) fatal("%s",app->warning.c_str());
                auto& obj=app->editor.setup.objects.back();
                obj.role=role;
                if (role==ParticleRole::Collider) obj.center.y=.55f;
            }
            app->editor.setup.limit=grains;
            app->editParticles();
            if (!app->buildParticles()) fatal("%s",app->warning.c_str());
            app->paused=false;
        }
        if (openFile.empty()) {
            app->cam.yaw = yaw;
            app->cam.pitch = pitch;
            app->cam.dist *= zoom;
        }

        if (window) {
            glfwSetWindowUserPointer(window, app.get());
            glfwSetDropCallback(window, [](GLFWwindow* w, int count, const char** paths) {
                auto* state=static_cast<App*>(glfwGetWindowUserPointer(w));
                for (int i=0; i<count; ++i) state->dropped.push_back(std::filesystem::u8path(paths[i]));
            });
            app->settle(0);
            if (stress < 4) glfwShowWindow(window);
            auto last = std::chrono::steady_clock::now();
            float fps = 60, usual = 1.0f / 60;   // the time between frames, which can be uneven
            int liveFrames = 0;
            std::vector<float> frameMs;
            double liveFor = 0;
            while (!glfwWindowShouldClose(window)) {
                glfwPollEvents();
                // Dialogs and progress waits can pump more drop events.
                if (!app->dropped.empty()) {
                    std::vector<std::filesystem::path> incoming;
                    incoming.swap(app->dropped);
                    for (auto& path:incoming) {
                        if (!_wcsicmp(path.extension().c_str(),L".gran")) {
                            app->projectAction(App::FileAction::Open,path);
                            break;
                        }
                        app->importMesh(path);
                    }
                }
                ren.setVsync(app->vsync);
                ren.setScale(app->renderScale);
                if (ren.beginFrame() < 0) {        // minimized
                    if (app->player.baking) app->bakeFor(50); else glfwWaitEventsTimeout(0.1);
                    last = std::chrono::steady_clock::now(); continue; }
                auto now = std::chrono::steady_clock::now();
                double dt = std::chrono::duration<double>(now - last).count();
                last = now;
                usual += 0.05f * ((float)std::clamp(dt, 1e-4, 0.1) - usual);
                fps = 1 / usual;

                // Another monitor can have another scale
                float shown = uiScale;
                glfwGetWindowContentScale(window, &shown, nullptr);
                if (shown != uiScale) {
                    ui::setScale(uiScale = shown);
                    limitSize();
                }
                ImGui_ImplVulkan_NewFrame();
                ImGui_ImplGlfw_NewFrame();
                ImGui::NewFrame();
                app->dock(fps);
                app->keys();
                app->mouse();
                app->panels(ren.gpuMs());
                ImGui::Render();

                if (stress == 5) {
                    app->cam.orbit(0.01f, 0);
                    if (++liveFrames > 30) { frameMs.push_back(app->pictureMs); liveFor += dt; }   // loading isn't playback
                    if (liveFor >= seconds) {
                        std::sort(frameMs.begin(), frameMs.end());
                        auto at = [&](double q) { return frameMs[size_t(q * (frameMs.size() - 1))]; };
                        printf("%u particles: frames took %.1f ms, 1 in 20 over %.1f ms, 1 in 100 over %.1f ms, at most %.1f ms. "
                               "Drawing %.1f ms, ran at %.3f%% of real time\n", app->sim.count(), at(.5), at(.95), at(.99), at(1),
                               ren.gpuMs(), 100 * app->timeRun / std::max(app->timeWanted, 1e-9));
                        glfwSetWindowShouldClose(window, 1);
                    }
                } else if (stress == 4) {
                    if (++liveFrames == 61) {
                        app->sim.finish();
                        printf("%u particles, %u invalid, %.3f s simulated in %.3f s over 60 live frames, %s\n",
                            app->sim.count(), app->sim.stats().badParticles, app->timeRun, app->timeWanted,
                            app->mapped ? "GPU + RAM" : "GPU");
                        if (app->sim.stats().badParticles || !app->timeRun) fatal("Live playback failed.");
                        app->grains = 50000;
                        app->restart(false);
                    }
                    if (liveFrames == 65) {
                        uint64_t device, host;
                        app->sim.memoryUsage(device, host);
                        if (host || app->loadedGrains != 50000 ||
                            app->renderCapacity != app->memory.renderCapacity(app->sim.count() + app->sim.room()))
                            fatal("Could not release the large scene.");
                        glfwSetWindowShouldClose(window, 1);
                    }
                } else if (stress == 6) {
                    if (!app->tour()) glfwSetWindowShouldClose(window, 1);
                } else if (stress && !app->stress(stress, fps)) glfwSetWindowShouldClose(window, 1);
                app->playFrame(dt);
                app->draw(ren);
            }
        } else {
            // Same work per frame as the window, minus presenting, so the fps printed is real.
            ren.setScale(scaleSet ? scale : app->renderScale);
            app->params.dt = 1.0f / 60.0f / app->substeps;
            ImGui::GetIO().DisplaySize = {(float)width, (float)height};
            const int frames = std::max(1, (int)(seconds * 60));
            float drawMs = 0;
            if (frame >= 0) app->startTimeline();
            if (panel) app->settle(0);
            auto start = std::chrono::steady_clock::now();
            for (int f = 0; f < frames + (frame >= 0); ++f) {
                ren.beginFrame();
                drawMs = ren.gpuMs();
                if (!typed.empty()) app->typeGrains(typed.c_str(), f);
                ImGui_ImplVulkan_NewFrame();
                ImGui::NewFrame();
                if (panel) {
                    app->dock(0);
                    app->panels(drawMs);
                }
                ImGui::Render();
                if (f == frames) {
                    app->pauseAt(frame);
                    app->playPast(0, 0);
                    if (panel) {               // again, now with that frame
                        app->settle(drawMs);
                        ImGui::Render();
                    }
                } else {
                    if (demo) app->demo(demo, f);
                    if (seconds>0 || openFile.empty()) app->simulate(app->substeps);
                    app->stage();
                    app->show();
                }
                app->draw(ren);
            }
            app->sim.finish();
            ren.finish();
            double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            printf("%u particles: %.3f fps over %d frames, each 1/60 s of simulation, %u invalid, %s\n",
                   app->sim.count(), frames / took, frames, app->sim.stats().badParticles, app->mapped ? "GPU + RAM" : "GPU");
            if (app->picture.fine)
                printf("Shown as %u small grains, %d for each one, made in %.2f ms with %.0f MB\n",
                       app->picture.count, app->fine.each(), app->fineMs, app->fine.memory() / 1e6);
            if (app->loadedPreset == Preset::Shatter) {
                uint64_t device, host;
                app->sim.memoryUsage(device, host);
                printf("%u wall bonds, %u broken, %.3f s simulating and drawing, %llu GPU + %llu host solver bytes\n",
                       app->sim.linkCount(), app->sim.stats().brokenLinks, took, device, host);
            }
            if (!output.destination.empty()) {
                app->blender.executable=output.executable.empty() ? BlenderExport::findBlender() : output.executable;
                app->blender.destination=output.destination;
                app->blender.frames=output.frames;
                app->blender.mode=output.mode;
                app->blender.fps=output.fps;
                app->exportScene();
            }
            if (!saveFile.empty()) app->saveProject(saveFile);
            bool ok = ren.savePng(shot);
            if (!ok) fatal("Cannot save the PNG. Check the folder and free disk space.");
            printf("%s %s, drawing %.2f ms%s\n", ok ? "wrote" : "FAILED to write", shot.c_str(), drawMs, ren.copies() ? ", with copies of the grains" : "");
        }
        app->sim.finish();
        if (io.IniFilename) ImGui::SaveIniSettingsToDisk(io.IniFilename);
        io.IniFilename = nullptr;          // the switches in it belong to the app
        app.reset();                       // CUDA lets go of the shared memory first
        if (window) ImGui_ImplGlfw_Shutdown();
    }
    ImGui::DestroyContext();
    if (window) { glfwDestroyWindow(window); glfwTerminate(); }
    return 0;
} catch (const std::bad_alloc&) {
    fatal("Windows ran out of memory. Close other apps and try fewer grains.");
} catch (const std::exception& e) {
    fatal("%s", e.what());
}
