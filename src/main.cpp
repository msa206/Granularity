// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
// Window, camera, mouse and the settings panel.
#include "catalog.h"
#include "fatal.h"
#include "cancel.h"
#include "hardware.h"
#include "progress.h"
#include "renderer.h"
#include "project.h"
#include "export_blender.h"
#include "scene.h"
#include "ui.h"
#include "viewer.h"

#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_WIN32
#define NOMINMAX
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#include <commdlg.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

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
#include <random>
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
// Ctrl+click lets people type into a slider; keep typed values inside its range too.
constexpr ImGuiSliderFlags kClamped = ImGuiSliderFlags_AlwaysClamp, kLogClamped = kClamped | ImGuiSliderFlags_Logarithmic;

// Graphics memory that no app is using. CUDA on Windows leaves out what other apps take. If a scene
// needs more than this, Windows keeps moving memory out of the GPU and back, which freezes playback.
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

struct App : ProjectSettings {
    bool holding = false;                  // ball or pour active
    float holdHeight = 0;                  // plane the held tool slides on
    Vec3 holdAt{};                         // where the mouse points on that plane
    Preset loadedPreset = Preset::Count;
    int loadedGrains = 0, pendingGrains = 0;
    char grainText[32] = {};               // the Grains box, while someone types in it
    bool typingGrains = false;
    bool loadedFasterSand = false;
    Renderer* renderer = nullptr;
    GLFWwindow* window = nullptr;
    std::string title;
    uint32_t renderCapacity = kMaxParticles;
    bool mapped = false, canMap = false;
    std::string warning;
    ViewerPlan pendingPlan;
    uint32_t initialMask = 0;
    Scene scene;
    Sim sim;
    bool paused = false, vsync = true, stepOnce = false;
    PlaybackClock clock;
    float physicsMs = 0;
    std::chrono::steady_clock::time_point pictureDone{};
    float pictureMs = 0;                   // between the last two finished pictures
    View drawn;                            // the camera of the last frame
    int refreshRate = 60, refreshAge = 0;
    uint64_t tick = 0;
    struct Picture { uint64_t revision = 0, tick = 0; uint32_t count = 0; int buffer = 0; };
    Picture picture, staged;               // the grains on screen, and those for the next frame
    uint32_t shownStart = 0;
    struct { Vec3 eye, fwd, ray; } aim{};  // under the mouse
    bool clicked = false, letGo = false, newHold = false;
    Vec3 grabHit{};
    float rMax = 0.01f;                    // of the loaded scene
    uint32_t linkMask = 0;   // materials present, materials with links

    ParticleRun run;
    std::filesystem::path projectPath;
    std::string projectStatus;
    double statusUntil=0;
    bool userInteraction=false, fileControlActive=false, openExport=false;
    std::vector<std::filesystem::path> dropped;

    ViewerBudget budget() {
        size_t free, total;
        MEMORYSTATUSEX ram{sizeof(MEMORYSTATUSEX)};
        if (cudaMemGetInfo(&free, &total) != cudaSuccess || !GlobalMemoryStatusEx(&ram))
            throw std::runtime_error("Cannot check free memory. Restart Granularity and try again.");
        uint64_t oldGpu, oldHost;
        sim.memoryUsage(oldGpu, oldHost);
        auto reserve = [](uint64_t bytes, uint64_t margin) { return bytes > margin ? bytes - margin : 0; };
        const uint64_t ours = oldGpu + 32ull * renderCapacity;
        const uint64_t gpu = reserve(std::min<uint64_t>(total, free + ours), std::max<uint64_t>(512ull << 20, total / 12));
        return {
            std::min(gpu, reserve(unusedGpuMemory() + ours, 768ull << 20)),
            reserve(std::min(ram.ullAvailPhys, ram.ullAvailPageFile), std::max<uint64_t>(2ull << 30, ram.ullTotalPhys / 6)),
            oldHost, renderer->grainLimit(), canMap};
    }

    ViewerPlan plan(int requested) { return planScene(preset, requested, budget()); }

    void editParticles() {
        if (!custom) {
            cam = {};
            cam.target = {0, .83f, 0};
            cam.dist = 4.5f;
        }
        if (params.grabbing) sim.grabEnd();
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
        title=std::string(name.begin(),name.end())+" - Granularity " GRANULARITY_VERSION;
        if (window) glfwSetWindowTitle(window,title.c_str());
    }

    // Runs a job on another thread while the window keeps responding. Shows a progress window if it takes
    // a while. Returns false if it was cancelled, which is only possible with a cancel flag.
    std::atomic<bool> cancelJob = false;
    template <class Job>
    bool runJob(const std::function<Progress()>& status, Job job, std::atomic<bool>* cancel = nullptr) {
        if (!window) { job(); return true; }
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("Cannot select the NVIDIA GPU.");
        if (cancel) *cancel = false;
        auto task = std::async(std::launch::async, [&] {
            cancelFlag = cancel;
            if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("Cannot select the NVIDIA GPU.");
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
    bool blendReady=false;
    std::string blendMessage;

    std::filesystem::path chooseBlenderFile(bool destination) {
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
        return runJob(status,[&] { blender.write(sim,std::move(settings),run,scene,camera,mapped); },&cancelJob);
    }

    void exportPanel() {
        if (std::exchange(openExport, false) && window) {
            paused=true;
            stepOnce=false;
            blendReady=false;
            blendMessage.clear();
            if (blender.executable.empty()) blender.executable=BlenderExport::findBlender();
            if (!sim.count()) blender.mode=BlenderExport::FromStart;
            ImGui::OpenPopup("Export to Blender");
        }
        if (!ImGui::BeginPopupModal("Export to Blender",nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return;
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX()+ui::px(420));
        if (!blendReady) {
            ui::row("Export");
            ImGui::SetNextItemWidth(ui::px(280));
            ImGui::Combo("##export",&blender.mode,"Current frame\0Animation from beginning\0Animation from here\0");
            if (blender.mode!=BlenderExport::Still) {
                ui::row("Frames");
                ImGui::SetNextItemWidth(ui::px(130));
                ImGui::InputInt("##frames",&blender.frames,1,24);
                blender.frames=std::clamp(blender.frames,2,10000);
                ImGui::SameLine();
                ImGui::SetNextItemWidth(ui::px(110));
                ImGui::InputInt("FPS",&blender.fps);
                blender.fps=std::clamp(blender.fps,1,120);
                ImGui::Text("%.2f seconds at %d fps",double(blender.frames)/blender.fps,blender.fps);
                ImGui::TextWrapped("%s",blender.mode==BlenderExport::FromStart ?
                    "Reruns the original setup with your current settings. Mouse gestures are not recorded." :
                    "Starts with the particles you see now and simulates forward.");
                if (sim.count()) {
                    double size=12.*sim.count()*blender.frames/1e6;
                    ImGui::Text("Motion file at current count: %.1f MB",size);
                }
                ImGui::TextWrapped("Keep the .blend and .pc2 files together. You can cancel at any time.");
            } else {
                ImGui::TextWrapped("One .blend file with %s particles, a camera, lights and editable materials.",
                                   withCommas(sim.count()).c_str());
            }
            ImGui::Separator();
            if (blender.executable.empty()) ImGui::TextWrapped("Choose Blender 4.5 or newer.");
            else {
                auto folder=blender.executable.parent_path().filename().u8string();
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted(std::string(folder.begin(),folder.end()).c_str());
            }
            ImGui::SameLine();
            if (ImGui::Button("Choose Blender...")) {
                try {
                    auto path=chooseBlenderFile(false);
                    if (!path.empty()) blender.executable=path;
                } catch (const std::exception& e) { blendMessage=e.what(); }
            }
        } else {
            auto name=blender.destination.filename().u8string();
            ImGui::TextWrapped("Saved %s",std::string(name.begin(),name.end()).c_str());
            if (blender.mode!=BlenderExport::Still)
                ImGui::TextWrapped("Keep the .pc2 motion file beside the .blend. Press Space in Blender to play.");
            ImGui::TextWrapped("Press F12 in Blender to render a frame.");
        }
        if (!blendMessage.empty()) ui::note(ui::kWarn,blendMessage.c_str());
        ImGui::Separator();
        if (ImGui::Button(blendReady?"Close":"Cancel",{ui::px(120),0})) ImGui::CloseCurrentPopup();
        ImGui::SameLine();
        ImGui::BeginDisabled(blender.executable.empty());
        if (ui::primary(blendReady?"Open in Blender":"Export...",ui::px(292))) {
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
        ImGui::PopTextWrapPos();
        ImGui::EndPopup();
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
            restart(false,false);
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
        projectStatus=editing ? "Setup opened" : "Opened paused";
    }

    std::filesystem::path chooseProject(bool save) {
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

    enum class FileAction { Open, Save, SaveAs };
    void projectAction(FileAction action,std::filesystem::path path={}) {
        if (!window) return;
        try {
            if (action==FileAction::Open) {
                if (path.empty()) path=chooseProject(false);
                if (path.empty()) return;
                if (custom || !projectPath.empty() || !editor.setup.objects.empty() || userInteraction) {
                    int answer=MessageBoxW(glfwGetWin32Window(window),
                        L"Save the current simulation before opening another project?",
                        L"Granularity",MB_ICONQUESTION|MB_YESNOCANCEL);
                    if (answer!=IDYES && answer!=IDNO) return;
                    if (answer==IDYES) {
                        auto current=projectPath.empty() ? chooseProject(true) : projectPath;
                        if (current.empty() || !saveProject(current)) return;
                    }
                }
                openProject(path);
            } else {
                auto current=action==FileAction::Save ? projectPath : std::filesystem::path();
                if (current.empty()) current=chooseProject(true);
                if (current.empty() || !saveProject(current)) return;
            }
            warning.clear();
            statusUntil=ImGui::GetTime()+3;
        } catch (const std::exception& e) {
            warning=dynamic_cast<const std::bad_alloc*>(&e) ?
                "Not enough memory for this project. Close other apps and try again." : e.what();
            MessageBoxA(glfwGetWin32Window(window),warning.c_str(),"Granularity",MB_ICONWARNING);
        }
    }

    void importMesh(const std::filesystem::path& path) {
        if (editor.addMesh(path, warning)) editParticles();
    }

    void allocate(uint32_t capacity, bool useRam) {
        capacity = std::max(kMaxParticles, capacity);
        if (capacity != renderCapacity || mapped || useRam) sim.releaseScene();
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
        sim.reset();
        if (custom) run.rewind();
        params.grabbing = params.ball = holding = stepOnce = false;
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
        allocate(kMaxParticles, false);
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
            const uint64_t hot = 168ull * limit + 4ull * (cells+1) + 32ull * std::max(kMaxParticles, limit);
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
            if (loadedPreset == Preset::Count) {
                params.gravity = previous.gravity;
                params.wallFriction = previous.wallFriction;
                params.airDrag = previous.airDrag;
                params.sleeping = previous.sleeping;
            }
            for (int i = 0; i < scene.matCount; ++i) {
                scene.mat[i] = params.mat[i] = s.mat[i];
                scene.matName[i] = s.matName[i];
            }
            rMax = setup.radius();
            next.scene = {};
            std::vector<Vec3>().swap(next.colliderFaces);
            run = std::move(next);
            loadedPreset = Preset::Count;
            grains = 250000;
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

    void play(bool singleStep = false) {
        userInteraction=true;
        if (editing && !buildParticles()) return;
        stepOnce = singleStep;
        paused = singleStep || !paused;
    }

    void simulate(int steps, bool live = false) {   // live: sim.work() does the rest
        if (editing || !steps) return;
        if (custom) run.advance(sim, params, steps, substeps, live);
        else if (live) sim.begin(params, steps);
        else sim.step(params, steps);
    }

    // False if the wall needs more memory than planned. Sets `replaced` once the old scene is gone.
    bool load(const ViewerPlan& allocation, bool& replaced) {
        Scene next = buildScene(preset, grains, 7, true, fasterSand);
        if (next.wall.count && next.wall.deviceBytes(next.pos.size()) > allocation.wallBytes) return false;
        stopIfCancelled();
        replaced = true;
        allocate(allocation.storage.capacity, allocation.storage.mapped);
        sim.load(next, false, allocation.storage);
        scene = std::move(next);
        return true;
    }

    // Loads the scene with this many grains. Asks first if it takes very long or a lot of memory.
    void setGrains(int count) {
        pendingGrains = 0;
        warning.clear();
        if (count == loadedGrains) return;
        if (count <= int(kMaxParticles)) {
            grains = count;
            restart(false);
            return;
        }
        pendingPlan = plan(count);
        if (pendingPlan.problem) warning = pendingPlan.problem;
        else pendingGrains = count;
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

    void restart(bool keepCamera, bool canCancel = true) {
        pendingGrains = 0;
        warning.clear();
        grains = std::max(grains, kMinGrains);
        if (preset == loadedPreset && grains == loadedGrains && fasterSand == loadedFasterSand) {
            sim.reset();
        } else {
            const ViewerPlan allocation = plan(grains);
            if (allocation.problem) {
                if (!window || !loadedGrains) throw std::runtime_error(allocation.problem);
                warning = allocation.problem;
                grains = loadedGrains;
                preset = loadedPreset;
                fasterSand = loadedFasterSand;
                return;
            }
            try {
                bool loaded = false, replaced = false;
                auto job = [&] { loaded = load(allocation, replaced); };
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
            loadedFasterSand = fasterSand;
            // Only scene metadata is needed by the panel and camera now.
            std::vector<Vec4>().swap(scene.pos);
            std::vector<Vec4>().swap(scene.vel);
            std::vector<uint32_t>().swap(scene.phase);
            std::vector<Link>().swap(scene.links);
            scene.wall = {};
        }
        usedMask = initialMask;
        params = {};
        std::copy(scene.mat, scene.mat + kMaxMaterials, params.mat);
        holding = false;
        clock = {};
        if (!keepCamera) {
            float w = scene.boxMax.x - scene.boxMin.x;
            cam.target = {0, 0.08f * w, 0};
            cam.dist = 1.55f * w;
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

    // Physics of one displayed frame, in the time that drawing leaves of a smooth one. A step that
    // doesn't fit goes on in the next frames. So a heavy scene plays in slow motion while the view
    // and the panel keep up.
    void playFrame(double realDt) {
        if (refreshAge++ % 120 == 0) refreshRate = windowRefresh();
        clock.tick(realDt, speed);
        timeWanted += paused ? 0 : realDt * speed;
        renderer->waitDrawn();             // from here on the GPU is all ours
        const auto start = std::chrono::steady_clock::now();
        pictureMs = std::chrono::duration<float, std::milli>(start - std::exchange(pictureDone, start)).count();
        auto spent = [&] { return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count(); };
        const Renderer::Cost cost = renderer->cost();
        const float frame = smoothFrameMs(refreshRate, vsync) - 1.5f, redraw = cost.scene + cost.shadow;
        constexpr float least = 2;
        View v;
        cam.apply(v);
        const bool turned = memcmp(&v, &drawn, sizeof v) != 0;
        drawn = v;

        if (std::exchange(shownStart, sim.starts()) != sim.starts()) {   // don't wait for the first step of a new scene
            picture = staged = {};
            stage();
        }
        const bool heavy = sim.busy(), late = show();   // late: finished after the last frame was planned
        const float share = std::max(frame - (late ? redraw : turned ? cost.scene : 0.0f), least);
        const float fresh = late ? share : std::max(frame - redraw, least);   // new grains by then can still be drawn
        float limit = share;
        for (;;) {
            if (sim.busy() && !sim.work(limit - spent())) break;
            useClick();
            const SimStats s = sim.stats();
            if (s.gpuSubsteps) clock.measure(s.gpuMs / s.gpuSubsteps);
            if (spent() < fresh + least) limit = fresh;
            const int steps = limit - spent() > 0.5f ? advance(limit - spent()) : 0;
            if (!steps) break;
            if (steps * clock.perStepMs > limit - spent()) stage();   // the next ones won't be ready in time
            applyTool(steps);
            simulate(steps, true);
        }
        if (!sim.busy()) stage();
        if (!late && spent() < fresh + least) show();
        physicsMs = heavy || sim.busy() ? spent() : sim.stats().gpuMs;
    }
    int advance(float ms) {
        params.dt = 1.0f / 60.0f / substeps;
        if (stepOnce) { stepOnce = false; clock = {}; return substeps; }
        if (paused) { clock = {}; return 0; }
        int run = clock.take(substeps, ms, renderCapacity > kMaxParticles);
        timeRun += run * (double)params.dt;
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
        const SimStats s = sim.stats();
        float top = std::max(s.maxY, params.ball ? params.ballTo.y + ballRadius : 0.0f);
        Vec3 lo = {s.minX - rMax, 0, s.minZ - rMax}, hi = {s.maxX + rMax, 0, s.maxZ + rMax};
        if (params.ball) {
            const Vec3 b = params.ballTo;
            lo = {std::min(lo.x, b.x - ballRadius), 0, std::min(lo.z, b.z - ballRadius)};
            hi = {std::max(hi.x, b.x + ballRadius), 0, std::max(hi.z, b.z + ballRadius)};
        }
        // Follow sand that leaves the scene box in steps, so one rolling grain doesn't make every shadow crawl
        const float step = (scene.boxMax.x - scene.boxMin.x) / 16;
        auto below = [&](float at, float edge) { return at < edge ? edge - std::ceil((edge - at) / step) * step : edge; };
        auto above = [&](float at, float edge) { return at > edge ? edge + std::ceil((at - edge) / step) * step : edge; };
        v.castMin = {below(lo.x, scene.boxMin.x), scene.boxMin.y, below(lo.z, scene.boxMin.z)};
        v.castMax = {above(hi.x, scene.boxMax.x), std::clamp(top + 0.1f, scene.boxMin.y + 0.1f, scene.boxMax.y + 1.0f),
                     above(hi.z, scene.boxMax.z)};
        v.rMax = rMax;
        v.ao = ao;
        v.count = picture.count;
        v.grains = picture.buffer;
        v.particleRevision = picture.revision;
        v.ball = params.ballTo;
        v.ballRadius = params.ball ? ballRadius : 0.0f;
        return v;
    }
    // Copies the grains for drawing to the buffer that isn't on screen. The next step can start right
    // away, even if there is no time left to draw them in this frame.
    void stage() {
        if (editing) return;
        const int buffer = 1 - picture.buffer;
        const uint64_t revision = sim.writeRender(buffer, params, color);
        if (revision == picture.revision || revision == staged.revision) return;
        sim.signal(++tick);
        staged = {revision, tick, sim.count(), buffer};
    }
    bool show() {
        if (!staged.revision) return false;
        picture = std::exchange(staged, {});
        return true;
    }
    void draw(Renderer& ren) {
        View v = view();
        if (editing) v.particleRevision = UINT64_MAX;
        ren.draw(v, picture.tick, ImGui::GetDrawData());
    }
    void mouse() {
        ImGuiIO& io = ImGui::GetIO();
        if (params.grabbing && !io.MouseDown[0]) { params.grabbing = false; letGo = true; }
        if (!io.WantCaptureMouse) {
            bool pan = io.MouseDown[2] || (io.MouseDown[1] && io.KeyShift);
            View v;
            cam.apply(v);
            float perPx = 2 * cam.dist * std::tan(v.fovY / 2) / io.DisplaySize.y;
            if (pan) cam.target = cam.target - v.right * (io.MouseDelta.x * perPx) + v.up * (io.MouseDelta.y * perPx);
            else if (io.MouseDown[1]) cam.orbit(-io.MouseDelta.x * 0.006f, io.MouseDelta.y * 0.006f);
            if (io.MouseWheel && holding) holdHeight = std::clamp(holdHeight + 0.04f * io.MouseWheel, scene.boxMin.y, scene.boxMax.y);
            else if (io.MouseWheel) cam.dist = std::clamp(cam.dist * std::pow(0.88f, io.MouseWheel), 0.15f, 40.0f);
        }
        View v;
        cam.apply(v);
        float ty = std::tan(v.fovY / 2), tx = ty * io.DisplaySize.x / io.DisplaySize.y;
        Vec3 ray = normalize(v.fwd + v.right * ((2 * io.MousePos.x / io.DisplaySize.x - 1) * tx) +
                             v.up * ((1 - 2 * io.MousePos.y / io.DisplaySize.y) * ty));
        if (editing) return;
        aim = {v.eye, v.fwd, ray};
        if (ImGui::IsMouseClicked(0) && !io.WantCaptureMouse) userInteraction = clicked = true;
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
        if (ImGui::IsKeyPressed(ImGuiKey_Period)) play(true);
    }

    void menus(const char* gpu) {
        fileControlActive = false;
        if (!ImGui::BeginMenuBar()) return;
        const bool file = ImGui::BeginMenu("File");
        // Opening a project from a fresh start shouldn't count as an edit
        fileControlActive = file || ImGui::IsItemActive();
        if (file) {
            if (ImGui::MenuItem("Open...", "Ctrl+O")) projectAction(FileAction::Open);
            if (ImGui::MenuItem("Save", "Ctrl+S")) projectAction(FileAction::Save);
            if (ImGui::MenuItem("Save As...", "Ctrl+Shift+S")) projectAction(FileAction::SaveAs);
            ImGui::Separator();
            if (ImGui::MenuItem("Import mesh...")) pickMesh();
            if (ImGui::MenuItem("Export to Blender...", nullptr, false, !editing)) openExport = true;
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Help")) {
            static constexpr const char* controls[][2] = {
                {"Left drag", "Use the selected tool"}, {"Right drag, arrow keys", "Orbit"}, {"Middle drag", "Pan"},
                {"Scroll", "Zoom, or raise a held ball or stream"}, {"1  2  3", "Grab, Push ball, Pour"},
                {"Space", "Play or pause"}, {".", "One step"}, {"R", "Reset"}};
            ui::heading("Controls");
            for (auto& [input, action] : controls) {
                ImGui::TextUnformatted(input);
                ImGui::SameLine(ui::px(190));
                ImGui::TextDisabled("%s", action);
            }
            ImGui::Separator();
            ImGui::TextDisabled("%s", gpu);
            ImGui::TextDisabled("%s", GRANULARITY_COPYRIGHT);
            ImGui::TextDisabled("GPLv3. No warranty. See the notices folder.");
            ImGui::EndMenu();
        }
        ImGui::EndMenuBar();
    }

    void pickMesh() {
        userInteraction = true;
        try { importMesh(chooseMesh(window)); }
        catch (const std::exception& e) { warning = e.what(); }
    }

    void scenePanel() {
        ui::row("Scene");
        if (ImGui::BeginCombo("##scene", custom ? "Custom scene" : presetName(preset))) {
            if (ImGui::Selectable("Custom scene", custom) && !custom) editParticles();
            for (int i = 0; i < (int)Preset::Count; ++i) {
                if (ImGui::Selectable(presetName((Preset)i), !custom && preset == (Preset)i)) {
                    if (custom) {
                        // Check before discarding a custom setup. Preset::Count
                        // marks the custom scene and has no built-in geometry.
                        auto check = planScene((Preset)i, grains, budget());
                        if (check.problem) { warning = check.problem; continue; }
                        renderer->setColliders({});
                        run = {};
                        paused = editing = custom = false;
                    }
                    userInteraction=true;
                    preset = (Preset)i;
                    restart(false);
                    substeps = scene.substeps;
                }
            }
            ImGui::EndCombo();
        }
        if (!custom) {
            if (!typingGrains) snprintf(grainText, sizeof grainText, "%s", withCommas(grains).c_str());
            ui::row("Grains");
            ImGui::SetNextItemWidth(-ImGui::GetFrameHeight());
            ImGui::InputText("##grains", grainText, sizeof grainText, ImGuiInputTextFlags_AutoSelectAll);
            const bool typed = ImGui::IsItemDeactivatedAfterEdit();
            typingGrains = ImGui::IsItemActive();
            if (!pendingGrains && warning.empty() && !typingGrains)
                ImGui::SetItemTooltip("Type a count such as 300k or 1.5M and press Enter.\nThis restarts the scene. More grains can slow playback.");
            grainBoxMin = ImGui::GetItemRectMin();
            grainBoxMax = ImGui::GetItemRectMax();
            if (typed) {
                if (const int n = parseGrains(grainText)) setGrains(n);
                else warning = "Type a number of grains, such as 300k or 1.5M.";
            }
            ImGui::SameLine(0, 0);
            if (ImGui::BeginCombo("##common grains", "", ImGuiComboFlags_NoPreview | ImGuiComboFlags_PopupAlignLeft)) {
                for (int n : {50000, 100000, 250000, 500000, 1000000, 2000000, int(kMaxParticles)})
                    if (n <= int(renderer->grainLimit()) && ImGui::Selectable(withCommas(n).c_str(), n == loadedGrains)) setGrains(n);
                ImGui::EndCombo();
            }
            if (pendingGrains) {
                ImGui::Text("Load %s grains?", withCommas(pendingGrains).c_str());
                ImGui::TextDisabled("Needs about %.1f GB GPU and %.1f GB RAM", pendingPlan.gpu / 1e9, pendingPlan.ram / 1e9);
                if (pendingPlan.storage.mapped) ImGui::TextDisabled("Uses system RAM. Expect slow playback.");
                const float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) / 2;
                if (ui::primary("Load scene", half)) { grains = pendingGrains; restart(false); }
                loadButton = ImGui::GetItemRectMin();
                loadButton.x += 15;
                loadButton.y += 8;
                ImGui::SameLine();
                if (ImGui::Button("Cancel", {half, 0})) pendingGrains = 0;
            }
        }
        if (!editing && usesDrySand()) {
            int choice = fasterSand;
            static constexpr const char* names[] = {"Realistic", "Faster"};
            ui::row("Dry sand");
            if (ui::segments("dry sand", &choice, names, 2)) setFasterSand(choice != 0);
            ImGui::SetItemTooltip("Realistic sand barely squashes or bounces when it lands.\nFaster is a bit softer and needs half the substeps.\nChanging this restarts the scene.");
        }
        if (custom) {
            const float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) / 2;
            if (ImGui::Button("Import mesh...", {half, 0})) pickMesh();
            ImGui::SetItemTooltip("Add an OBJ or STL. You can also drop a file here.");
            ImGui::SameLine();
            if (ImGui::Button("+ Emitter", {half, 0})) { editor.addNozzle(); editParticles(); }
            ImGui::SetItemTooltip("Add a round outlet. Rotate it to aim the stream.");
        }
        if (!warning.empty()) ui::note(ui::kWarn, warning.c_str());
        if (ImGui::GetTime() < statusUntil) ui::note(ui::kGood, projectStatus.c_str());
    }

    void playbackPanel() {
        const float gap = ImGui::GetStyle().ItemSpacing.x, space = ImGui::GetContentRegionAvail().x - 2 * gap;
        ImGui::BeginDisabled(editing && editor.setup.objects.empty());
        if (ui::primary(editing ? "Simulate" : paused ? "Play" : "Pause", space * 0.5f)) play();
        ImGui::SetItemTooltip(editing ? "Start from this setup (Space)" : "Play or pause (Space)");
        ImGui::SameLine();
        if (ImGui::Button("Step", {space * 0.25f, 0})) play(true);
        ImGui::SetItemTooltip("Advance one frame ( . )");
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(editing);
        if (ImGui::Button("Reset", {space * 0.25f, 0})) resetPlayback();
        ImGui::SetItemTooltip("Back to the start (R)");
        ImGui::EndDisabled();
        if (editing) {
            if (!editor.setup.objects.empty()) ImGui::TextDisabled("Simulate starts from this setup.");
            return;
        }
        ui::row("Speed");
        ImGui::SliderFloat("##speed", &speed, 0.05f, 2.0f, "%.2fx", kLogClamped);
        if (clock.rate < 0.97f && !paused) {
            char text[96];
            snprintf(text, sizeof text, "Too heavy for real time. Running at %.*f%% of this speed.", clock.rate < 0.01f ? 2 : clock.rate < 0.1f ? 1 : 0, 100 * clock.rate);
            ui::note(ui::kWarn, text);
        }
    }

    void toolPanel() {
        static constexpr const char* names[] = {"Grab", "Push ball", "Pour"};
        int t = (int)tool;
        ui::heading("Mouse tool");
        if (ui::segments("tool", &t, names, 3)) tool = (Tool)t;
        ImGui::SetItemTooltip("Drag with the left mouse button. Keys 1, 2 and 3 switch tools.");
        ui::row(tool == Tool::Grab ? "Grab size" : tool == Tool::Ball ? "Ball size" : "Stream width");
        if (tool == Tool::Grab) ImGui::SliderFloat("##grab", &grabRadius, 0.03f, 0.6f, "%.2f m", kClamped);
        if (tool == Tool::Ball) ImGui::SliderFloat("##ball", &ballRadius, 0.04f, 0.6f, "%.2f m", kClamped);
        if (tool == Tool::Pour) ImGui::SliderFloat("##stream", &pourWidth, 0.02f, 0.3f, "%.2f m", kClamped);
        if (tool == Tool::Pour && !sim.room()) ui::note(ui::kWarn, "Grain limit reached, press Reset");
    }

    void materialPanel(int i) {
        auto slider = [](const char* label, float* value, float lo, float hi, const char* format, ImGuiSliderFlags flags = kClamped) {
            ui::row(label);
            ImGui::PushID(label);
            ImGui::SliderFloat("##value", value, lo, hi, format, flags);
            ImGui::PopID();
        };
        Material& m = params.mat[i];
        const bool linked = linkMask >> i & 1;
        ui::row("Color");
        ImGui::ColorEdit3("##color", m.color, ImGuiColorEditFlags_NoInputs);
        slider("Friction", &m.friction, 0.0f, 1.5f, "%.2f");
        if (!linked) {
            slider("Rolling resistance", &m.rolling, 0.0f, 1.5f, "%.2f");
            ImGui::SetItemTooltip("How much the shape of the grains keeps them from rolling.\n0 is a smooth ball, 0.3 is sand.");
        }
        slider("Density", &m.density, 0.1f, 10.0f, "%.2f", kLogClamped);
        if (linked) {
            slider("Link stiffness", &m.linkStiffness, 1e3f, 1e9f, "%.1e", kLogClamped);
            slider("Link damping", &m.linkDamping, 0.0f, 0.95f, "%.2f");
            slider("Link breaks at", &m.linkBreak, 0.0f, 1.0f, m.linkBreak > 0 ? "%.3f stretch" : "never", kLogClamped);
        }
        slider("Stickiness", &m.stick, 0.0f, 1.0f, m.stick > 0 ? "%.2f" : "dry");
        if (m.stick > 0) slider("Tears at", &m.stickBreak, 0.005f, 0.5f, "%.3f stretch", kLogClamped);
    }

    void worldPanel() {
        ui::row("Gravity");
        ImGui::SliderFloat("##gravity", &params.gravity, -5.0f, 25.0f, "%.1f", kClamped);
        ui::row("Floor grip");
        ImGui::SliderFloat("##grip", &params.wallFriction, 0.0f, 1.5f, "%.2f", kClamped);
        ui::row("Air drag");
        ImGui::SliderFloat("##drag", &params.airDrag, 0.0f, 5.0f, "%.2f", kClamped);
        ImGui::BeginDisabled(custom && !run.streams.empty());
        ui::row("Quality");
        ImGui::SliderInt("##quality", &substeps, 6, kMaxSubsteps, "%d substeps", kLogClamped);
        ImGui::SetItemTooltip("Physics steps per 1/60 s. Too few make sand squash and bounce.");
        ImGui::EndDisabled();
        for (int i = 0; i < scene.matCount; ++i)
            if ((usedMask >> i & 1) && params.mat[i].weakened(1.0f / (60 * substeps), rMax)) {
                ImGui::TextWrapped("%s needs more substeps to reach full stickiness.", scene.matName[i]);
                break;
            }
        ImGui::Checkbox("Let resting sand sleep", &params.sleeping);
        ImGui::SetItemTooltip("Grains at rest are skipped until something disturbs them.");
    }

    void viewPanel() {
        int c = (int)color;
        ui::row("Color by");
        if (ImGui::Combo("##color by", &c, "Material\0Speed\0Pressure\0Awake or resting\0")) color = (ColorMode)c;
        ui::row("Crevice shading");
        ImGui::SliderFloat("##crevices", &ao, 0.0f, 2.0f, "%.2f", kClamped);
        ui::row("Render scale");
        ImGui::SliderFloat("##render scale", &renderScale, 0.5f, 2.0f, "%.2fx", kClamped);
        ImGui::SetItemTooltip("Above 1 smooths edges, costs drawing time.");
        ImGui::Checkbox("Vsync", &vsync);
    }

    void statusPanel(float fps, float drawMs) {
        const SimStats s = sim.stats();
        if (s.badParticles) {
            char text[96];
            snprintf(text, sizeof text, "%u particles invalid or beyond 1 km, try Reset", s.badParticles);
            ui::note({1, 0.4f, 0.3f, 1}, text);
        }
        if (custom) ImGui::TextDisabled("%s grains", withCommas(sim.count()).c_str());
        else ImGui::TextDisabled("%s grains, %s moving", withCommas(sim.count()).c_str(), withCommas(s.awake).c_str());
        if (sim.linkCount()) ImGui::TextDisabled("%s links, %s broken", withCommas(sim.linkCount()).c_str(), withCommas(s.brokenLinks).c_str());
        if (s.stickyLinks) ImGui::TextDisabled("%s stuck contacts", withCommas(s.stickyLinks).c_str());
        if (fps > 0) ImGui::TextDisabled("%.0f fps, physics %.1f ms, drawing %.1f ms", fps, physicsMs, drawMs);
        else ImGui::TextDisabled("Physics %.1f ms, drawing %.1f ms", s.gpuMs, drawMs);
        if (mapped) ImGui::TextDisabled("Using system RAM for this scene");
    }

    void panel(float fps, float drawMs, const char* gpu) {
        const float margin = ui::px(12), width = ui::px(350);
        ImGui::SetNextWindowPos({margin, margin}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSizeConstraints({width, 0}, {width, std::max(ui::px(160), ImGui::GetIO().DisplaySize.y - 2 * margin)});
        ImGui::Begin(editing ? "Set up particles###panel" : "Granularity " GRANULARITY_VERSION "###panel", nullptr,
                     ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_MenuBar);
        menus(gpu);
        scenePanel();
        ImGui::Separator();
        playbackPanel();
        if (custom) {
            if (!editing && !run.streams.empty()) {
                if (!sim.room()) ui::note(ui::kWarn, "Particle limit reached. Reset to refill.");
                else ImGui::Checkbox("Emit particles", &run.emitting);
            }
            if (!editing && !run.notice.empty()) ImGui::TextWrapped("%s", run.notice.c_str());
            ImGui::Separator();
            if (editor.settings(int(std::min(kMaxIndexedParticles, renderer->grainLimit())), editing ? nullptr : &run)) editParticles();
            if (!editing && !run.streams.empty()) ImGui::Checkbox("Show emitters", &editor.guides);
            editor.overlay(view(), editing);
        }
        ImGui::Separator();
        if (editing) ImGui::TextDisabled("Right drag to orbit, middle drag to pan");
        else {
            toolPanel();
            ImGui::Spacing();
            // Only the first starts open: two or three would push the rest off the screen
            for (int i = 0, open = !custom; i < scene.matCount; ++i) {
                if (!(usedMask >> i & 1)) continue;
                ImGui::PushID(i);
                if (ui::section(scene.matName[i], std::exchange(open, 0))) materialPanel(i);
                ImGui::PopID();
            }
            if (ui::section("World")) worldPanel();
            if (ui::section("View")) viewPanel();
            ImGui::Spacing();
            if (ImGui::Button("Export to Blender...", {-FLT_MIN, 0})) openExport = true;
            ImGui::SetItemTooltip("Save a render-ready Blender scene with the current camera and materials.");
            statusPanel(fps, drawMs);
        }
        exportPanel();
        ImGui::End();
    }

    static std::string withCommas(uint32_t v) {
        std::string s = std::to_string(v);
        for (int i = (int)s.size() - 3; i > 0; i -= 3) s.insert(i, ",");
        return s;
    }
};

// The monitor plugged into the NVIDIA card: presenting there avoids copying every
// frame to the other graphics chip.
static GLFWmonitor* nvidiaMonitor() {
    int n = 0;
    GLFWmonitor** m = glfwGetMonitors(&n);
    for (int i = 0; i < n; ++i) {
        const char* adapter = glfwGetWin32Adapter(m[i]);
        DISPLAY_DEVICEA dd{};
        dd.cb = sizeof dd;
        for (DWORD k = 0; EnumDisplayDevicesA(nullptr, k, &dd, 0); ++k)
            if (!strcmp(dd.DeviceName, adapter) && strstr(dd.DeviceString, "NVIDIA")) return m[i];
    }
    return glfwGetPrimaryMonitor();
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
    // --type text types into the grain box (with --shot).
    // --demo 1 sweeps the push ball through the scene after 1.5 s, --demo 2 pours at the center,
    // --demo 3 grabs what is in the middle of the picture and lifts it.
    std::string shot, typed, title = "Granularity " GRANULARITY_VERSION;
    std::vector<std::pair<std::filesystem::path,ParticleRole>> imports;
    std::filesystem::path openFile,saveFile;
    BlenderExport output;
    if (argc==2 && !_wcsicmp(std::filesystem::path(argv[1]).extension().c_str(),L".gran")) openFile=argv[1];
    float seconds = 2.0f;
    int width = 1920, height = 1080, preset = 0, grains = 250000, colorMode = 0, demo = 0, stress = 0;
    float yaw = 0.6f, pitch = 0.42f, zoom = 1.0f, scale = 1.0f, uiScale = 1.0f;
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
        else if (k == "--grains") grains = atoi(v);
        else if (k == "--size") sscanf(v, "%dx%d", &width, &height);
        else if (k == "--yaw") yaw = (float)atof(v);
        else if (k == "--pitch") pitch = (float)atof(v);
        else if (k == "--zoom") zoom = (float)atof(v);
        else if (k == "--scale") scale = (float)atof(v);
        else if (k == "--ui-scale") uiScale = std::clamp((float)atof(v), 0.5f, 4.0f);
        else if (k == "--type") typed = v;
        else if (k == "--stress") stress = atoi(v);
        else if (k == "--demo") demo = atoi(v);
        else if (k == "--color") colorMode = atoi(v);
        else { fprintf(stderr, "Unknown option %s\n", k.c_str()); return 1; }
    }

    setFatalQuiet(!shot.empty() || stress);
    logUnhandledExceptions();
    Hardware hw;
    hw.require(1024ull << 20);
    if (!LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32))
        fatal("Windows is missing the Vulkan graphics runtime. Reinstall the NVIDIA driver and restart.");
    if (argc == 1 && hw.available < (3ull << 30)) grains = 50000;
    GLFWwindow* window = nullptr;
    if (shot.empty()) {
        if (!glfwInit()) fatal("Cannot start the display. Check the graphics driver and try a local Windows session.");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        int x, y, w, h;
        glfwGetMonitorWorkarea(nvidiaMonitor(), &x, &y, &w, &h);
        width = std::min(1920, w * 9 / 10);
        height = std::min(1080, h * 9 / 10);
        window = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
        if (!window) fatal("Cannot open a window. Check the monitor and graphics driver.");
        glfwSetWindowPos(window, x + (w - width) / 2, y + (h - height) / 2 + 12);
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    if (window) glfwGetWindowContentScale(window, &uiScale, nullptr);
    ui::loadFonts(uiScale);
    ui::setScale(uiScale);
    ImGui::GetIO().IniFilename = nullptr;
    if (window) ImGui_ImplGlfw_InitForVulkan(window, true);

    {
        Renderer ren(window, kMaxParticles, width, height);
        if (!Sim::selectDevice(ren.deviceUuid())) fatal("Cannot share graphics memory with %s. Update the NVIDIA driver.", ren.deviceName());
        auto app = std::make_unique<App>();
        for (int i = 0; i < Renderer::kFrames; ++i) {
            uint64_t bytes;
            void* h = ren.grainBufferHandle(i, &bytes);
            app->sim.importBuffer(i, h, bytes);
            CloseHandle(h);
        }
        HANDLE sem = ren.semaphoreHandle();
        app->sim.importSemaphore(sem);
        CloseHandle(sem);
        app->renderer = &ren;
        app->window = window;
        app->title = title;
        app->canMap = hw.gpu.canMapHostMemory;
        app->preset = (Preset)preset;
        app->grains = grains;
        app->color = (ColorMode)colorMode;
        app->renderScale = scale;
        if (!openFile.empty()) {
            app->openProject(openFile);
        } else if (imports.empty()) {
            app->restart(false);
            app->substeps = app->scene.substeps;
        } else {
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
            if (stress < 4) glfwShowWindow(window);
            auto last = std::chrono::steady_clock::now();
            float fps = 60;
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
                if (ren.beginFrame() < 0) { glfwWaitEventsTimeout(0.1); last = std::chrono::steady_clock::now(); continue; }
                auto now = std::chrono::steady_clock::now();
                double dt = std::chrono::duration<double>(now - last).count();
                last = now;
                fps += 0.05f * ((float)(1.0 / std::max(dt, 1e-4)) - fps);

                // Another monitor can have another scale
                float shown = uiScale;
                glfwGetWindowContentScale(window, &shown, nullptr);
                if (shown != uiScale) ui::setScale(uiScale = shown);
                ImGui_ImplVulkan_NewFrame();
                ImGui_ImplGlfw_NewFrame();
                ImGui::NewFrame();
                app->keys();
                app->mouse();
                // Mark edits after processing the Open button, so a fresh
                // launch can open a project without a redundant prompt.
                app->panel(fps, ren.gpuMs(), ren.deviceName());
                if (ImGui::IsAnyItemActive() && !app->fileControlActive) app->userInteraction=true;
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
                        if (host || app->loadedGrains != 50000 || app->renderCapacity != kMaxParticles)
                            fatal("Could not release the large scene.");
                        glfwSetWindowShouldClose(window, 1);
                    }
                } else if (stress && !app->stress(stress, fps)) glfwSetWindowShouldClose(window, 1);
                app->playFrame(dt);
                app->draw(ren);
            }
        } else {
            // Same work per frame as the window, minus presenting, so the fps printed is real.
            ren.setScale(scale);
            app->params.dt = 1.0f / 60.0f / app->substeps;
            ImGui::GetIO().DisplaySize = {(float)width, (float)height};
            const int frames = std::max(1, (int)(seconds * 60));
            float drawMs = 0;
            auto start = std::chrono::steady_clock::now();
            for (int f = 0; f < frames; ++f) {
                ren.beginFrame();
                drawMs = ren.gpuMs();
                if (!typed.empty()) app->typeGrains(typed.c_str(), f);
                ImGui_ImplVulkan_NewFrame();
                ImGui::NewFrame();
                app->panel(0, drawMs, ren.deviceName());
                ImGui::Render();
                if (demo) app->demo(demo, f);
                if (seconds>0 || openFile.empty()) app->simulate(app->substeps);
                app->stage();
                app->show();
                app->draw(ren);
            }
            app->sim.finish();
            ren.finish();
            double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            printf("%u particles: %.3f fps over %d frames, each 1/60 s of simulation, %u invalid, %s\n",
                   app->sim.count(), frames / took, frames, app->sim.stats().badParticles, app->mapped ? "GPU + RAM" : "GPU");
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
            printf("%s %s, drawing %.2f ms\n", ok ? "wrote" : "FAILED to write", shot.c_str(), drawMs);
        }
        app->sim.finish();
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
