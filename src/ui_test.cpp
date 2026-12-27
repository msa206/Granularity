// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
// Uses the app the way a person would: finds the controls by their names, moves the mouse there, clicks, drags and
// types, and checks what happens. It is the app itself, built with the hooks that Dear ImGui has for tests.
//
//   sand-check-ui [--out folder] [--only test,test] [--window 1] [--show 1] [--size 1600x900] [--random seconds] [--blender blender.exe]
//
// It draws offscreen, so it doesn't need a desktop. --window 1 uses a window, which stays hidden without --show 1.
// The folder gets pictures and controls.txt, with every control that there was in each place. That list has to be the
// same on all graphics cards.
#define wmain appMain
#include "main.cpp"
#undef wmain

#include <cstdarg>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

namespace {
App* app;
Renderer* ren;
GLFWwindow* window;
std::filesystem::path folder, work;        // for the pictures, if there is one, and for files that the tests need
std::ofstream controls;
std::wstring picked;                       // the answer to the next file picker
std::string where;                         // the test that is running
int checks, failures, complaints, pictures;
std::vector<std::string> only;

struct Item {
    ImGuiID id;
    std::vector<ImGuiID> stack;            // the IDs it is in, from its window on
    ImGuiWindow* window;
    std::string place, label;              // the name of the window
    ImRect box, clip;
    ImGuiItemStatusFlags flags;
    bool disabled, listed;
    ImVec2 middle() const { return box.GetCenter(); }
};
std::vector<Item> items;                   // of the last frame
std::unordered_map<ImGuiID, size_t> byId;
std::unordered_map<ImGuiID, std::string> tabs;   // ImGui tells their names first

ImVec2 pointer(-FLT_MAX, -FLT_MAX);
struct Press { ImGuiKey key; bool down; };
std::vector<std::pair<int, bool>> buttons;
std::vector<Press> presses;
std::string typing;
float turning = 0;

void need(bool ok, const char* format, ...);
}

void uiTestAssert(const char* what, int line) {
    if (++complaints <= 20) need(false, "Dear ImGui, line %d: %s", line, what);
}
extern "C" BOOL APIENTRY uiTestPick(LPOPENFILENAMEW dialog) {
    if (picked.empty()) return FALSE;      // cancelled
    wcscpy_s(dialog->lpstrFile, dialog->nMaxFile, std::exchange(picked, {}).c_str());
    return TRUE;
}

void ImGuiTestEngineHook_ItemAdd(ImGuiContext* g, ImGuiID id, const ImRect& box, const ImGuiLastItemData* data) {
    ImGuiWindow* w = g->CurrentWindow;
    if (!w || id == w->ID || id == w->MoveId || id == w->TabId || !w->IDStack.Size || !strcmp(w->Name, "Debug##Default")) return;
    if (const auto old = byId.find(id); old != byId.end()) {
        if (!data || data->ItemFlags & ImGuiItemFlags_AllowDuplicateId || !items[old->second].listed) return;
        if (++complaints <= 20) need(false, "two controls in %s have the same ID, the first one is %s", w->Name, items[old->second].label.c_str());
        return;
    }
    byId[id] = items.size();
    const char* menu = strstr(w->Name, "###Menu_");   // the name of the menu is before it
    const auto tab = tabs.find(id);
    items.push_back({id, {w->IDStack.begin(), w->IDStack.end()}, w, menu ? menu + 1 : w->Name, tab == tabs.end() ? "" : tab->second, box, w->ClipRect, 0,
                     data && data->ItemFlags & ImGuiItemFlags_Disabled, data != nullptr});
}
void ImGuiTestEngineHook_ItemInfo(ImGuiContext*, ImGuiID id, const char* label, ImGuiItemStatusFlags flags) {
    const auto at = byId.find(id);
    if (at == byId.end()) { if (label) tabs[id] = label; return; }
    if (label) items[at->second].label = label;
    items[at->second].flags = flags;
}
void ImGuiTestEngineHook_Log(ImGuiContext*, const char*, ...) {}
const char* ImGuiTestEngine_FindItemDebugLabel(ImGuiContext*, ImGuiID) { return nullptr; }

namespace {
// ---- frames

// One turn of the app's own loop, with the input that waits
void step() {
    ImGuiIO& io = ImGui::GetIO();
    if (window) glfwPollEvents();
    if (!app->dropped.empty()) {
        std::vector<std::filesystem::path> incoming;
        incoming.swap(app->dropped);
        for (auto& path : incoming) {
            if (!_wcsicmp(path.extension().c_str(), L".gran")) { app->projectAction(App::FileAction::Open, path); break; }
            app->importMesh(path);
        }
    }
    ren->setVsync(app->vsync);
    ren->setScale(app->renderScale);
    if (ren->beginFrame() < 0) { Sleep(10); return; }   // minimized
    items.clear();
    byId.clear();
    tabs.clear();
    ImGui_ImplVulkan_NewFrame();
    if (window) ImGui_ImplGlfw_NewFrame();
    else io.DeltaTime = 1 / 60.0f;
    io.AddMousePosEvent(pointer.x, pointer.y);
    for (auto [button, down] : std::exchange(buttons, {})) io.AddMouseButtonEvent(button, down);
    if (const float wheel = std::exchange(turning, 0.0f)) io.AddMouseWheelEvent(0, wheel);
    for (auto [key, down] : std::exchange(presses, {})) io.AddKeyEvent(key, down);
    if (!typing.empty()) io.AddInputCharactersUTF8(std::exchange(typing, {}).c_str());
    ImGui::NewFrame();
    app->dock(60);
    app->keys();
    app->mouse();
    app->panels(ren->gpuMs());
    ImGui::Render();
    app->playFrame(io.DeltaTime);
    app->draw(*ren);
}
void steps(int count) { while (count-- > 0) step(); }
void rest(double seconds) { for (const double end = ImGui::GetTime() + seconds; ImGui::GetTime() < end;) step(); }
template <class Done> bool until(Done done, double seconds = 15) {
    const auto start = std::chrono::steady_clock::now();
    while (!done()) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > seconds) return false;
        step();
    }
    return true;
}

void picture(std::string name) {
    if (folder.empty() || window) return;
    steps(3);
    char number[8];
    snprintf(number, sizeof number, "%02d ", ++pictures);
    // The writer only knows the letters of this PC's language, so it gets a plain name in the current folder
    if (!ren->savePng("picture.png")) { printf("  Cannot save a picture\n"); ++failures; return; }
    std::filesystem::rename("picture.png", folder / (number + name + ".png"));
}

void need(bool ok, const char* format, ...) {
    ++checks;
    if (ok) return;
    char text[512];
    va_list values;
    va_start(values, format);
    vsnprintf(text, sizeof text, format, values);
    va_end(values);
    printf("  FAILED %s: %s\n", where.c_str(), text);
    fflush(stdout);
    static bool taking = false;            // it's called in the middle of a frame too
    if (++failures <= 12 && ImGui::GetCurrentContext() && !ImGui::GetCurrentContext()->WithinFrameScope && !std::exchange(taking, true)) {
        picture("failed, " + where);
        taking = false;
    }
}

// ---- finding controls

ImGuiID hash(const char* name, ImGuiID seed) { return ImHashStr(name, 0, seed); }
ImGuiID hash(int number, ImGuiID seed) { return ImHashData(&number, sizeof number, seed); }

// By its own name, or by that of the row it is in. The number tells the parts of a row apart
bool named(const Item& i, const char* name, int number) {
    if (number < 0 && (i.id == hash(name, i.stack.back()) || i.label == name)) return true;
    for (size_t k = 1; k < i.stack.size(); ++k)
        if (hash(name, i.stack[k - 1]) == i.stack[k] && (number < 0 || (k + 1 < i.stack.size() && hash(number, i.stack[k]) == i.stack[k + 1]))) return true;
    return false;
}
bool in(const Item& i, const char* place) { return !strncmp(i.place.c_str(), place, strlen(place)); }
const Item* find(const char* place, const char* name, int number = -1) {
    for (const Item& i : items) if (in(i, place) && named(i, name, number)) return &i;
    return nullptr;
}
const Item* find(ImGuiID id) {
    const auto at = byId.find(id);
    return at == byId.end() ? nullptr : &items[at->second];
}
const Item* row(int kind, int index = 0) {  // of the list in the Scene panel
    for (const Item& i : items)
        if (in(i, "Scene/") && i.stack.size() > 1 && hash(kind * 1000 + index, i.stack[i.stack.size() - 2]) == i.stack.back()) return &i;
    return nullptr;
}
bool popupOpen(const char* place) {
    for (const auto& p : ImGui::GetCurrentContext()->OpenPopupStack) if (p.Window && strstr(p.Window->Name, place)) return true;
    return false;
}
int popups() { return ImGui::GetCurrentContext()->OpenPopupStack.Size; }
bool shows(const char* name) {
    const ImGuiWindow* w = ImGui::FindWindowByName(name);
    return w && w->WasActive && !w->Hidden;
}

// Names of controls that ImGui itself only knows as "##v" or not at all
std::string nameOf(const Item& i) {
    static constexpr const char* names[] = {
        "Preset", "Upres", "Dry sand", "Emit grains", "Pull speed", "Color", "Thickness", "Friction", "Rolling resistance", "Density", "Stiffness", "Damping",
        "Breaks at", "Stickiness", "Tears at", "Gravity", "Floor grip", "Air drag", "Quality", "Rest when still", "Color by", "Crevice shading", "Show emitters",
        "Render scale", "vsync", "Grain size", "Particle limit", "Use as", "Material", "Size", "Outlet width", "Position", "Rotation", "Grains / sec", "Launch speed",
        "Spread", "Follow normals", "Flip direction", "Start after", "Duration", "Export", "##preset", "##grains", "##common grains", "##color", "##grab", "##ball",
        "##stream", "##length", "##speed", "##holdtime", "##frames", "##fps", "tool", "show", "dry sand", "track", "###bake", "warning", "list"};
    if (i.label.find("##blender") != std::string::npos || i.label.starts_with("Choose Blender")) return "Blender";   // it has the name of a folder
    for (const char* name : names) {
        if (!named(i, name, -1)) continue;
        for (int n = 0; n < 4; ++n) if (named(i, name, n)) return std::string(name) + " " + std::to_string(n + 1);
        return name;
    }
    if (const size_t end = i.label.find("##"); end != 0 && !i.label.empty()) return i.label.substr(0, end);
    if (in(i, "Scene/")) return "row " + std::to_string(std::count_if((const Item*)items.data(), &i, [](const Item& other) { return in(other, "Scene/"); }) + 1);
    return i.label.empty() ? "?" : i.label;
}
std::string placeOf(const Item& i) {
    for (const char* kind : {"##Menu_", "##Combo_", "##Popup_", "##Tooltip_"}) if (in(i, kind)) return std::string(kind).substr(2, strlen(kind) - 3);
    if (in(i, "WindowOverViewport")) return "Tabs";
    const size_t start = i.place.find_first_not_of('#');
    return i.place.substr(start, i.place.find('/') - start);
}
// Writes down the controls that are there now, except for warnings, which can depend on the speed
void list(const std::string& state) {
    steps(2);
    controls << "\n" << where << ", " << state << "\n";
    for (const Item& i : items) {
        const std::string place = placeOf(i), name = nameOf(i);
        if (!i.listed || place == "status" || (place == "Tabs" && i.label.empty())) continue;
        const bool needsBlender = name == "Choose file and export...";   // not on every PC
        controls << "  " << place << ": " << name << (i.disabled && !needsBlender ? " (disabled)" : "") << "\n";
    }
}

// ---- mouse and keyboard

void moveTo(ImVec2 p) { pointer = p; step(); }
void moveAway() { moveTo({-FLT_MAX, -FLT_MAX}); }
void hold(int button = 0) { buttons.push_back({button, true}); step(); }
void release(int button = 0) { buttons.push_back({button, false}); step(); }
void turnWheel(float by) { turning = by; step(); }
void type(const char* text) { typing = text; steps(2); }
void key(ImGuiKey k, std::initializer_list<ImGuiKey> with = {}) {
    for (ImGuiKey m : with) presses.push_back({m, true});
    presses.push_back({k, true});
    steps(2);
    presses.push_back({k, false});
    for (ImGuiKey m : with) presses.push_back({m, false});
    steps(2);
}

// Scrolls its panel until it is in view
const Item* reach(const Item* i) {
    if (!i) return nullptr;
    const ImGuiID id = i->id;
    for (int tries = 0; i && tries < 60; ++tries) {
        const ImRect inside(ImMax(i->box.Min, i->clip.Min), ImMin(i->box.Max, i->clip.Max));
        if (inside.GetWidth() > 3 && inside.GetHeight() >= std::min(i->box.GetHeight(), i->clip.GetHeight()) - 1) return i;
        pointer = i->window->InnerRect.GetCenter();
        turnWheel(i->box.Min.y < i->clip.Min.y ? 1.0f : -1.0f);
        steps(2);
        i = find(id);
    }
    return i;
}
bool click(const Item* i, int button = 0) {
    if (!(i = reach(i))) return false;
    moveTo(i->middle());
    step();
    hold(button);
    step();
    release(button);
    steps(2);
    return true;
}
bool click(const char* place, const char* name, int number = -1) {
    const bool there = click(find(place, name, number));
    need(there, "there is no \"%s\" in %s", name, place);
    return there;
}
bool click(int kind, int index = 0) {
    const bool there = click(row(kind, index));
    need(there, "line %d, %d isn't in the list of the scene", kind, index);
    return there;
}
// Drags a value to both sides. True if it changed
bool changes(const Item* i) {
    if (!(i = reach(i))) return false;
    const ImVec2 p = i->middle();
    app->userInteraction = false;
    bool changed = false;
    moveTo(p);
    step();
    hold();
    for (float x : {8.0f, 25.0f, 40.0f, 10.0f, -20.0f, -30.0f}) { moveTo({p.x + x, p.y}); changed |= app->userInteraction; }
    release();
    steps(2);
    return changed || app->userInteraction;
}
void drag(ImVec2 from, ImVec2 to, int button = 0) {
    moveTo(from);
    step();
    hold(button);
    for (int k = 1; k <= 8; ++k) moveTo({from.x + (to.x - from.x) * k / 8, from.y + (to.y - from.y) * k / 8});
    step();
    release(button);
    steps(2);
}
// Double-clicks a value and types another one
bool enter(const char* place, const char* name, const char* text) {
    const Item* i = reach(find(place, name));
    need(i, "there is no \"%s\" in %s", name, place);
    if (!i) return false;
    moveTo(i->middle());
    rest(0.4);                             // or an earlier click counts as the first one
    for (int n = 0; n < 2; ++n) { hold(); release(); }
    steps(2);
    key(ImGuiKey_A, {ImGuiMod_Ctrl});
    type(text);
    key(ImGuiKey_Enter);
    rest(0.4);
    return true;
}
// Escape closes the dialogs, a click somewhere else the rest
void closePopups() {
    for (int n = 0; n < 8 && popups(); ++n) {
        const ImGuiWindow* top = ImGui::GetCurrentContext()->OpenPopupStack.back().Window;
        if (top && top->Flags & ImGuiWindowFlags_Modal) { key(ImGuiKey_Escape); continue; }
        const ImVec2 all = ImGui::GetIO().DisplaySize;
        moveTo({all.x * 0.8f, all.y - 4});   // in the status bar, where nothing is
        step();
        hold();
        release();
        steps(2);
    }
}
bool menu(const char* name, const char* item) {
    return click("##MainMenuBar", name) && click("##Menu_", item);
}
// Opens a list and picks one
bool choose(const char* place, const char* name, const char* option) {
    if (!click(place, name)) return false;
    need(popupOpen("##Combo_"), "the list of \"%s\" doesn't open", name);
    return click("##Combo_", option);
}

// Uses everything in a panel. What has a test of its own is left out
void useAll(const char* place, std::initializer_list<const char*> except = {}) {
    static constexpr const char* sections[] = {"Links", "Sticking", "Simulation", "Drawing", "Shape and place", "Flow", "Timing"};
    const auto is = [](const Item& i, auto& names) { return std::any_of(std::begin(names), std::end(names), [&](const char* n) { return named(i, n, -1); }); };
    steps(2);
    std::vector<ImGuiID> ids;
    for (const Item& i : items) if (i.listed && in(i, place) && !is(i, except)) ids.push_back(i.id);
    for (ImGuiID id : ids) {
        const Item* i = reach(find(id));
        if (!i || i->disabled) continue;
        const std::string name = nameOf(*i);
        const auto count = [&] { return std::count_if(items.begin(), items.end(), [&](const Item& other) { return in(other, place); }); };
        if (is(*i, sections)) {
            const auto before = count();
            click(i);
            const auto after = count();
            need(after != before, "\"%s\" doesn't open or close", name.c_str());
            click(find(id));
            need(count() == before, "\"%s\" doesn't go back", name.c_str());
        } else if (i->flags & ImGuiItemStatusFlags_Inputable) {
            need(changes(i), "dragging \"%s\" doesn't change it", name.c_str());
        } else if (i->flags & ImGuiItemStatusFlags_Checkable) {
            for (int n = 0; n < 2; ++n) {
                const bool was = find(id) && find(id)->flags & ImGuiItemStatusFlags_Checked;
                click(find(id));
                const Item* now = find(id);
                need(now && bool(now->flags & ImGuiItemStatusFlags_Checked) != was, "\"%s\" can't be switched", name.c_str());
            }
        } else {
            click(i);
            if (popupOpen("##Combo_")) {
                std::vector<ImGuiID> options;
                for (const Item& o : items) if (o.listed && in(o, "##Combo_")) options.push_back(o.id);
                need(options.size() > 1, "the list of \"%s\" is empty", name.c_str());
                closePopups();
                for (ImGuiID option : options) {
                    click(find(id));
                    need(click(find(option)) && !popups(), "a choice of \"%s\" can't be picked", name.c_str());
                }
            } else if (popupOpen("##Popup_")) {
                need(changes(find("##Popup_", "sv")), "the color of \"%s\" can't be changed", name.c_str());
                closePopups();
            }
        }
        need(!popups(), "\"%s\" leaves something open", name.c_str());
        closePopups();
    }
}

// A scene with the usual settings, small enough to be quick
void fresh(Preset preset = Preset::SandDrop, int grains = 50000) {
    closePopups();
    if (popups()) ImGui::ClosePopupToLevel(0, false);
    moveAway();
    app->asked.open = false;
    app->alert.clear();
    app->player.baking = false;
    if (app->params.grabbing) app->sim.grabEnd();
    ProjectSettings settings;
    settings.preset = preset;
    settings.grains = grains;
    settings.wholeLayers = app->wholeLayers;
    static_cast<ProjectSettings&>(*app) = std::move(settings);
    ren->setColliders({});
    app->run = {};
    app->paused = app->stepOnce = app->holding = false;
    app->setProjectName({});
    app->restart(false);
    app->substeps = app->scene.substeps;
    app->sel = {};
    app->statusUntil = 0;
    app->resetLayout = true;
    app->userInteraction = false;
    steps(5);
    need(app->warning.empty(), "%s", app->warning.c_str());
}
bool play(int frames) { return until([&] { return app->timeline.newest() >= frames; }); }
void healthy() {
    app->sim.finish();
    need(!app->sim.stats().badParticles, "%u grains are invalid", app->sim.stats().badParticles);
    need(app->warning.empty() && app->alert.empty(), "%s%s", app->warning.c_str(), app->alert.c_str());
}

// ---- the tests

void testStart() {
    fresh();
    ImFontAtlas* fonts = ImGui::GetIO().Fonts;
    need(fonts->Fonts.Size == 2, "%d of 2 fonts are there", fonts->Fonts.Size);
    for (ImFont* font : fonts->Fonts) for (ImWchar letter : {L'A', L'g', L'0', L'\xB2'}) need(font->FindGlyphNoFallback(letter), "a font has no letter %d", letter);
    need(strlen(ren->deviceName()) > 3, "the graphics card has no name");
    for (const char* panel : {"Scene", "Properties", "Timeline"}) {
        const ImGuiWindow* w = ImGui::FindWindowByName(panel);
        need(shows(panel) && w->DockIsActive, "the %s panel isn't in its place", panel);
    }
    for (const char* bar : {"##MainMenuBar", "##status", "##tools"}) need(shows(bar), "%s is missing", bar);
    need(play(20), "the scene doesn't play");
    app->paused = true;
    list("the app after it starts");
    picture("start");
    healthy();
}

void testMenus() {
    fresh();
    app->paused = true;
    for (const char* name : {"File", "View", "Help"}) {
        click("##MainMenuBar", name);
        need(popupOpen("##Menu_"), "%s doesn't open", name);
        list(std::string("menu ") + name);
        picture(std::string("menu ") + name);
        closePopups();
        need(!popups(), "%s doesn't close", name);
    }
    for (const char* panel : {"Scene", "Properties", "Timeline", "Performance"}) {
        const bool was = shows(panel);
        for (int n = 0; n < 2; ++n) {
            menu("View", panel);
            steps(3);
            need(shows(panel) == (n ? was : !was), "View > %s doesn't switch it", panel);
            if (shows(panel) && !was) picture(std::string("panel ") + panel);
        }
    }
    const bool low = app->memory.low;
    const uint32_t count = app->sim.count();
    menu("View", "Low memory mode");
    need(app->memory.low != low && app->sim.count() == count, "Low memory mode doesn't switch");
    steps(3);
    menu("View", "Low memory mode");
    need(app->memory.low == low && app->sim.count() == count, "Low memory mode doesn't switch back");
    healthy();
}

void testLayout() {
    fresh();
    app->paused = true;
    const Area start = app->area;
    const auto tab = [](const char* name) { return find("WindowOverViewport", name); };
    drag({start.x + start.width + 1, start.y + 200}, {start.x + start.width - 119, start.y + 200});
    need(std::abs(app->area.width - (start.width - 120)) < 5, "the edge of Properties moved the view from %.0f to %.0f", start.width, app->area.width);
    if (const Item* i = tab("Properties")) {
        drag(i->middle(), {start.x + start.width / 2, start.y + start.height / 2});
        need(!ImGui::FindWindowByName("Properties")->DockIsActive, "Properties can't be pulled loose");
        picture("a loose panel");
    } else need(false, "Properties has no tab");
    menu("View", "Reset layout");
    steps(3);
    need(ImGui::FindWindowByName("Properties")->DockIsActive && std::abs(app->area.width - start.width) < 2, "Reset layout doesn't put it back");
    if (const Item* i = tab("Timeline")) {
        const float h = i->box.GetHeight();
        const ImVec2 button(i->box.Max.x - h * 0.55f, i->middle().y);
        moveTo(button);
        steps(2);
        hold();
        release();
        steps(3);
        need(!shows("Timeline") && !app->showTimeline, "the button on its tab doesn't close Timeline");
    } else need(false, "Timeline has no tab");
    // What the next start finds
    size_t size;
    const std::string saved = ImGui::SaveIniSettingsToMemory(&size);
    need(saved.find("Timeline=0") != std::string::npos && saved.find("Scene=1") != std::string::npos, "the switches aren't saved");
    app->showTimeline = true;
    ImGui::LoadIniSettingsFromMemory(saved.c_str(), saved.size());
    steps(3);
    need(!app->showTimeline && !shows("Timeline"), "the saved layout doesn't come back");
}

void testPresets() {
    for (int p = 0; p < int(Preset::Count); ++p) {
        const char* name = presetName(Preset(p));
        where = std::string("presets, ") + name;
        fresh(p ? Preset::SandDrop : Preset::SandColumn, 20000);
        app->grains = 50000;
        choose("Properties", "##preset", name);
        need(app->loadedPreset == Preset(p) && app->loadedGrains == 50000 && app->sim.count(), "it isn't loaded");
        need(play(20), "it doesn't play");
        healthy();
        app->paused = true;
        until([] { return !app->sim.busy(); });
        list("Scene");
        picture(std::string("preset ") + name);
        useAll("Properties", {"##preset", "##grains", "##common grains"});
        for (int m = 0; m < app->scene.matCount; ++m) {
            if (!(app->usedMask >> m & 1)) continue;
            click(Selection::Material, m);
            need(app->sel == Selection{Selection::Material, m}, "material %d can't be selected", m);
            list(std::string("material ") + app->scene.matName[m]);
            useAll("Properties");
        }
        if (app->wrappable()) {
            app->color = ColorMode::Material;
            app->split = 1;
            app->surfaces = false;
            steps(3);
            click("##tools", "show", 1);
            need(app->surfaces && until([] { return app->picture.skinVertices > 0; }), "Surfaces doesn't show any");
            picture(std::string("surfaces of ") + name);
            click("##tools", "show", 0);
            need(!app->surfaces, "Grains doesn't switch back");
        }
        app->paused = false;               // with the new values
        const int newest = app->timeline.newest();
        need(until([&] { return app->timeline.newest() > newest + 5; }), "it doesn't go on after the changes");
    }
}

void testWorldAndView() {
    fresh();
    app->paused = true;
    click(Selection::World);
    list("World");
    picture("properties of the world");
    enter("Properties", "Gravity", "3.5");
    need(app->params.gravity == 3.5f, "a typed value of 3.5 became %g", app->params.gravity);
    enter("Properties", "Gravity", "900");
    need(app->params.gravity == 25.0f, "a value over the range became %g instead of 25", app->params.gravity);
    useAll("Properties");
    click(Selection::View);
    list("View");
    picture("properties of the view");
    useAll("Properties");
    click(Selection::Scene);
    need(app->sel.kind == Selection::Scene, "the scene can't be selected again");
    // Names of materials and values have a text for the mouse
    if (const Item* i = reach(find("Properties", "Upres"))) {
        moveTo(i->middle());
        rest(1.2);
        need(shows("##Tooltip_00"), "there is no text for Upres under the mouse");
        picture("text under the mouse");
    }
    healthy();
}

void testGrains() {
    fresh();
    app->paused = true;
    const auto set = [](const char* text) {
        click("Properties", "##grains");
        type(text);
        key(ImGuiKey_Enter);
        steps(3);
    };
    set("60k");
    need(app->loadedGrains == 60000, "60k loads %d grains", app->loadedGrains);
    set("70,000");
    need(app->loadedGrains == 70000, "70,000 loads %d grains", app->loadedGrains);
    set("many");
    need(app->loadedGrains == 70000 && !app->warning.empty(), "\"many\" gives no warning");
    picture("a warning in the status bar");
    if (const Item* i = find("##status", "warning")) {
        moveTo(i->middle());
        rest(1.2);
        need(shows("##Tooltip_00"), "the warning has no text under the mouse");
        click("##status", "warning");
        need(app->warning.empty() && !find("##status", "warning"), "the warning doesn't go away");
    } else need(false, "the status bar has no warning");
    click("Properties", "##common grains");
    list("common numbers of grains");
    click("##Combo_", "100,000");
    need(app->loadedGrains == 100000, "picking 100,000 loads %d grains", app->loadedGrains);
    // It asks before it loads more than 4 million
    set("4.5M");
    need(app->pendingGrains == 4500000 || !app->warning.empty(), "4.5M doesn't ask");
    if (app->pendingGrains) {
        list("the question before a large scene");
        picture("the question before a large scene");
        click("Properties", "Cancel");
        need(!app->pendingGrains && app->loadedGrains == 100000, "Cancel doesn't work");
    }
    app->pendingGrains = 80000;            // and Load, without the wait
    app->pendingPlan = app->plan(80000);
    steps(2);
    click("Properties", "Load");
    need(app->loadedGrains == 80000 && !app->pendingGrains, "Load doesn't work");
    app->warning.clear();
    for (int faster : {1, 0}) {
        click("Properties", "dry sand", faster);
        need(app->fasterSand == bool(faster) && app->loadedFasterSand == bool(faster), "Dry sand can't be switched");
    }
    healthy();
}

void testLooks() {
    fresh();
    need(play(40), "it doesn't play");
    app->paused = true;
    static constexpr const char* names[] = {"Color by material", "Color by speed", "Color by pressure", "Awake or resting"};
    for (int c : {1, 2, 3, 0}) {
        choose("##tools", "##color", names[c]);
        need(int(app->color) == c, "\"%s\" can't be picked", names[c]);
        steps(3);
        picture(std::string("colors, ") + names[c]);
    }
    need(changes(find("Properties", "Upres")) && app->split > 1, "Upres stays off");
    need(until([] { return app->picture.fine && app->picture.count > app->sim.count(); }), "Upres shows no small grains");
    picture("upres");
    enter("Properties", "Upres", "1");
    need(app->split == 1 && until([] { return !app->picture.fine; }), "Upres stays at %d", app->split);
    for (float scale : {0.5f, 2.0f, 1.0f}) {
        app->renderScale = scale;
        steps(3);
        picture("render scale " + std::to_string(int(100 * scale)));
    }
    healthy();
}

// A point of the 3D view that has sand under it
bool pointAtSand() {
    const Area a = app->canvas();
    for (float y : {0.55f, 0.65f, 0.45f, 0.75f}) for (float x : {0.5f, 0.42f, 0.58f}) {
        moveTo({a.x + a.width * x, a.y + a.height * y});
        step();
        until([] { return !app->sim.busy(); });
        Vec3 hit;
        if (app->sim.pick(app->aim.eye, app->aim.ray, &hit) && hit.y > 0.01f) return true;
    }
    return false;
}

void testTools() {
    fresh();
    need(play(60), "it doesn't play");
    need(pointAtSand(), "there is no sand in the middle of the view");
    const ImVec2 at = pointer;
    static constexpr const char* sizes[] = {"##grab", "##ball", "##stream"};
    for (int t : {1, 2, 0}) {
        click("##tools", "tool", t);
        need(int(app->tool) == t, "tool %d can't be picked", t + 1);
        need(changes(find("##tools", sizes[t])), "the size of tool %d can't be changed", t + 1);
        list(std::string("tool ") + std::to_string(t + 1));
    }
    app->grabRadius = 0.12f;
    app->ballRadius = 0.15f;
    app->pourWidth = 0.08f;

    moveTo(at);
    hold();
    need(until([] { return app->params.grabbing; }), "Grab doesn't take hold of the sand");
    const float height = app->params.grabPoint.y;
    for (int k = 0; k < 20; ++k) moveTo({at.x, at.y - 6 * k});
    need(app->params.grabPoint.y > height + 0.02f, "the grabbed sand doesn't follow the mouse");
    picture("grab");
    release();
    need(until([] { return !app->params.grabbing; }), "Grab doesn't let go");

    key(ImGuiKey_2);
    need(app->tool == Tool::Ball, "2 doesn't pick the ball");
    moveTo(at);
    hold();
    need(until([] { return app->params.ball; }), "there is no ball");
    const float level = app->holdHeight;
    turnWheel(2);
    steps(3);
    need(app->holdHeight > level, "the wheel doesn't raise the ball");
    const float x = app->params.ballTo.x;
    for (int k = 0; k < 30; ++k) moveTo({at.x + 4 * k, at.y});
    need(std::abs(app->params.ballTo.x - x) > 0.02f, "the ball doesn't follow the mouse");
    picture("ball");
    release();
    steps(3);
    need(!app->params.ball && !app->holding, "the ball doesn't go away");

    key(ImGuiKey_3);
    need(app->tool == Tool::Pour, "3 doesn't pick Pour");
    moveTo(at);
    const uint32_t before = app->sim.count();
    hold();
    need(until([&] { return app->sim.count() > before + 100; }), "Pour adds no grains");
    picture("pour");
    release();
    steps(20);
    const uint32_t after = app->sim.count();
    steps(20);
    need(app->sim.count() == after, "Pour doesn't stop");
    key(ImGuiKey_1);
    need(app->tool == Tool::Grab, "1 doesn't pick Grab");
    healthy();
}

void testCamera() {
    fresh();
    app->paused = true;
    const Area a = app->canvas();
    const ImVec2 from(a.x + a.width * 0.5f, a.y + a.height * 0.5f), to(from.x + 90, from.y + 50);
    Camera was = app->cam;
    drag(from, to, 1);
    need(app->cam.yaw != was.yaw && app->cam.pitch != was.pitch, "a right drag doesn't orbit");
    was = app->cam;
    drag(from, to, 2);
    need(app->cam.target.x != was.target.x && app->cam.target.y != was.target.y, "a middle drag doesn't pan");
    moveTo(from);
    turnWheel(2);
    steps(3);
    need(app->cam.dist < was.dist, "the wheel doesn't zoom");
    moveAway();
    for (ImGuiKey k : {ImGuiKey_LeftArrow, ImGuiKey_RightArrow, ImGuiKey_UpArrow, ImGuiKey_DownArrow}) {
        was = app->cam;
        presses.push_back({k, true});
        steps(6);
        presses.push_back({k, false});
        steps(2);
        need(app->cam.yaw != was.yaw || app->cam.pitch != was.pitch, "arrow key %d doesn't orbit", k - ImGuiKey_LeftArrow);
    }
    picture("camera");
    need(!app->userInteraction, "looking around counts as a change of the project");
}

void testTimeline() {
    fresh();
    const auto newest = [] { return app->timeline.newest(); };
    need(app->timeline.on(), "it isn't kept: %s", app->noFrames.c_str());
    need(play(20), "it doesn't play");
    click("Timeline", "play");
    need(app->paused, "Pause doesn't work");
    until([] { return !app->sim.busy(); });
    steps(5);
    int last = newest();
    steps(20);
    need(newest() == last, "it goes on while it's paused");
    click("Timeline", "back");
    const double at = app->playhead();
    need(!app->player.live && at <= last && at >= last - 1, "one frame back is %.2f of %d", at, last);
    list("an earlier frame");
    picture("an earlier frame");
    click("Timeline", "back");
    need(app->playhead() == at - 1, "it doesn't go back twice");
    click("Timeline", "forward");
    need(app->playhead() == at, "one frame forward doesn't work");
    click("Timeline", "start");
    need(app->playhead() == 0, "First frame goes to %.2f", app->playhead());
    click("Timeline", "end");
    need(app->player.live, "Newest frame doesn't work");
    key(ImGuiKey_Comma);
    need(!app->player.live, "the , key doesn't go back");
    key(ImGuiKey_Home);
    need(app->playhead() == 0, "Home doesn't go to the first frame");
    key(ImGuiKey_Period);
    need(app->playhead() == 1, "the . key goes to %.2f", app->playhead());
    key(ImGuiKey_End);
    need(app->player.live, "End doesn't go to the newest frame");
    click("Timeline", "forward");          // simulates one
    need(until([&] { return newest() == last + 1; }) && app->paused, "one frame forward doesn't simulate one");

    need(changes(find("Timeline", "##length")), "the length can't be dragged");
    enter("Timeline", "##length", "80");
    need(app->length == 80, "a typed length of 80 became %d", app->length);
    click("Timeline", "###bake");
    need(app->player.baking, "Bake doesn't start");
    step();
    click("Timeline", "###bake");
    need(!app->player.baking, "Cancel doesn't stop it");
    moveAway();
    key(ImGuiKey_B);
    need(until([&] { return newest() == 80 && !app->player.baking; }, 60), "the B key bakes up to %d of 80", newest());
    steps(3);
    list("a finished bake");
    if (const Item* i = find("Timeline", "track")) {
        const ImVec2 p(app->track.x + app->track.width / 2, app->track.y + app->track.height * 0.6f);
        moveTo(p);
        rest(1);
        need(shows("##Tooltip_00"), "the timeline has no text under the mouse");
        hold();
        release();
        need(app->playhead() == 40, "a click in the middle of the timeline goes to %.2f", app->playhead());
        drag(p, {app->track.x + app->track.width / 4, p.y});
        need(app->playhead() == 20, "a drag on the timeline goes to %.2f", app->playhead());
        (void)i;
    } else need(false, "there is no track");
    click("Timeline", "hold");
    need(app->holds.size() == 1 && app->holds[0].frame == 20, "there is no hold on frame 20");
    need(changes(find("Timeline", "##holdtime")) && app->holds.size() == 1, "the time of the hold can't be changed");
    picture("timeline with a bake and a hold");
    click("Timeline", "hold");
    need(app->holds.empty(), "the hold doesn't go away");
    click("Timeline", "loop");
    need(app->loop, "Repeat can't be turned on");
    key(ImGuiKey_Space);
    need(!app->paused, "Space doesn't play");
    bool around = false;
    double before = app->playhead();
    need(until([&] { const double now = app->playhead(); around |= now < before; before = now; return around; }), "it doesn't repeat");
    key(ImGuiKey_Space);
    need(app->paused, "Space doesn't pause");
    click("Timeline", "loop");
    need(!app->loop, "Repeat can't be turned off");
    need(changes(find("Timeline", "##speed")) && app->speed != 1, "the speed can't be changed");
    app->speed = 1;
    click("Timeline", "Reset");
    steps(5);
    need(newest() == 0 && app->player.live, "Reset leaves %d frames", newest());
    click("Timeline", "play");
    need(play(5), "it doesn't play after Reset");
    moveAway();
    key(ImGuiKey_R);
    steps(5);
    need(newest() < 5, "the R key doesn't reset");
    healthy();
}

std::filesystem::path meshFile(const char* name, const char* text) {
    const auto path = work / name;
    std::ofstream(path) << text;
    return path;
}

void testSetup() {
    const auto cube = meshFile("Cube.obj", "v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\nv -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n"
                               "f 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n");
    const auto plane = meshFile("Plane.obj", "v -1 0 -1\nv 1 0 -1\nv 1 0 1\nv -1 0 1\nf 1 4 3 2\n");
    const auto broken = meshFile("Broken.obj", "v 1 2\nf 1 2 3\n");
    fresh();
    auto& objects = app->editor.setup.objects;
    click("Scene", "Add");
    list("menu Add");
    picture("menu Add");
    click("##Popup_", "Emitter");
    need(app->custom && app->editing && objects.size() == 1 && app->sel.kind == Selection::Object, "Add > Emitter doesn't add one");
    list("a round emitter");
    if (const Item* i = find("Properties", "Timing")) click(i);
    const ParticleSetup before = app->editor.setup;
    useAll("Properties", {"Remove"});
    app->editor.setup = before;
    picked = cube.wstring();
    click("Scene", "Add");
    click("##Popup_", "Import mesh...");
    need(objects.size() == 2 && objects[1].role == ParticleRole::Source, "Import mesh doesn't add the cube");
    app->dropped.push_back(plane);
    steps(3);
    need(objects.size() == 3 && objects[2].role == ParticleRole::Collider, "dropping a file doesn't add the plane");
    app->dropped.push_back(broken);
    steps(3);
    need(objects.size() == 3 && !app->warning.empty(), "a broken mesh gives no warning");
    app->warning.clear();
    const ParticleSetup all = app->editor.setup;
    for (int o : {1, 2}) {
        click(Selection::Object, o);
        need(app->editor.selected == o, "object %d can't be selected", o);
        for (const char* role : {"Emitter", "Collider", "Source"}) {
            choose("Properties", "Use as", role);
            list("a mesh used as " + std::string(role));
        }
        choose("Properties", "Use as", "Emitter");
        useAll("Properties", {"Remove", "Use as"});
        app->editor.setup = all;
    }
    click(Selection::Scene);
    list("the scene of a setup");
    need(changes(find("Properties", "Grain size")) && changes(find("Properties", "Particle limit")), "grain size and limit can't be changed");
    app->editor.setup = all;
    app->editor.setup.diameter = 30;
    app->editor.setup.limit = 60000;
    click(Selection::Object, 1);
    picture("a setup");
    click("Timeline", "###bake");          // Simulate
    need(!app->editing && until([] { return app->sim.count() > 100 && app->timeline.newest() > 30; }), "Simulate doesn't start it: %s", app->warning.c_str());
    healthy();
    app->paused = true;
    picture("a simulated setup");
    list("a simulated setup");
    click(Selection::Scene);
    for (bool on : {false, true}) {
        click("Properties", "Emit grains");
        need(app->run.emitting == on, "Emit grains can't be switched");
    }
    click(Selection::View);
    click("Properties", "Show emitters");
    need(!app->editor.guides, "Show emitters can't be turned off");
    click("Properties", "Show emitters");
    click(Selection::Object, 0);
    need(changes(find("Properties", "Launch speed")) && !app->editing, "the flow can't be tuned while it runs");
    need(click(row(Selection::Object, 2), 1) && popupOpen("##Popup_"), "a right click on an object has no menu");
    click("##Popup_", "Remove");
    need(objects.size() == 2 && app->editing, "Remove in the menu doesn't work");
    click(Selection::Object, 1);
    click("Properties", "Remove");
    need(objects.size() == 1, "the Remove button doesn't work");
    choose("Properties", "##preset", presetName(Preset::WetSand));   // nothing is selected now
    need(!app->custom && app->loadedPreset == Preset::WetSand, "a preset doesn't replace the setup");
    healthy();
}

void testProjects() {
    const auto path = work / "UI test.gran", copy = work / "Copy.gran", damaged = work / "Damaged.gran";
    const auto bytes = [](const std::filesystem::path& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); };
    fresh();
    need(play(10), "it doesn't play");
    app->paused = true;
    until([] { return !app->sim.busy(); });
    app->params.gravity = 4;
    picked = path.wstring();
    menu("File", "Save as...");
    need(std::filesystem::exists(path) && app->projectPath == path && !app->userInteraction, "Save as saves nothing: %s", app->alert.c_str());
    picture("a saved project");
    const std::string first = bytes(path);
    const uint32_t count = app->sim.count();
    click(Selection::World);
    need(changes(find("Properties", "Gravity")), "gravity can't be changed");
    key(ImGuiKey_S, {ImGuiMod_Ctrl});
    need(!app->userInteraction && bytes(path) != first, "Ctrl+S doesn't save");
    const float gravity = app->params.gravity;
    menu("File", "New");
    need(!popups() && app->projectPath.empty() && app->params.gravity != gravity, "New doesn't start a new project");
    picked = path.wstring();
    key(ImGuiKey_O, {ImGuiMod_Ctrl});
    need(app->projectPath == path && app->params.gravity == gravity && app->sim.count() == count && app->paused, "Ctrl+O doesn't open it: %s", app->alert.c_str());
    picked = copy.wstring();
    key(ImGuiKey_S, {ImGuiMod_Ctrl, ImGuiMod_Shift});
    need(bytes(copy) == bytes(path) && !first.empty(), "a project changes when it is opened and saved again");

    click(Selection::World);
    for (const char* answer : {"Cancel", "Don't save", "Save"}) {
        const float changed = answer[0] == 'S' ? 7.0f : 6.0f;
        enter("Properties", "Gravity", std::to_string(changed).c_str());
        need(app->params.gravity == changed && app->userInteraction, "gravity can't be changed");
        picked = path.wstring();
        if (answer[0] == 'S') key(ImGuiKey_N, {ImGuiMod_Ctrl});
        else menu("File", "Open...");
        need(popupOpen("Unsaved changes"), "it doesn't ask about unsaved changes");
        if (answer[0] == 'C') { list("the question about unsaved changes"); picture("unsaved changes"); }
        const std::string old = bytes(app->projectPath);
        const auto current = app->projectPath;
        click("Unsaved changes", answer);
        steps(3);
        need(!popups(), "\"%s\" doesn't close the question", answer);
        if (answer[0] == 'C') need(app->params.gravity == changed && app->projectPath == current, "Cancel opens it");
        if (answer[0] == 'D') need(app->projectPath == path && app->params.gravity == gravity, "Don't save doesn't open it");
        if (answer[0] == 'S') need(app->projectPath.empty() && bytes(current) != old, "Save doesn't save it first");
        app->sel = {Selection::World};
        steps(3);
    }
    std::ofstream(damaged, std::ios::binary) << first.substr(0, first.size() / 2);
    for (bool button : {true, false}) {
        app->userInteraction = false;
        app->dropped.push_back(damaged);
        steps(4);
        need(!app->alert.empty() && popupOpen("Granularity"), "a damaged project gives no message");
        if (button) { list("a damaged project"); picture("a damaged project"); click("Granularity##alert", "OK"); } else key(ImGuiKey_Escape);
        steps(3);
        need(app->alert.empty() && !popups(), "the message doesn't go away");
    }
    app->paused = false;
    need(until([] { return app->timeline.newest() > 5; }), "nothing plays after a damaged project");
    healthy();
}

std::filesystem::path blenderFile;
void testExport() {
    fresh();
    need(play(10), "it doesn't play");
    menu("File", "Export to Blender...");
    need(popupOpen("Export to Blender"), "Export to Blender doesn't open");
    static constexpr const char* modes[] = {"Animation from beginning", "Animation from here", "Current frame"};
    for (const char* mode : modes) {
        choose("Export to Blender", "Export", mode);
        need(popups() == 1, "choosing \"%s\" leaves something else open", mode);
        list(mode);
        picture(std::string("export, ") + mode);
    }
    choose("Export to Blender", "Export", modes[0]);
    enter("Export to Blender", "##frames", "48");
    enter("Export to Blender", "##fps", "24");
    need(app->blender.frames == 48 && app->blender.fps == 24, "typed 48 frames at 24, got %d at %d", app->blender.frames, app->blender.fps);
    choose("Export to Blender", "Export", modes[2]);
    if (!blenderFile.empty()) {
        for (const Item& i : items) if (in(i, "Export to Blender") && (i.label.find("##blender") != std::string::npos || i.label.starts_with("Choose Blender"))) {
            picked = blenderFile.wstring();
            click(find(i.id));
            break;
        }
        need(app->blender.executable == blenderFile, "Blender can't be chosen");
    }
    if (!app->blender.executable.empty()) {
        const auto path = work / "Export.blend";
        picked = path.wstring();
        click("Export to Blender", "Choose file and export...");
        need(app->blendReady && std::filesystem::exists(path), "the export doesn't work: %s", app->blendMessage.c_str());
        picture("a finished export");
        if (app->blendReady) click("Export to Blender", "Close");
    } else {
        printf("  Blender isn't installed here, so nothing is exported\n");
        click("Export to Blender", "Cancel");
    }
    need(!popups(), "the dialog doesn't close");
    closePopups();
    healthy();
}

// The panels have to fit at every size of text and window
void testSizes() {
    fresh();
    app->showPerformance = true;
    app->paused = true;
    const float usual = ui::px(1);
    const auto fits = [](const std::string& what) {
        steps(6);
        const ImVec2 all = ImGui::GetIO().DisplaySize;
        for (const char* name : {"Scene", "Properties", "Timeline", "Performance", "##MainMenuBar", "##status", "##tools"}) {
            const ImGuiWindow* w = ImGui::FindWindowByName(name);
            need(shows(name) || !strcmp(name, "##tools"), "%s is gone at %s", name, what.c_str());
            if (w && w->WasActive) need(w->Pos.x >= -1 && w->Pos.y >= -1 && w->Pos.x + w->Size.x <= all.x + 1 && w->Pos.y + w->Size.y <= all.y + 1 && w->Size.x > 20 && w->Size.y > 10,
                                        "%s is %.0f x %.0f at %.0f, %.0f of %.0f x %.0f at %s", name, w->Size.x, w->Size.y, w->Pos.x, w->Pos.y, all.x, all.y, what.c_str());
        }
        need(app->area.width > 40 && app->area.height > 60, "the 3D view is only %.0f x %.0f at %s", app->area.width, app->area.height, what.c_str());
    };
    for (float scale : {1.0f, 1.25f, 1.5f, 2.0f}) {
        ui::setScale(scale);
        const std::string name = std::to_string(int(100 * scale)) + " percent";
        fits(name);
        picture("size " + name);
        app->resetLayout = true;
        steps(4);
        app->showPerformance = true;
    }
    ui::setScale(usual);
    app->resetLayout = true;
    steps(4);
    app->showPerformance = true;
    if (window) {
        int w, h;
        glfwGetWindowSize(window, &w, &h);
        const auto start = [&] { return ImGui::GetIO().DisplaySize; };
        for (auto [x, y] : {std::pair{int(640 * usual), int(360 * usual)}, {1000, 600}, {1300, 500}, {w, h}}) {
            glfwSetWindowSize(window, x, y);
            steps(5);
            fits(std::to_string(x) + " x " + std::to_string(y));
        }
        if (glfwGetWindowAttrib(window, GLFW_VISIBLE)) {
            glfwIconifyWindow(window);
            steps(20);
            glfwRestoreWindow(window);
            steps(10);
            need(start().x == w && start().y == h, "the window comes back as %.0f x %.0f instead of %d x %d", start().x, start().y, w, h);
            glfwMaximizeWindow(window);
            steps(10);
            fits("the whole screen");
            glfwRestoreWindow(window);
            steps(10);
        }
        app->paused = false;
        const int newest = app->timeline.newest();
        need(until([&] { return app->timeline.newest() > newest + 10; }), "it doesn't play after the window changed");
    }
    healthy();
}

// Presses anything, in any order. The same order each time
double randomFor = 25;
void testRandom() {
    fresh();
    std::mt19937 random(5);
    const auto below = [&](int n) { return int(random() % unsigned(n)); };
    const auto start = std::chrono::steady_clock::now();
    static constexpr const char* never[] = {"1,000,000", "2,000,000", "4,000,000", "Open in Blender", "Choose file and export..."};
    static constexpr ImGuiKey keys[] = {ImGuiKey_Space, ImGuiKey_Escape, ImGuiKey_R, ImGuiKey_B, ImGuiKey_Comma, ImGuiKey_Period, ImGuiKey_Home, ImGuiKey_End,
                                        ImGuiKey_1, ImGuiKey_2, ImGuiKey_3, ImGuiKey_LeftArrow, ImGuiKey_UpArrow, ImGuiKey_Enter};
    static constexpr const char* texts[] = {"0", "1", "-5", "12", "20000", "0.25", "x", "1e9"};
    const std::filesystem::path files[] = {work / "Cube.obj", work / "Plane.obj", work / "UI test.gran", work / "Damaged.gran", ""};
    std::map<std::string, int> used;
    std::string last;
    int actions = 0;
    const auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    for (; seconds() < randomFor; ++actions) {
        std::vector<const Item*> can;
        for (const Item& i : items) {
            const ImRect inside(ImMax(i.box.Min, i.clip.Min), ImMin(i.box.Max, i.clip.Max));
            if (i.listed && !i.disabled && inside.GetWidth() > 3 && inside.GetHeight() > 3 &&
                std::none_of(std::begin(never), std::end(never), [&](const char* n) { return named(i, n, -1); })) can.push_back(&i);
        }
        const std::wstring path = files[below(5)].wstring();
        picked = std::filesystem::exists(path) ? path : L"";
        const int dice = below(20);
        if (dice < 3 || can.empty()) {
            const Area a = app->canvas();
            const ImVec2 p(a.x + a.width * 0.01f * below(100), a.y + a.height * 0.01f * below(100));
            drag(p, {p.x + below(200) - 100, p.y + below(200) - 100}, below(3));
        } else if (dice < 6) key(keys[below(int(std::size(keys)))]);
        else {
            const Item& i = *can[below(int(can.size()))];
            last = placeOf(i) + ": " + nameOf(i);
            ++used[last];
            const ImVec2 p = i.middle();
            if (dice < 9) drag(p, {p.x + below(160) - 80, p.y + below(20) - 10});
            else {
                moveTo(p);
                const int button = dice == 9;
                for (int n = 0; n < (dice > 17 ? 2 : 1); ++n) { hold(button); release(button); }
                step();
                if (dice > 17) { type(texts[below(int(std::size(texts)))]); key(ImGuiKey_Enter); }
            }
        }
        // Keeps the scenes small enough for many presses
        if (app->editor.setup.limit > 200000) app->editor.setup.limit = 200000;
        app->editor.setup.diameter = std::max(app->editor.setup.diameter, 14.0f);
        if (complaints > 20) break;
    }
    picked.clear();
    printf("  %d random actions on %zu different controls\n", actions, used.size());
    need(actions > randomFor, "only %d actions fit into %.0f s, the last one was %s", actions, randomFor, last.c_str());
    fresh();                               // and everything still works
    need(play(20), "it doesn't play any more");
    healthy();
}

struct { const char* name; void (*run)(); } tests[] = {
    {"start", testStart}, {"menus", testMenus}, {"layout", testLayout}, {"presets", testPresets}, {"world and view", testWorldAndView}, {"grains", testGrains},
    {"looks", testLooks}, {"tools", testTools}, {"camera", testCamera}, {"timeline", testTimeline}, {"setup", testSetup}, {"projects", testProjects},
    {"export", testExport}, {"sizes", testSizes}, {"random", testRandom}};
}

int wmain(int argc, wchar_t** argv) try {
    int width = 1600, height = 900;
    bool windowed = false, visible = false;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::wstring k = argv[i], v = argv[i + 1];
        if (k == L"--out") folder = std::filesystem::absolute(v);
        else if (k == L"--only") {
            std::wstringstream names(v);
            for (std::wstring name; std::getline(names, name, L',');) only.push_back(std::filesystem::path(name).string());
        }
        else if (k == L"--window") windowed = _wtoi(v.c_str()) != 0;
        else if (k == L"--show") visible = _wtoi(v.c_str()) != 0;
        else if (k == L"--size") swscanf_s(v.c_str(), L"%dx%d", &width, &height);
        else if (k == L"--random") randomFor = _wtof(v.c_str());
        else if (k == L"--blender") blenderFile = v;
        else { fprintf(stderr, "Unknown option %ls\n", k.c_str()); return 1; }
    }
    setFatalQuiet(true);
    logUnhandledExceptions();
    work = std::filesystem::temp_directory_path() / ("Granularity UI test " + std::to_string(GetCurrentProcessId()));
    std::filesystem::create_directories(work);
    if (!folder.empty()) {
        std::filesystem::create_directories(folder);
        std::filesystem::current_path(folder);
        controls.open("controls.txt");
    }

    // As in the app
    Hardware hw;
    hw.require(512ull << 20);
    if (!LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) fatal("Vulkan is missing.");
    float scale = 1;
    if (windowed) {
        if (!glfwInit()) fatal("Cannot start the display.");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        window = glfwCreateWindow(width, height, "Granularity UI test", nullptr, nullptr);
        if (!window) fatal("Cannot open a window.");
        glfwGetWindowContentScale(window, &scale, nullptr);
        glfwSetWindowSizeLimits(window, int(640 * scale), int(360 * scale), GLFW_DONT_CARE, GLFW_DONT_CARE);
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ui::loadFonts(scale);
    ui::setScale(scale);
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigWindowsMoveFromTitleBarOnly = true;
    io.IniFilename = nullptr;
    if (window) ImGui_ImplGlfw_InitForVulkan(window, false);   // the real mouse and other windows can't get in the way
    else io.DisplaySize = {float(width), float(height)};
    {
        Renderer renderer(window, width, height);
#ifndef SAND_AMD
        if (!Sim::selectDevice(renderer.deviceUuid())) fatal("Cannot share graphics memory with %s.", renderer.deviceName());
#endif
        auto owner = std::make_unique<App>();
#if GPU_SEMAPHORES
        HANDLE semaphore = renderer.semaphoreHandle();
        owner->sim.importSemaphore(semaphore);
        CloseHandle(semaphore);
#endif
        app = owner.get();
        ren = &renderer;
        app->renderer = ren;
        // Without a window GLFW isn't running. All its functions return at once then and never look at this,
        // but the app does what it would do in a window, rather than what it does for a picture.
        static int none;
        app->window = window ? window : reinterpret_cast<GLFWwindow*>(&none);
        app->title = "Granularity UI test";
        app->canMap = hw.gpu.canMapHostMemory;
        app->rememberSwitches();
        app->memory.low = false;
        renderer.prepareShadows(app->memory.shadowSize());
        app->grains = 50000;
        app->restart(false);
        app->substeps = app->scene.substeps;
        ImGui::GetCurrentContext()->TestEngineHookItems = true;
        steps(4);
        if (window && visible) glfwShowWindow(window);
        printf("%s, %s\n", renderer.deviceName(), window ? visible ? "in a window" : "in a hidden window" : "offscreen");
        const auto start = std::chrono::steady_clock::now();
        const auto since = [](auto then) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - then).count(); };
        for (const auto& test : tests) {
            if (!only.empty() && std::find(only.begin(), only.end(), test.name) == only.end()) continue;
            where = test.name;
            const auto began = std::chrono::steady_clock::now();
            const int wrong = failures, done = checks;
            test.run();
            printf("%-15s %3d checks, %s, %.1f s\n", test.name, checks - done, failures == wrong ? "ok" : (std::to_string(failures - wrong) + " FAILED").c_str(), since(began));
            fflush(stdout);
        }
        printf("%d checks of the interface, %d failed, %.0f s\n", checks, failures, since(start));
        ImGui::GetCurrentContext()->TestEngineHookItems = false;
        app->sim.finish();
        renderer.finish();
        owner.reset();
        if (window) ImGui_ImplGlfw_Shutdown();
    }
    ImGui::DestroyContext();
    if (window) { glfwDestroyWindow(window); glfwTerminate(); }
    std::error_code ignored;
    std::filesystem::remove_all(work, ignored);   // made above, for this run only
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    fatal("%s: %s", where.c_str(), e.what());
}
