#include "ui.h"
#define NOMINMAX
#include <windows.h>

#include <cfloat>
#include <string>

namespace ui {
static float g_scale = 1, g_fontScale = 1;
static ImFont* g_bold = nullptr;

float px(float size) { return size * g_scale; }

void loadFonts(float scale) {
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    g_fontScale = scale;
    char folder[MAX_PATH]{};
    const UINT length = GetWindowsDirectoryA(folder, MAX_PATH);
    auto load = [&](const char* name) -> ImFont* {
        const std::string path = std::string(folder, length < MAX_PATH ? length : 0) + "\\Fonts\\" + name;
        if (GetFileAttributesA(path.c_str()) == INVALID_FILE_ATTRIBUTES) return nullptr;
        return atlas->AddFontFromFileTTF(path.c_str(), 17 * scale, nullptr, atlas->GetGlyphRangesDefault());
    };
    // Every Windows has Segoe UI, but fall back to the built-in font rather than fail
    if (load("segoeui.ttf")) g_bold = load("seguisb.ttf");
    else {
        ImFontConfig config;
        config.SizePixels = 13 * scale;
        atlas->AddFontDefault(&config);
    }
}

void setScale(float scale) {
    g_scale = scale;
    ImGui::GetIO().FontGlobalScale = scale / g_fontScale;
    ImGuiStyle& s = ImGui::GetStyle();
    s = ImGuiStyle();
    ImGui::StyleColorsDark(&s);
    s.WindowPadding = {14, 12};
    s.FramePadding = {9, 4};
    s.ItemSpacing = {8, 7};
    s.ItemInnerSpacing = {7, 4};
    s.WindowRounding = 10;
    s.ChildRounding = s.FrameRounding = s.PopupRounding = 6;
    s.GrabRounding = 3;
    s.GrabMinSize = 6;   // slim, so it doesn't cover the value
    s.ScrollbarSize = 11;
    s.WindowBorderSize = 1;
    s.WindowTitleAlign = {0, .5f};
    s.SeparatorTextBorderSize = 1;
    s.ScaleAllSizes(scale);

    auto set = [&](ImGuiCol i, float r, float g, float b, float a = 1) { s.Colors[i] = {r, g, b, a}; };
    auto accent = [&](ImGuiCol i, float a) { s.Colors[i] = {kAccent.x, kAccent.y, kAccent.z, a}; };
    set(ImGuiCol_Text, .92f, .91f, .89f);
    set(ImGuiCol_TextDisabled, .60f, .61f, .63f);
    set(ImGuiCol_WindowBg, .085f, .09f, .10f, .95f);
    set(ImGuiCol_PopupBg, .115f, .12f, .135f, .99f);
    set(ImGuiCol_Border, 1, 1, 1, .09f);
    set(ImGuiCol_Separator, 1, 1, 1, .09f);
    for (ImGuiCol i : {ImGuiCol_TitleBg, ImGuiCol_TitleBgActive, ImGuiCol_TitleBgCollapsed, ImGuiCol_MenuBarBg})
        set(i, .085f, .09f, .10f, .95f);
    for (ImGuiCol i : {ImGuiCol_FrameBg, ImGuiCol_Button}) set(i, .175f, .185f, .205f);
    for (ImGuiCol i : {ImGuiCol_FrameBgHovered, ImGuiCol_ButtonHovered}) set(i, .23f, .24f, .265f);
    for (ImGuiCol i : {ImGuiCol_FrameBgActive, ImGuiCol_ButtonActive}) set(i, .28f, .29f, .32f);
    accent(ImGuiCol_Header, .28f);
    accent(ImGuiCol_HeaderHovered, .40f);
    accent(ImGuiCol_HeaderActive, .50f);
    accent(ImGuiCol_SliderGrab, .90f);
    accent(ImGuiCol_SliderGrabActive, 1);
    accent(ImGuiCol_CheckMark, 1);
    accent(ImGuiCol_TextSelectedBg, .40f);
    accent(ImGuiCol_NavCursor, .80f);
    set(ImGuiCol_ScrollbarBg, 0, 0, 0, 0);
    set(ImGuiCol_ModalWindowDimBg, 0, 0, 0, .45f);
}

void row(const char* label) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::SameLine(px(140));
    ImGui::SetNextItemWidth(-FLT_MIN);
}

bool section(const char* label, bool open) {
    ImGui::PushStyleColor(ImGuiCol_Header, {1, 1, 1, .055f});
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, {1, 1, 1, .10f});
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, {1, 1, 1, .14f});
    ImGui::PushFont(g_bold);
    const bool shown = ImGui::CollapsingHeader(label, open ? ImGuiTreeNodeFlags_DefaultOpen : 0);
    ImGui::PopFont();
    ImGui::PopStyleColor(3);
    return shown;
}

void heading(const char* label) {
    ImGui::Dummy({0, px(1)});
    ImGui::PushFont(g_bold);
    ImGui::TextUnformatted(label);
    ImGui::PopFont();
}

static bool accentButton(const char* label, ImVec2 size) {
    ImGui::PushStyleColor(ImGuiCol_Button, {kAccent.x, kAccent.y, kAccent.z, .92f});
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, kAccent);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, {kAccent.x * .88f, kAccent.y * .88f, kAccent.z * .88f, 1});
    ImGui::PushStyleColor(ImGuiCol_Text, {.10f, .08f, .05f, 1});
    ImGui::PushFont(g_bold);
    const bool pressed = ImGui::Button(label, size);
    ImGui::PopFont();
    ImGui::PopStyleColor(4);
    return pressed;
}
bool primary(const char* label, float width) { return accentButton(label, {width, 0}); }

bool segments(const char* id, int* value, const char* const* names, int count) {
    const float gap = px(3), width = (ImGui::GetContentRegionAvail().x - gap * (count - 1)) / count;
    bool changed = false;
    ImGui::PushID(id);
    ImGui::BeginGroup();
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {px(2), ImGui::GetStyle().FramePadding.y});
    for (int i = 0; i < count; ++i) {
        if (i) ImGui::SameLine(0, gap);
        if (*value == i) accentButton(names[i], {width, 0});
        else if (ImGui::Button(names[i], {width, 0})) { *value = i; changed = true; }
    }
    ImGui::PopStyleVar();
    ImGui::EndGroup();
    ImGui::PopID();
    return changed;
}

void note(const ImVec4& color, const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}
}
