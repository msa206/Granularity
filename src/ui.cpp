#include "ui.h"
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cfloat>
#include <map>
#include <string>
#include <type_traits>
#include <utility>

namespace ui {
static float g_scale = 1, g_fontScale = 1;
static ImFont* g_bold = nullptr;
static bool g_stacked = false, g_edited = false;

float px(float size) { return size * g_scale; }
bool takeEdits() { return std::exchange(g_edited, false); }
static bool edited(bool changed) { g_edited |= changed; return changed; }

void loadFonts(float scale) {
    ImFontAtlas* atlas = ImGui::GetIO().Fonts;
    g_fontScale = scale;
    char folder[MAX_PATH]{};
    const UINT length = GetWindowsDirectoryA(folder, MAX_PATH);
    auto load = [&](const char* name) -> ImFont* {
        const std::string path = std::string(folder, length < MAX_PATH ? length : 0) + "\\Fonts\\" + name;
        if (GetFileAttributesA(path.c_str()) == INVALID_FILE_ATTRIBUTES) return nullptr;
        return atlas->AddFontFromFileTTF(path.c_str(), 15 * scale, nullptr, atlas->GetGlyphRangesDefault());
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
    s.WindowPadding = {10, 8};
    s.FramePadding = {7, 4};
    s.CellPadding = {4, 2};
    s.ItemSpacing = {7, 5};
    s.ItemInnerSpacing = {5, 4};
    s.IndentSpacing = 14;
    s.ScrollbarSize = 11;
    s.GrabMinSize = 9;
    s.WindowBorderSize = 0;
    s.PopupBorderSize = 1;
    s.FrameRounding = 4;
    s.GrabRounding = 3;
    s.PopupRounding = 6;
    s.ScrollbarRounding = 6;
    s.TabRounding = 4;
    s.TabBarOverlineSize = 0;
    s.TabBarBorderSize = 0;
    s.TabCloseButtonMinWidthSelected = 0;  // only under the mouse
    s.DockingSeparatorSize = 2;
    s.WindowMenuButtonPosition = ImGuiDir_None;
    s.SeparatorTextBorderSize = 1;
    s.HoverDelayNormal = 0.5f;
    s.ScaleAllSizes(scale);

    const auto gray = [](float v, float a = 1) { return ImVec4(v, v * 1.01f, v * 1.03f, a); };
    const auto tint = [](float a) { return ImVec4(kAccent.x, kAccent.y, kAccent.z, a); };
    ImVec4* c = s.Colors;
    c[ImGuiCol_Text] = gray(0.89f);
    c[ImGuiCol_TextDisabled] = gray(0.55f);
    c[ImGuiCol_WindowBg] = gray(0.125f);
    c[ImGuiCol_ChildBg] = gray(0.125f, 0);
    c[ImGuiCol_PopupBg] = gray(0.15f, 0.98f);
    c[ImGuiCol_Border] = gray(0.27f);
    c[ImGuiCol_BorderShadow] = gray(0, 0);
    c[ImGuiCol_FrameBg] = gray(0.195f);
    c[ImGuiCol_FrameBgHovered] = gray(0.24f);
    c[ImGuiCol_FrameBgActive] = gray(0.28f);
    c[ImGuiCol_TitleBg] = c[ImGuiCol_TitleBgActive] = c[ImGuiCol_TitleBgCollapsed] = gray(0.095f);
    c[ImGuiCol_MenuBarBg] = gray(0.095f);
    c[ImGuiCol_ScrollbarBg] = gray(0, 0);
    c[ImGuiCol_ScrollbarGrab] = gray(0.30f);
    c[ImGuiCol_ScrollbarGrabHovered] = gray(0.38f);
    c[ImGuiCol_ScrollbarGrabActive] = gray(0.45f);
    c[ImGuiCol_CheckMark] = kAccent;
    c[ImGuiCol_SliderGrab] = gray(0.40f);              // dark enough to read the value on top of it
    c[ImGuiCol_SliderGrabActive] = {kAccent.x * 0.66f, kAccent.y * 0.66f, kAccent.z * 0.66f, 1};
    c[ImGuiCol_Button] = gray(0.21f);
    c[ImGuiCol_ButtonHovered] = gray(0.28f);
    c[ImGuiCol_ButtonActive] = gray(0.34f);
    c[ImGuiCol_Header] = tint(0.28f);
    c[ImGuiCol_HeaderHovered] = gray(0.25f);
    c[ImGuiCol_HeaderActive] = tint(0.40f);
    c[ImGuiCol_Separator] = gray(0.075f);
    c[ImGuiCol_SeparatorHovered] = tint(0.6f);
    c[ImGuiCol_SeparatorActive] = kAccent;
    c[ImGuiCol_ResizeGrip] = gray(0, 0);
    c[ImGuiCol_ResizeGripHovered] = tint(0.5f);
    c[ImGuiCol_ResizeGripActive] = kAccent;
    c[ImGuiCol_Tab] = c[ImGuiCol_TabDimmed] = gray(0.095f);
    c[ImGuiCol_TabHovered] = gray(0.20f);
    c[ImGuiCol_TabSelected] = c[ImGuiCol_TabDimmedSelected] = gray(0.125f);
    c[ImGuiCol_TabSelectedOverline] = c[ImGuiCol_TabDimmedSelectedOverline] = gray(0, 0);
    c[ImGuiCol_DockingPreview] = tint(0.5f);
    c[ImGuiCol_DockingEmptyBg] = gray(0.08f);
    c[ImGuiCol_PlotLines] = gray(0.7f);
    c[ImGuiCol_PlotLinesHovered] = c[ImGuiCol_PlotHistogram] = c[ImGuiCol_PlotHistogramHovered] = kAccent;
    c[ImGuiCol_TableHeaderBg] = gray(0.16f);
    c[ImGuiCol_TableBorderStrong] = c[ImGuiCol_TableBorderLight] = gray(0.20f);
    c[ImGuiCol_TableRowBg] = gray(0, 0);
    c[ImGuiCol_TableRowBgAlt] = {1, 1, 1, 0.022f};
    c[ImGuiCol_TextLink] = kAccent;
    c[ImGuiCol_TextSelectedBg] = tint(0.40f);
    c[ImGuiCol_DragDropTarget] = kAccent;
    c[ImGuiCol_NavCursor] = kAccent;
    c[ImGuiCol_NavWindowingHighlight] = tint(0.7f);
    c[ImGuiCol_NavWindowingDimBg] = {0, 0, 0, 0.30f};
    c[ImGuiCol_ModalWindowDimBg] = {0, 0, 0, 0.55f};
}

void tip(const char* text) {
    if (!text || !ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled)) return;
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(px(320));
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

void heading(const char* text) {
    ImGui::PushFont(g_bold);
    ImGui::TextUnformatted(text);
    ImGui::PopFont();
}

void note(const ImVec4& color, const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

bool section(const char* title, bool open) {
    ImGuiStorage* states = ImGui::GetStateStorage();
    const ImGuiID id = ImGui::GetID(title);
    bool shown = states->GetBool(id, open);
    const ImVec2 p = ImGui::GetCursorScreenPos(), size(std::max(ImGui::GetContentRegionAvail().x, 1.0f), ImGui::GetFrameHeight());
    if (ImGui::InvisibleButton(title, size)) states->SetBool(id, shown = !shown);
    ImDrawList* d = ImGui::GetWindowDrawList();
    d->AddRectFilled(p, {p.x + size.x, p.y + size.y}, IM_COL32(255, 255, 255, ImGui::IsItemActive() ? 28 : ImGui::IsItemHovered() ? 20 : 10),
                     ImGui::GetStyle().FrameRounding);
    const float h = px(3.5f), x = p.x + px(11), y = p.y + size.y * 0.5f;
    const ImU32 color = ImGui::GetColorU32(ImGuiCol_Text);
    const ImVec2 down[3] = {{x - h, y - h * 0.5f}, {x, y + h * 0.5f}, {x + h, y - h * 0.5f}}, right[3] = {{x - h * 0.5f, y - h}, {x + h * 0.5f, y}, {x - h * 0.5f, y + h}};
    d->AddPolyline(shown ? down : right, 3, color, 0, px(1.6f));
    d->AddText(g_bold, ImGui::GetFontSize(), {p.x + px(26), p.y + ImGui::GetStyle().FramePadding.y}, color, title);
    return shown;
}

bool beginRows(const char* id, bool stack) {
    g_stacked = stack && ImGui::GetContentRegionAvail().x < px(270);
    if (!ImGui::BeginTable(id, g_stacked ? 1 : 2, ImGuiTableFlags_SizingStretchProp)) return false;
    ImGui::TableSetupColumn("name", 0, 0.42f);
    if (!g_stacked) ImGui::TableSetupColumn("value", 0, 0.58f);
    return true;
}
void endRows() { ImGui::EndTable(); }

void row(const char* label, const char* text) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    if (!g_stacked) ImGui::AlignTextToFramePadding();
    const ImVec4 c = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    ImGui::PushStyleColor(ImGuiCol_Text, {c.x * 0.8f, c.y * 0.8f, c.z * 0.8f, c.w});
    ImGui::TextUnformatted(label);
    ImGui::PopStyleColor();
    tip(text);
    ImGui::TableNextColumn();
    ImGui::SetNextItemWidth(-FLT_MIN);
}

template <class Control>
static bool labelled(const char* label, const char* text, Control control) {
    ImGui::PushID(label);
    row(label, text);
    const bool changed = control();
    tip(text);
    ImGui::PopID();
    return changed;
}
bool row(const char* label, float* value, float lo, float hi, const char* format, const char* text, ImGuiSliderFlags flags) {
    return labelled(label, text, [&] { return slider("##v", value, lo, hi, format, flags); });
}
bool row(const char* label, int* value, int lo, int hi, const char* format, const char* text, ImGuiSliderFlags flags) {
    return labelled(label, text, [&] { return slider("##v", value, lo, hi, format, flags); });
}
bool row(const char* label, bool* value, const char* text) {
    return labelled(label, text, [&] { return edited(ImGui::Checkbox("##v", value)); });
}

template <class T>
static bool typedDrag(const char* id, T* value, float speed, T lo, T hi, const char* format) {
    T next = *value;
    const bool changed = ImGui::DragScalar(id, std::is_same_v<T, int> ? ImGuiDataType_S32 : ImGuiDataType_Float, &next, speed, &lo, &hi, format,
                                           ImGuiSliderFlags_AlwaysClamp);
    // The mouse can move a little during a double click, which isn't meant to change anything
    if (!changed || (ImGui::IsMouseDown(0) && !ImGui::IsMouseDragging(0))) return false;
    *value = next;
    return edited(true);
}
bool drag(const char* id, float* value, float speed, float lo, float hi, const char* format) { return typedDrag(id, value, speed, lo, hi, format); }
bool drag(const char* id, int* value, float speed, int lo, int hi) { return typedDrag(id, value, speed, lo, hi, "%d"); }
bool rowDrag(const char* label, float* value, float speed, float lo, float hi, const char* format, const char* text) {
    return labelled(label, text, [&] { return drag("##v", value, speed, lo, hi, format); });
}
bool rowDrag(const char* label, int* value, float speed, int lo, int hi, const char* text) {
    return labelled(label, text, [&] { return drag("##v", value, speed, lo, hi); });
}
bool rowDrag3(const char* label, float* value, float speed, float lo, float hi, const char* format, const char* text) {
    return labelled(label, text, [&] {
        static constexpr ImU32 axes[3] = {IM_COL32(200, 62, 58, 255), IM_COL32(88, 170, 76, 255), IM_COL32(72, 112, 200, 255)};
        const float gap = px(3), width = (ImGui::GetContentRegionAvail().x - 2 * gap) / 3;
        bool changed = false;
        ImGui::BeginGroup();
        for (int i = 0; i < 3; ++i) {
            if (i) ImGui::SameLine(0, gap);
            ImGui::PushID(i);
            ImGui::SetNextItemWidth(width);
            changed |= drag("##v", value + i, speed, lo, hi, format);
            const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
            ImGui::GetWindowDrawList()->AddRectFilled(a, {a.x + px(2), b.y}, axes[i], px(1));
            ImGui::PopID();
        }
        ImGui::EndGroup();
        return changed;
    });
}
bool rowColor(const char* label, float* rgb) {
    return labelled(label, nullptr, [&] { return edited(ImGui::ColorEdit3("##v", rgb, ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel)); });
}
bool rowChoice(const char* label, int* value, const char* names, const char* text) {
    return labelled(label, text, [&] { return edited(ImGui::Combo("##v", value, names)); });
}
void rowText(const char* label, const std::string& value, const char* text) {
    row(label, text);
    if (!g_stacked) ImGui::AlignTextToFramePadding();
    ImGui::PushTextWrapPos(0);
    ImGui::TextUnformatted(value.c_str());
    ImGui::PopTextWrapPos();
    tip(text);
}

void drawIcon(ImDrawList* d, Icon icon, ImVec2 c, float s, ImU32 col) {
    const float h = s * 0.5f, t = std::max(1.0f, s * 0.11f);
    const auto at = [&](float x, float y) { return ImVec2(c.x + x * h, c.y + y * h); };
    const auto bar = [&](float x0, float x1) { d->AddRectFilled(at(x0, -0.85f), at(x1, 0.85f), col, h * 0.15f); };
    switch (icon) {
        case Icon::Play: d->AddTriangleFilled(at(-0.62f, -0.9f), at(0.92f, 0), at(-0.62f, 0.9f), col); break;
        case Icon::Pause: bar(-0.7f, -0.18f); bar(0.18f, 0.7f); break;
        case Icon::Forward: bar(0.5f, 0.85f); d->AddTriangleFilled(at(-0.75f, -0.85f), at(0.42f, 0), at(-0.75f, 0.85f), col); break;
        case Icon::Back: bar(-0.85f, -0.5f); d->AddTriangleFilled(at(0.75f, -0.85f), at(0.75f, 0.85f), at(-0.42f, 0), col); break;
        case Icon::Start:
            bar(-0.95f, -0.68f);
            d->AddTriangleFilled(at(0.15f, -0.8f), at(0.15f, 0.8f), at(-0.6f, 0), col);
            d->AddTriangleFilled(at(0.95f, -0.8f), at(0.95f, 0.8f), at(0.2f, 0), col);
            break;
        case Icon::End:
            bar(0.68f, 0.95f);
            d->AddTriangleFilled(at(-0.15f, -0.8f), at(0.6f, 0), at(-0.15f, 0.8f), col);
            d->AddTriangleFilled(at(-0.95f, -0.8f), at(-0.2f, 0), at(-0.95f, 0.8f), col);
            break;
        case Icon::Loop:                   // an arrow around
            d->PathArcTo(c, h * 0.75f, -0.5f, 4.4f, 24);
            d->PathStroke(col, 0, t);
            d->AddTriangleFilled(at(0.42f, -0.72f), at(1.02f, -0.72f), at(0.72f, -0.1f), col);
            break;
        case Icon::Hold:                   // clock
            d->AddCircle(c, h * 0.85f, col, 24, t);
            d->AddLine(c, at(0, -0.5f), col, t);
            d->AddLine(c, at(0.38f, 0.2f), col, t);
            break;
        case Icon::Scene:                  // clapper
            d->AddRect(at(-1, -0.35f), at(1, 0.85f), col, h * 0.2f, 0, t);
            d->AddLine(at(-1, -0.45f), at(0.9f, -0.95f), col, t * 1.6f);
            break;
        case Icon::Material: d->AddCircleFilled(c, h * 0.85f, col, 20); break;
        case Icon::Source: d->AddRectFilled(at(-0.8f, -0.8f), at(0.8f, 0.8f), col, h * 0.2f); break;
        case Icon::Emitter:                // an outlet with grains below it
            d->AddRectFilled(at(-0.9f, -0.95f), at(0.9f, -0.45f), col, h * 0.15f);
            for (int i = 0; i < 5; ++i) d->AddCircleFilled(at(-0.6f + 0.3f * i, i % 2 ? 0.65f : 0.1f), h * 0.2f, col, 8);
            break;
        case Icon::Collider: d->AddTriangleFilled(at(0, -1), at(1, 0.75f), at(-1, 0.75f), col); break;
        case Icon::World:
            d->AddCircle(c, h * 0.92f, col, 24, t);
            d->AddEllipse(c, {h * 0.4f, h * 0.92f}, col, 0, 20, t);
            d->AddLine(at(-0.9f, 0), at(0.9f, 0), col, t);
            break;
        case Icon::View:                   // camera
            d->AddRectFilled(at(-1, -0.55f), at(0.35f, 0.55f), col, h * 0.2f);
            d->AddTriangleFilled(at(0.4f, 0), at(1, -0.55f), at(1, 0.55f), col);
            break;
    }
}

bool iconButton(const char* id, Icon icon, const char* text, bool active, float width) {
    const float height = ImGui::GetFrameHeight();
    const ImVec2 size(width > 0 ? width : height * 1.25f, height), p = ImGui::GetCursorScreenPos();
    const bool pressed = ImGui::InvisibleButton(id, size), held = ImGui::IsItemActive();
    ImDrawList* d = ImGui::GetWindowDrawList();
    const bool hovered = ImGui::IsItemHovered();
    if (held || hovered || active)
        d->AddRectFilled(p, {p.x + size.x, p.y + size.y}, IM_COL32(255, 255, 255, held ? 44 : hovered ? 28 : 16), ImGui::GetStyle().FrameRounding);
    drawIcon(d, icon, {p.x + size.x * 0.5f, p.y + size.y * 0.5f}, ImGui::GetFontSize() * 0.82f, active ? ImGui::GetColorU32(kAccent) : ImGui::GetColorU32(ImGuiCol_Text));
    tip(text);
    return pressed;
}

float segmentsWidth(const char* const* names, int count) {
    float width = float(count - 1);
    for (int i = 0; i < count; ++i) width += ImGui::CalcTextSize(names[i]).x + 2 * ImGui::GetStyle().FramePadding.x;
    return width;
}
bool segments(const char* id, int* value, const char* const* names, const char* const* tips, int count) {
    bool changed = false;
    ImGui::PushID(id);
    ImDrawList* d = ImGui::GetWindowDrawList();
    const ImGuiStyle& s = ImGui::GetStyle();
    for (int i = 0; i < count; ++i) {
        if (i) ImGui::SameLine(0, 1);
        const ImVec2 size(ImGui::CalcTextSize(names[i]).x + s.FramePadding.x * 2, ImGui::GetFrameHeight()), p = ImGui::GetCursorScreenPos();
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("s", size) && *value != i) { *value = i; changed = true; }
        const ImDrawFlags corners = i == 0 ? ImDrawFlags_RoundCornersLeft : i == count - 1 ? ImDrawFlags_RoundCornersRight : ImDrawFlags_RoundCornersNone;
        const ImVec4 back = *value == i ? kAccent : ImGui::IsItemHovered() ? ImVec4(.29f, .298f, .314f, .92f) : ImVec4(.173f, .176f, .188f, .88f);
        d->AddRectFilled(p, {p.x + size.x, p.y + size.y}, ImGui::GetColorU32(back), s.FrameRounding, corners);
        d->AddText({p.x + s.FramePadding.x, p.y + s.FramePadding.y}, *value == i ? ImGui::GetColorU32({.08f, .063f, .055f, 1}) : ImGui::GetColorU32(ImGuiCol_Text), names[i]);
        if (tips) tip(tips[i]);
        ImGui::PopID();
    }
    ImGui::PopID();
    return changed;
}

bool primary(const char* label, float width) {
    ImGui::PushStyleColor(ImGuiCol_Button, kAccent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, {.98f, .79f, .49f, 1});
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, {.85f, .63f, .31f, 1});
    ImGui::PushStyleColor(ImGuiCol_Text, {.08f, .063f, .055f, 1});
    const bool pressed = ImGui::Button(label, {width, 0});
    ImGui::PopStyleColor(4);
    return pressed;
}

// A click would move the slider before the second one of a double click opens its text box, and that
// can disturb the sand for good. So a click only counts once no other one can follow.
template <class T>
static bool typedSlider(const char* label, T* value, T lo, T hi, const char* format, ImGuiSliderFlags flags) {
    struct Click { T value; int frame; };
    static std::map<ImGuiID, Click> clicked;   // the values that clicks are about to set
    ImGuiIO& io = ImGui::GetIO();
    const ImGuiID id = ImGui::GetID(label);
    const bool click = ImGui::IsMouseClicked(0), type = ImGui::IsMouseDoubleClicked(0) && clicked.erase(id);
    auto waiting = clicked.find(id);
    if (waiting != clicked.end() && waiting->second.frame < ImGui::GetFrameCount() - 1) {   // it was gone in between
        clicked.erase(waiting);
        waiting = clicked.end();
    }
    const T old = *value;
    T next = waiting == clicked.end() ? old : waiting->second.value;
    const bool ctrl = io.KeyCtrl;
    io.KeyCtrl |= type;                    // ImGui only opens a slider's text box on Ctrl+click
    ImGui::SliderScalar(label, std::is_same_v<T, int> ? ImGuiDataType_S32 : ImGuiDataType_Float, &next, &lo, &hi, format,
                        flags | ImGuiSliderFlags_AlwaysClamp);
    io.KeyCtrl = ctrl;
    const bool first = click && !type && !ctrl && ImGui::IsItemActivated();
    const bool late = click || ImGui::IsMouseDragging(0) || ImGui::GetTime() - io.MouseClickedTime[0] >= io.MouseDoubleClickTime;
    if (first || (waiting != clicked.end() && !late)) {
        clicked[id] = {next, ImGui::GetFrameCount()};
        return false;
    }
    clicked.erase(id);
    *value = next;
    return edited(next != old);
}
bool slider(const char* id, float* value, float lo, float hi, const char* format, ImGuiSliderFlags flags) {
    return typedSlider(id, value, lo, hi, format, flags);
}
bool slider(const char* id, int* value, int lo, int hi, const char* format, ImGuiSliderFlags flags) {
    return typedSlider(id, value, lo, hi, format, flags);
}
}
