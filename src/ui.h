// Look of the interface and the few widgets it is made of. Fracture has the same ones.
#pragma once
#include <imgui.h>
#include <string>

namespace ui {
constexpr ImVec4 kAccent{.93f, .71f, .38f, 1};
constexpr ImVec4 kGood{.38f, .78f, .47f, 1}, kWarn{.94f, .72f, .27f, 1}, kBad{.93f, .33f, .29f, 1};

float px(float size);                      // at the display's scale; sizes below are for 100%
void loadFonts(float scale);               // once, before the first frame
void setScale(float scale);                // colors and spacing, again whenever the scale changes

// Two columns, name and value. In a narrow panel the value goes below its name instead.
bool beginRows(const char* id, bool stack = true);
void endRows();
void row(const char* label, const char* text = nullptr);   // the next control fills the value column
// These return true while their value changes. All of them keep it inside the range
bool row(const char* label, float* value, float lo, float hi, const char* format, const char* text = nullptr, ImGuiSliderFlags flags = 0);
bool row(const char* label, int* value, int lo, int hi, const char* format, const char* text = nullptr, ImGuiSliderFlags flags = 0);
bool row(const char* label, bool* value, const char* text = nullptr);
bool rowDrag(const char* label, float* value, float speed, float lo, float hi, const char* format, const char* text = nullptr);
bool rowDrag(const char* label, int* value, float speed, int lo, int hi, const char* text = nullptr);
bool rowDrag3(const char* label, float* value, float speed, float lo, float hi, const char* format, const char* text = nullptr);
bool rowColor(const char* label, float* rgb);
bool rowChoice(const char* label, int* value, const char* names, const char* text = nullptr);   // names end with \0
void rowText(const char* label, const std::string& value, const char* text = nullptr);

bool section(const char* title, bool open = true);
void tip(const char* text);                // for the last item
void heading(const char* text);
void note(const ImVec4& color, const char* text);   // wrapped to the panel

enum class Icon { Start, Back, Play, Pause, Forward, End, Loop, Hold, Scene, Material, Source, Emitter, Collider, World, View };
void drawIcon(ImDrawList* list, Icon icon, ImVec2 center, float size, ImU32 color);
bool iconButton(const char* id, Icon icon, const char* text, bool active = false, float width = 0);
bool segments(const char* id, int* value, const char* const* names, const char* const* tips, int count);   // pick one of a few
float segmentsWidth(const char* const* names, int count);
bool primary(const char* label, float width = 0);

// Double-click or Ctrl+click to type a value. It stays inside the range.
bool slider(const char* id, float* value, float lo, float hi, const char* format, ImGuiSliderFlags flags = 0);
bool slider(const char* id, int* value, int lo, int hi, const char* format, ImGuiSliderFlags flags = 0);

bool drag(const char* id, float* value, float speed, float lo, float hi, const char* format);
bool drag(const char* id, int* value, float speed, int lo, int hi);

bool takeEdits();                          // whether a value has changed since the last call
}
