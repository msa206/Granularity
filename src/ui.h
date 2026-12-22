// Look of the control panel: colors, fonts and rows with their label on the left.
#pragma once
#include <imgui.h>

namespace ui {
constexpr ImVec4 kAccent{.93f, .71f, .38f, 1}, kGood{.54f, .89f, .77f, 1}, kWarn{1, .75f, .3f, 1};

float px(float size);                      // at the display's scale; sizes below are for 100%
void loadFonts(float scale);               // once, before the first frame
void setScale(float scale);                // colors and spacing, again whenever the scale changes

void row(const char* label);               // the next control fills the rest of the line
bool section(const char* label, bool open = false);
void heading(const char* label);
bool segments(const char* id, int* value, const char* const* names, int count);   // pick one of a few
bool primary(const char* label, float width);
void note(const ImVec4& color, const char* text);   // wrapped to the panel
}
