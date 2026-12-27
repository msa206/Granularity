// Every file of sand-check-ui includes this first. It turns on the hooks that Dear ImGui has for tests, reports what
// ImGui complains about, and answers the file pickers of Windows, which nobody could click in a test.
#pragma once
#define IMGUI_ENABLE_TEST_ENGINE
void uiTestAssert(const char* what, int line);
#define IM_ASSERT(expression) ((expression) ? (void)0 : uiTestAssert(#expression, __LINE__))

#define _COMDLG32_                         // or its header takes them for functions of a DLL
#define GetOpenFileNameW uiTestPick
#define GetSaveFileNameW uiTestPick
