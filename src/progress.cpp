#include "progress.h"
#define NOMINMAX
#include <windows.h>
#include <commctrl.h>
#include <algorithm>

// Task dialogs need version 6 of the common controls.
#pragma comment(linker, "\"/manifestdependency:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")

namespace {
struct Window {
    const std::function<bool()>& done;
    const std::function<Progress()>& status;
    std::atomic<bool>* cancel;
    std::string text;
    bool measured = false, closing = false;

    void update(HWND window) {
        Progress now = status();
        if (cancel && *cancel) now = {"Cancelling...", -1};
        if (now.text != text) {
            text = now.text;
            SendMessageW(window, TDM_SET_ELEMENT_TEXT, TDE_MAIN_INSTRUCTION, (LPARAM)std::wstring(text.begin(), text.end()).c_str());
        }
        if (measured != (now.part >= 0)) {
            measured = !measured;
            SendMessageW(window, TDM_SET_MARQUEE_PROGRESS_BAR, !measured, 0);
            if (!measured) SendMessageW(window, TDM_SET_PROGRESS_BAR_MARQUEE, TRUE, 0);
        }
        if (measured) SendMessageW(window, TDM_SET_PROGRESS_BAR_POS, WPARAM(100 * std::min(now.part, 1.0f)), 0);
    }

    static HRESULT CALLBACK event(HWND window, UINT message, WPARAM button, LPARAM, LONG_PTR data) {
        Window& w = *(Window*)data;
        if (message == TDN_CREATED) {
            SendMessageW(window, TDM_SET_PROGRESS_BAR_MARQUEE, TRUE, 0);
            SendMessageW(window, TDM_ENABLE_BUTTON, IDCANCEL, w.cancel != nullptr);
            w.update(window);
        } else if (message == TDN_TIMER) {         // five times a second
            if (!w.done()) { w.update(window); return S_OK; }
            w.closing = true;
            SendMessageW(window, TDM_ENABLE_BUTTON, IDCANCEL, TRUE);
            SendMessageW(window, TDM_CLICK_BUTTON, IDCANCEL, 0);
        } else if (message == TDN_BUTTON_CLICKED && button == IDCANCEL && !w.closing) {
            if (w.cancel) *w.cancel = true;
            SendMessageW(window, TDM_ENABLE_BUTTON, IDCANCEL, FALSE);
            w.update(window);
            return S_FALSE;                        // stays open until the job has stopped
        }
        return S_OK;
    }
};
}

void showProgress(HWND owner, const std::function<bool()>& done, const std::function<Progress()>& status,
                  std::atomic<bool>* cancel) {
    Window state{done, status, cancel};
    TASKDIALOGCONFIG config{sizeof config};
    config.hwndParent = owner;
    config.dwFlags = TDF_SHOW_MARQUEE_PROGRESS_BAR | TDF_CALLBACK_TIMER | TDF_POSITION_RELATIVE_TO_WINDOW;
    config.dwCommonButtons = TDCBF_CANCEL_BUTTON;
    config.pszWindowTitle = L"Granularity";
    config.pszMainInstruction = L"Working...";
    config.pfCallback = Window::event;
    config.lpCallbackData = (LONG_PTR)&state;
    TaskDialogIndirect(&config, nullptr, nullptr, nullptr);
}
