#pragma once
#include <atomic>
#include <functional>
#include <string>

struct HWND__;

struct Progress {
    std::string text;
    float part = -1;       // 0 to 1, negative if unknown
};

// Shows what a job on another thread is doing until done() is true. Windows draws this window
// without the GPU work of the app, so it keeps responding however heavy the job is.
// Without a cancel flag, its Cancel button is disabled.
void showProgress(HWND__* owner, const std::function<bool()>& done, const std::function<Progress()>& status,
                  std::atomic<bool>* cancel);
