#include "fatal.h"
#define NOMINMAX
#include <windows.h>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>

static bool g_quiet = false;
void setFatalQuiet(bool quiet) { g_quiet = quiet; }

static void report(const char* text) {
    fprintf(stderr, "%s\n", text);
    fflush(stderr);
    wchar_t base[32768];
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, 32768);
    bool saved = false;
    if (n && n < 32768) {
        std::wstring folder = std::wstring(base) + L"\\Granularity";
        CreateDirectoryW(folder.c_str(), nullptr);
        if (FILE* f = _wfopen((folder + L"\\crash.log").c_str(), L"a")) {
            SYSTEMTIME t;
            GetLocalTime(&t);
            fprintf(f, "%04d-%02d-%02d %02d:%02d:%02d  %s\n", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, text);
            saved = fclose(f) == 0;
        }
    }
    if (!g_quiet) {
        std::string message(text);
        if (saved) message += "\n\nDetails in %LOCALAPPDATA%\\Granularity\\crash.log";
        MessageBoxA(nullptr, message.c_str(), "Granularity stopped", MB_ICONERROR | MB_TOPMOST);
    }
}
void fatal(const char* format, ...) {
    char text[1024];
    va_list a;
    va_start(a, format);
    vsnprintf(text, sizeof text, format, a);
    va_end(a);
    report(text);
    TerminateProcess(GetCurrentProcess(), 3);   // the GPU state is unusable, skip cleanup
    abort();
}
void logUnhandledExceptions() {
    SetUnhandledExceptionFilter([](EXCEPTION_POINTERS* e) -> LONG {
        char text[160];
        snprintf(text, sizeof text, "Unexpected failure. Restart Granularity and check your graphics driver. Error 0x%08lX at module+0x%llX", e->ExceptionRecord->ExceptionCode,
                 (unsigned long long)((char*)e->ExceptionRecord->ExceptionAddress - (char*)GetModuleHandleA(nullptr)));
        report(text);
        return EXCEPTION_EXECUTE_HANDLER;
    });
}
