// The AMD build uses the HIP runtime of the graphics driver. It's loaded with the first call, so that Hardware can
// say what to do on a PC that doesn't have it. Windows would only name the missing file and not start the program.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <delayimp.h>
#include <cstring>

// These stand in for its functions then. The kernels register before main(), which ignores the result.
static int missing() { return 303; }       // hipErrorSharedObjectInitFailed
static const char* describe() { return "The driver doesn't have this function of AMD's HIP runtime."; }

static FARPROC WINAPI load(unsigned event, DelayLoadInfo* info) {
    if (_stricmp(info->szDll, "amdhip64_7.dll")) return nullptr;
    switch (event) {
        case dliNotePreLoadLibrary: {      // the driver's own before any other one in the PATH
            // Drivers before 2026 have version 6, and so does the newest one for RX 5000 and 6000. All that's used here
            // works the same with it, except for the time of an event. See Stamp in sim.cu
            char only[8]{};                // SAND_HIP=6 for a PC that has both
            GetEnvironmentVariableA("SAND_HIP", only, sizeof only);
            if (*only != '6')
                if (HMODULE runtime = LoadLibraryExW(L"amdhip64_7.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) return (FARPROC)runtime;
            return (FARPROC)LoadLibraryExW(L"amdhip64_6.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        }
        case dliFailLoadLib: return (FARPROC)GetModuleHandleW(nullptr);      // has none of them, so each one fails below
        case dliFailGetProc:
            return info->dlp.fImportByName && !strcmp(info->dlp.szProcName, "hipGetErrorString") ? (FARPROC)describe : (FARPROC)missing;
        default: return nullptr;
    }
}
extern "C" const PfnDliHook __pfnDliNotifyHook2 = load;
extern "C" const PfnDliHook __pfnDliFailureHook2 = load;
