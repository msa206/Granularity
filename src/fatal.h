// Last words: writes the reason to crash.log in the user profile, shows it, then quits.
#pragma once
#include <stdexcept>

// The caller can release storage and retry these allocations. Other GPU failures remain fatal.
struct MemoryError : std::runtime_error { using std::runtime_error::runtime_error; };

[[noreturn]] void fatal(const char* format, ...);
void setFatalQuiet(bool quiet);            // no message box, for headless runs
void logUnhandledExceptions();             // access violations and the like
