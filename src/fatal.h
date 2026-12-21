// Last words: writes the reason to crash.log in the user profile, shows it, then quits.
#pragma once
[[noreturn]] void fatal(const char* format, ...);
void setFatalQuiet(bool quiet);            // no message box, for headless runs
void logUnhandledExceptions();             // access violations and the like
