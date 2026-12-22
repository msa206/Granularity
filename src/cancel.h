#pragma once
#include <atomic>

// Stops a long job that runs on another thread. The job checks the flag now and then.
struct Cancelled {};       // not a std::exception, so a job can't mistake it for an error
inline thread_local const std::atomic<bool>* cancelFlag = nullptr;
inline void stopIfCancelled() { if (cancelFlag && *cancelFlag) throw Cancelled{}; }
