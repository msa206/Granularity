// GPL-3.0-only. See LICENSING.md for the section 7 runtime linking permission.
// Files of a saved take, shared by the bake and the surfaces made from it.
#pragma once
#include "sim.h"
#include "nlohmann/json.hpp"
#define NOMINMAX
#include <windows.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

using Json = nlohmann::json;
namespace fs = std::filesystem;

inline void check(bool ok, const std::string& msg) { if (!ok) throw std::runtime_error(msg); }
inline std::string hex32(uint32_t v) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(8) << v;
    return out.str();
}
// The Windows routine uses the standard reflected CRC-32 polynomial.
inline uint32_t crc32(uint32_t seed,const void* data,size_t size) {
    using Crc = ULONG (WINAPI*)(ULONG,const void*,ULONG);
    static auto fn = reinterpret_cast<Crc>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"),"RtlComputeCrc32"));
    check(fn!=nullptr,"CRC-32 not available");
    for(auto p=static_cast<const char*>(data);size;) {
        const ULONG n=ULONG(std::min<size_t>(size,1u<<30));
        seed=fn(seed,p,n);
        p+=n;size-=n;
    }
    return seed;
}

// Windows refuses this while anything in it is open. Playback may read a file for a moment, so try again
inline void move(const fs::path& from, const fs::path& to, DWORD flags = 0, int retries = 500) {
    for (int retry = 0; !MoveFileExW(from.c_str(), to.c_str(), flags); ++retry) {
        const auto error = GetLastError();
        check(retry < retries && (error == ERROR_SHARING_VIOLATION || error == ERROR_ACCESS_DENIED),
              "Could not save this take. Close other apps that use its files and try again (Windows error " + std::to_string(error) + ")");
        Sleep(10);
    }
}
inline void publish(const fs::path& path, const std::string& text, bool replace = false) {
    fs::path tmp = path;
    tmp += L".part";
    std::ofstream f(tmp, std::ios::binary);
    f.write(text.data(), text.size());
    f.close();
    check(bool(f) && fs::file_size(tmp)==text.size(), "Write failed. Check free space and permissions");
    move(tmp, path, replace ? MOVEFILE_REPLACE_EXISTING : 0, replace ? 50 : 0);
}

// In front of the grains of a frame, which are ParticleSamples without `source` at a stride of 36
struct FrameHeader {
    char magic[8] = {'S','A','N','D','P','C','0','1'};
    uint32_t version = 1, stride = 36;
    int64_t frame;
    uint32_t count, flags = 0;
};
static_assert(sizeof(FrameHeader)==32 && offsetof(ParticleSample,source)==36);
