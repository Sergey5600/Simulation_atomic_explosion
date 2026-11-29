#include "core/system.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fstream>
#include <string>
#endif

namespace sim {

std::uint64_t host_available_memory() {
#if defined(_WIN32)
    MEMORYSTATUSEX s;
    s.dwLength = sizeof(s);
    if (!GlobalMemoryStatusEx(&s)) return 0;
    return std::uint64_t(s.ullAvailPhys);
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    std::uint64_t value = 0;
    std::string unit;
    while (f >> key >> value >> unit) {
        if (key == "MemAvailable:") return value * 1024;
    }
    return 0;
#endif
}

}  // namespace sim
