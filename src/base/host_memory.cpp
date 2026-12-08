#include "base/host_memory.hpp"

#include <cstddef>
#include <string>

#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include <fstream>
#include <sstream>
#include <unistd.h>
#endif

namespace vm::base {

std::size_t current_memory() {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info),
                  &count) != KERN_SUCCESS)
        return 0U;
    return static_cast<std::size_t>(info.resident_size);
#elif defined(__linux__)
    std::size_t pages = 0U, resident = 0U;
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (!(std::ifstream("/proc/self/statm") >> pages >> resident) || page_size <= 0)
        return 0U;
    return resident * static_cast<std::size_t>(page_size);
#else
    return 0U;
#endif
}

std::string host_memory() {
    std::string out = "resident " + gb(current_memory()) + " in this process";
#if defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    std::size_t total_kb = 0U, available_kb = 0U;
    for (std::string line; std::getline(meminfo, line);) {
        std::istringstream fields(line);
        std::string key;
        std::size_t kb = 0U;
        fields >> key >> kb;
        if (key == "MemTotal:")
            total_kb = kb;
        else if (key == "MemAvailable:")
            available_kb = kb;
    }
    if (total_kb != 0U)
        out += ", " + gb(available_kb * 1024U) + " of " + gb(total_kb * 1024U) +
               " available on the host";
#endif
    return out;
}

} // namespace vm::base
