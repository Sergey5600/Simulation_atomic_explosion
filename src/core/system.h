#pragma once
// Host system queries.

#include <cstdint>

namespace sim {

// Physical memory currently available to new allocations, in bytes (0 if unknown).
std::uint64_t host_available_memory();

}  // namespace sim
