#pragma once

#include <string>

namespace sim {

struct RunOptions {
    std::string scene_path;
    std::string device;         // overrides [scene].device when non-empty
    std::string output_dir;     // overrides [output].dir when non-empty
    int max_frames = -1;        // export at most this many frames (-1 = all)
    int preview_every = -1;     // overrides [output].preview_every when >= 0
    int slices_every = -1;      // overrides [output].slices_every when >= 0
    bool profile = false;       // per-stage step timing in the log
    int checkpoint_every = -1;  // overrides [output].checkpoint_every when >= 0
    bool resume = false;        // continue from <out>/checkpoint.bin when it exists
    bool sync_write = false;    // write each frame before computing the next ([output].async_write = false)
};

// Runs a scene end to end; returns a process exit code.
int run_scene(const RunOptions& opt);

}  // namespace sim
