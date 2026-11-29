#pragma once
// A scene produces the exported volume fields at requested simulation times.

#include <memory>
#include <string>

#include "core/export_field.h"
#include "core/grid.h"
#include "io/config.h"

namespace sim {

class CheckpointWriter;
class CheckpointReader;

class Scene {
public:
    virtual ~Scene() = default;

    // Simulates forward to sim time t (seconds after detonation). Times only increase.
    virtual void advance_to(double t) = 0;

    // Current grid; may change between frames when the domain grows (same cell counts).
    virtual GridInfo grid() const = 0;
    // Computes one export field for the current state and copies it to `host`
    // (grid().count() floats). Scenes use their own scratch memory for this.
    virtual void export_field(ExportField f, float* host) = 0;

    // One line for the per-frame log (steps, solver iterations, extremes).
    virtual std::string status() { return {}; }
    // Per-stage timing since the last call when profiling is on (SceneConfig::profile), else empty.
    virtual std::string profile_report() { return {}; }
    virtual std::size_t memory_bytes() const { return 0; }
    // Rest fields for render-time detail, or null when the scene has none.
    virtual const RestFields* rest_fields() const { return nullptr; }

    // Checkpoints: the whole evolving state, so that a scene built from the same settings
    // and loaded from it continues exactly as the original run would have.
    virtual void save_checkpoint(CheckpointWriter& w) const = 0;
    virtual void load_checkpoint(CheckpointReader& r) = 0;
};

// Rest fields are computed only when they are exported.
inline bool wants_rest_fields(const SceneConfig& cfg) {
    if (!cfg.detail.enabled) return false;
    for (const std::string& f : cfg.output.fields) {
        if (f == "rest") return true;
    }
    return false;
}

std::unique_ptr<Scene> make_scene(const SceneConfig& cfg, Device dev);

}  // namespace sim
