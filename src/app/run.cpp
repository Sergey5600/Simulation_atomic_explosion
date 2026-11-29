#include "app/run.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include "app/background_worker.h"

#include "core/backend.h"
#include "core/grid.h"
#include "core/log.h"
#include "core/system.h"
#include "io/checkpoint.h"
#include "io/config.h"
#include "io/manifest.h"
#include "io/vdb_writer.h"
#include "preview/preview.h"
#include "scenes/scene.h"

namespace sim {

namespace {

bool wants(const std::vector<std::string>& fields, const char* name) {
    return std::find(fields.begin(), fields.end(), name) != fields.end();
}

void validate_fields(const std::vector<std::string>& fields) {
    static const char* known[] = {"density", "dust", "condensate", "temperature", "flame", "velocity", "vorticity", "age", "rest"};
    for (const std::string& f : fields) {
        if (std::none_of(std::begin(known), std::end(known), [&](const char* k) { return f == k; })) {
            throw std::runtime_error("unknown output field '" + f + "'");
        }
    }
}

std::string frame_file_name(const std::string& prefix, int number) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "_%04d.vdb", number);
    return prefix + buf;
}

// Emission-weighted centre and total emitted power (arbitrary units), for the Blender light rig.
void measure_light(const GridInfo& g, const std::vector<float>& flame, Float3& center, double& power) {
    double sum = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
    for (int k = 0; k < g.dims.z; ++k)
        for (int j = 0; j < g.dims.y; ++j)
            for (int i = 0; i < g.dims.x; ++i) {
                const double f = flame[std::size_t(g.index(i, j, k))];
                if (f <= 0.0) continue;
                const Float3 p = g.cell_center(i, j, k);
                sum += f;
                cx += f * p.x;
                cy += f * p.y;
                cz += f * p.z;
            }
    power = sum * double(g.dx) * g.dx * g.dx;
    center = sum > 0.0 ? Float3{float(cx / sum), float(cy / sum), float(cz / sum)} : Float3{};
}

// Bounds of the cells that would be visible in a render.
void measure_cloud(const GridInfo& g, const std::vector<float>& density, const std::vector<float>& dust,
                   const std::vector<float>& flame, Float3& lo, Float3& hi) {
    int i0 = g.dims.x, j0 = g.dims.y, k0 = g.dims.z, i1 = -1, j1 = -1, k1 = -1;
    for (int k = 0; k < g.dims.z; ++k)
        for (int j = 0; j < g.dims.y; ++j)
            for (int i = 0; i < g.dims.x; ++i) {
                const std::size_t idx = std::size_t(g.index(i, j, k));
                if (density[idx] <= 1e-3f && dust[idx] <= 1e-3f && flame[idx] <= 1e-4f) continue;
                i0 = std::min(i0, i), j0 = std::min(j0, j), k0 = std::min(k0, k);
                i1 = std::max(i1, i), j1 = std::max(j1, j), k1 = std::max(k1, k);
            }
    if (i1 < 0) {
        lo = hi = Float3{};
        return;
    }
    lo = g.origin + Float3{float(i0), float(j0), float(k0)} * g.dx;
    hi = g.origin + Float3{float(i1 + 1), float(j1 + 1), float(k1 + 1)} * g.dx;
}

// RMS vorticity over the visible volume, weighted by its density: the typical level the
// render-time detail is measured against, so the detail amount stays steady as the flow slows.
float rms_vorticity(const std::vector<float>& vort, const std::vector<float>& density, const std::vector<float>& dust,
                    const std::vector<float>& cond) {
    double sw = 0.0, swv = 0.0;
    for (std::size_t i = 0; i < vort.size(); ++i) {
        const double w = double(density[i]) + double(dust[i]) + double(cond[i]);
        if (w <= 1e-3) continue;
        sw += w;
        swv += w * double(vort[i]) * double(vort[i]);
    }
    return sw > 0.0 ? float(std::sqrt(swv / sw)) : 0.f;
}

// Host copies of one frame's export fields. With background writing there are two sets:
// the main thread downloads frame N + 1 into one while frame N is written from the other.
struct HostFrame {
    std::vector<float> density, dust, cond, temperature, flame, vx, vy, vz, vort, age;
    std::vector<float> rest[6];     // rest_a x, y, z, rest_b x, y, z (on the coarser rest grid)
    std::vector<float> stretch[3];  // distortion of rest_a, rest_b, and zeros (packed as a vector)
    GridInfo grid, rest_grid;
    bool has_rest = false;
    float rest_weight = -1.f;

    std::size_t bytes() const {
        std::size_t b = 0;
        for (const std::vector<float>* v : {&density, &dust, &cond, &temperature, &flame, &vx, &vy, &vz, &vort, &age})
            b += v->capacity() * sizeof(float);
        for (const std::vector<float>& v : rest) b += v.capacity() * sizeof(float);
        for (const std::vector<float>& v : stretch) b += v.capacity() * sizeof(float);
        return b;
    }
};

// Ctrl+C: finish the current frame, save a checkpoint and stop. A second Ctrl+C kills at once.
std::atomic<bool> g_stop_requested{false};

void on_interrupt(int) {
    g_stop_requested.store(true);
    std::signal(SIGINT, SIG_DFL);
}

// Manifest frames go into the checkpoint, so a resumed run rewrites manifest.json complete.
std::vector<unsigned char> pack_manifest_frames(const std::vector<ManifestFrame>& frames) {
    ByteWriter w;
    w.put(std::uint64_t(frames.size()));
    for (const ManifestFrame& f : frames) {
        w.put(f.number);
        w.put_string(f.file);
        w.put(f.sim_time);
        w.put(f.sim_dt);
        w.put(f.voxel_size);
        w.put(f.domain_min);
        w.put(f.domain_max);
        w.put(f.cloud_min);
        w.put(f.cloud_max);
        w.put(f.light_position);
        w.put(f.light_power);
        w.put(std::uint64_t(f.active_voxels));
        w.put(std::uint64_t(f.file_bytes));
        w.put(f.rest_weight);
        w.put(f.vorticity_ref);
    }
    return w.data();
}

std::vector<ManifestFrame> unpack_manifest_frames(std::vector<unsigned char> data) {
    ByteReader r(std::move(data));
    std::vector<ManifestFrame> frames(std::size_t(r.get<std::uint64_t>()));
    for (ManifestFrame& f : frames) {
        f.number = r.get<int>();
        f.file = r.get_string();
        f.sim_time = r.get<double>();
        f.sim_dt = r.get<double>();
        f.voxel_size = r.get<float>();
        f.domain_min = r.get<Float3>();
        f.domain_max = r.get<Float3>();
        f.cloud_min = r.get<Float3>();
        f.cloud_max = r.get<Float3>();
        f.light_position = r.get<Float3>();
        f.light_power = r.get<double>();
        f.active_voxels = std::size_t(r.get<std::uint64_t>());
        f.file_bytes = std::size_t(r.get<std::uint64_t>());
        f.rest_weight = r.get<float>();
        f.vorticity_ref = r.get<float>();
    }
    return frames;
}

double free_disk_bytes(const std::filesystem::path& dir) {
    std::error_code ec;
    const std::filesystem::space_info sp = std::filesystem::space(dir, ec);
    return ec ? -1.0 : double(sp.available);
}

}  // namespace

int run_scene(const RunOptions& opt) {
    SceneConfig cfg = load_scene(opt.scene_path);
    if (!opt.device.empty()) cfg.device = opt.device;
    if (!opt.output_dir.empty()) cfg.output.dir = opt.output_dir;
    if (opt.preview_every >= 0) cfg.output.preview_every = opt.preview_every;
    if (opt.slices_every >= 0) cfg.output.slices_every = opt.slices_every;
    if (opt.checkpoint_every >= 0) cfg.output.checkpoint_every = opt.checkpoint_every;
    if (opt.sync_write) cfg.output.async_write = false;
    cfg.profile = opt.profile;
    validate_fields(cfg.output.fields);

    const Device dev = parse_device(cfg.device);
    const GridInfo& g = cfg.grid;
    log_info("scene '%s' (%s) from %s", cfg.name.c_str(), cfg.type.c_str(), cfg.source_path.c_str());
    log_info("device: %s", device_description(dev).c_str());
    log_info("grid: %d x %d x %d cells, voxel %.3g m, domain %.0f x %.0f x %.0f m", g.dims.x, g.dims.y, g.dims.z,
             g.dx, g.extent().x, g.extent().y, g.extent().z);

    std::vector<double> times = cfg.output.schedule.frame_times();
    const std::size_t scheduled_frames = times.size();
    log_info("schedule: %s", describe(cfg.output.schedule, cfg.output.fps).c_str());
    if (opt.max_frames >= 0 && std::size_t(opt.max_frames) < times.size()) times.resize(std::size_t(opt.max_frames));

    const std::filesystem::path out_dir(cfg.output.dir);
    std::filesystem::create_directories(out_dir);
    const std::filesystem::path preview_dir = out_dir / "preview";
    if (cfg.output.preview_every > 0) std::filesystem::create_directories(preview_dir);
    const std::filesystem::path slice_dir = out_dir / "slices";
    if (cfg.output.slices_every > 0) std::filesystem::create_directories(slice_dir);
    const std::filesystem::path checkpoint_path = out_dir / "checkpoint.bin";
    const std::uint64_t config_hash = hash_file(cfg.source_path);

    std::unique_ptr<Scene> scene = make_scene(cfg, dev);
    log_info("memory: simulation %s (export reuses its scratch)", format_bytes(double(scene->memory_bytes())).c_str());
    if (dev == Device::CUDA) {
        const DeviceMemoryInfo mem = device_memory_info(dev);
        log_info("GPU memory: %s free of %s", format_bytes(double(mem.free_bytes)).c_str(),
                 format_bytes(double(mem.total_bytes)).c_str());
    }

    Manifest manifest;
    manifest.scene_name = cfg.name;
    manifest.prefix = cfg.output.prefix;
    manifest.fps = cfg.output.fps;
    manifest.world_scale = cfg.output.world_scale;
    manifest.fields = cfg.output.fields;

    // Resume from a checkpoint of an earlier run of this scene.
    std::size_t first_frame = 0;
    std::size_t total_bytes = 0;
    std::atomic<std::size_t> last_file_bytes{0};
    const bool have_checkpoint = std::filesystem::exists(checkpoint_path);
    if (opt.resume && have_checkpoint) {
        CheckpointReader r(checkpoint_path.string());
        const std::string type = r.get_string("run.scene_type");
        const Int3 dims = r.get<Int3>("run.dims");
        if (type != cfg.type || dims.x != g.dims.x || dims.y != g.dims.y || dims.z != g.dims.z ||
            r.get<std::uint32_t>("run.seed") != cfg.seed) {
            throw std::runtime_error(checkpoint_path.string() + " belongs to another scene (type, grid or seed differ): " +
                                     "delete it or start without --resume");
        }
        if (r.get<std::uint64_t>("run.config_hash") != config_hash) {
            log_warn("%s changed since the checkpoint was written: continuing with the new settings (the grid and "
                     "the solver state stay as they were)", cfg.source_path.c_str());
        }
        first_frame = std::size_t(r.get<std::uint64_t>("run.frames_done"));
        const double t_saved = r.get<double>("run.sim_time");
        if (first_frame == 0 || first_frame > scheduled_frames ||
            std::fabs(cfg.output.schedule.frame_times()[first_frame - 1] - t_saved) > 1e-9 * std::max(1.0, t_saved)) {
            throw std::runtime_error("the frame schedule changed since the checkpoint (frame " + std::to_string(first_frame) +
                                     " was at t = " + std::to_string(t_saved) + " s): delete " +
                                     checkpoint_path.string() + " or restore [[output.schedule]]");
        }
        const Timer load;
        scene->load_checkpoint(r);
        std::vector<unsigned char> blob(r.size_of("run.manifest"));
        r.get_bytes("run.manifest", blob.data(), blob.size());
        manifest.frames = unpack_manifest_frames(std::move(blob));
        total_bytes = std::size_t(r.get<std::uint64_t>("run.total_bytes"));
        last_file_bytes = std::size_t(r.get<std::uint64_t>("run.last_file_bytes"));
        device_synchronize(dev);
        log_info("resumed from %s: frames 1..%zu are done, continuing at t = %.4f s (loaded in %s)",
                 checkpoint_path.string().c_str(), first_frame, t_saved, format_seconds(load.seconds()).c_str());
        if (first_frame >= times.size()) {
            log_info("nothing left to do: %zu of %zu frames are written", first_frame, scheduled_frames);
            if (first_frame >= scheduled_frames) std::filesystem::remove(checkpoint_path);
            return 0;
        }
    } else if (opt.resume) {
        log_info("no checkpoint in %s: starting from the beginning", out_dir.string().c_str());
    } else if (have_checkpoint && cfg.output.checkpoint_every > 0) {
        log_warn("%s is from an earlier run and will be replaced; start with --resume to continue it instead",
                 checkpoint_path.string().c_str());
    }

    const std::size_t n = std::size_t(g.count());
    const bool want_velocity = wants(cfg.output.fields, "velocity");
    const bool want_vorticity = wants(cfg.output.fields, "vorticity") || cfg.output.slices_every > 0;
    const bool want_age = wants(cfg.output.fields, "age");
    if (wants(cfg.output.fields, "rest") && !scene->rest_fields()) {
        log_warn("output.fields has \"rest\" but this scene has no rest fields ([detail] enabled = false?)");
    }
    auto make_host_frame = [&] {
        HostFrame h;
        // Density, dust, cloud water, temperature and flame are always needed (light, bounds, previews).
        for (std::vector<float>* v : {&h.density, &h.dust, &h.cond, &h.temperature, &h.flame}) v->assign(n, 0.f);
        if (want_velocity)
            for (std::vector<float>* v : {&h.vx, &h.vy, &h.vz}) v->assign(n, 0.f);
        if (want_vorticity) h.vort.assign(n, 0.f);
        if (want_age) h.age.assign(n, 0.f);
        if (const RestFields* rest = scene->rest_fields()) {
            const std::size_t rn = std::size_t(rest->grid().count());
            for (std::vector<float>& v : h.rest) v.assign(rn, 0.f);
            for (std::vector<float>& v : h.stretch) v.assign(rn, 0.f);
        }
        return h;
    };
    std::vector<HostFrame> host_frames;
    host_frames.push_back(make_host_frame());
    if (cfg.output.async_write) {
        // A second set of host fields, plus room for OpenVDB to build the grids of the frame being written.
        const double set = double(host_frames[0].bytes());
        const double avail = double(host_available_memory());
        const double need = set + std::max(2.0 * 1024 * 1024 * 1024, 0.5 * set);
        if (avail > 0.0 && avail < need) {
            log_warn("only %s of RAM free, background writing needs about %s more: writing each frame before the next "
                     "(close other programs to get it back)",
                     format_bytes(avail).c_str(), format_bytes(need).c_str());
        } else {
            host_frames.push_back(make_host_frame());
            log_info("background writing: frame N is written while N + 1 is computed (%s of RAM for frame copies)",
                     format_bytes(2.0 * set).c_str());
        }
    }

    VdbWriteOptions vdb_opt;
    vdb_opt.world_scale = cfg.output.world_scale;
    vdb_opt.half_float = cfg.output.half_float;
    vdb_opt.tolerance = cfg.output.prune_tolerance;

    // Written only by the worker; read by the main thread after wait_idle().
    double t_write = 0.0;
    std::size_t frames_written = first_frame;

    // Declared after everything its jobs use, so it finishes (and joins) before those go away.
    BackgroundWorker worker;

    auto save_checkpoint = [&](std::size_t frames_done, double t) {
        worker.wait_idle();  // the manifest and the files of frames 1..frames_done are complete
        const double need = double(scene->memory_bytes()) + 1024.0 * 1024 * 1024;
        const double avail = free_disk_bytes(out_dir);
        if (avail >= 0.0 && avail < need) {
            log_warn("not enough disk space for a checkpoint (%s free, about %s needed): skipped",
                     format_bytes(avail).c_str(), format_bytes(need).c_str());
            return;
        }
        try {
            const Timer timer;
            CheckpointWriter w(checkpoint_path.string());
            w.put_string("run.scene_type", cfg.type);
            w.put_string("run.scene_name", cfg.name);
            w.put("run.dims", g.dims);
            w.put("run.seed", cfg.seed);
            w.put("run.config_hash", config_hash);
            w.put("run.frames_done", std::uint64_t(frames_done));
            w.put("run.sim_time", t);
            w.put("run.total_bytes", std::uint64_t(total_bytes));
            w.put("run.last_file_bytes", std::uint64_t(last_file_bytes.load()));
            const std::vector<unsigned char> blob = pack_manifest_frames(manifest.frames);
            w.put_bytes("run.manifest", blob.data(), blob.size());
            scene->save_checkpoint(w);
            w.commit();
            log_info("checkpoint after frame %zu: %s in %s (%s)", frames_done, format_bytes(double(w.bytes_written())).c_str(),
                     format_seconds(timer.seconds()).c_str(), checkpoint_path.string().c_str());
        } catch (const std::exception& e) {
            log_warn("checkpoint failed, the run goes on without it: %s", e.what());
        }
    };

    g_stop_requested.store(false);
    std::signal(SIGINT, on_interrupt);
    struct RestoreSignal {
        ~RestoreSignal() { std::signal(SIGINT, SIG_DFL); }
    } restore_signal;

    const Timer total;
    double t_sim = 0.0, t_download = 0.0, t_wait = 0.0;
    std::size_t last_checkpoint = first_frame;
    for (std::size_t f = first_frame; f < times.size(); ++f) {
        const int number = int(f) + 1;
        const double t = times[f];
        // Sim time covered by one video frame around this one: drives motion blur in slow motion.
        const double sim_dt = times.size() < 2 ? 1.0 / cfg.output.fps
                              : f == 0      ? times[1] - times[0]
                                            : times[f] - times[f - 1];

        // Stop with a clear message before the disk runs out instead of writing broken frames.
        {
            const double avail = free_disk_bytes(out_dir);
            const double need = 3.0 * 1024 * 1024 * 1024 + 2.0 * double(last_file_bytes.load());
            if (avail >= 0.0 && avail < need) {
                worker.wait_idle();
                throw std::runtime_error("only " + format_bytes(avail) + " free on the output disk before frame " +
                                         std::to_string(number) + ": free some space; frames 1.." +
                                         std::to_string(number - 1) + " are complete" +
                                         (last_checkpoint > 0 ? ", continue with --resume" : ""));
            }
        }
        Timer step;
        scene->advance_to(t);
        device_synchronize(dev);
        const double frame_sim = step.seconds();
        t_sim += frame_sim;

        // The set downloaded into now was last used two frames ago (one with sync writing).
        step.reset();
        worker.wait_until_at_most(host_frames.size() - 1);
        t_wait += step.seconds();

        step.reset();
        HostFrame& h = host_frames[f % host_frames.size()];
        scene->export_field(ExportField::Density, h.density.data());
        scene->export_field(ExportField::Dust, h.dust.data());
        scene->export_field(ExportField::Condensate, h.cond.data());
        scene->export_field(ExportField::Temperature, h.temperature.data());
        scene->export_field(ExportField::Flame, h.flame.data());
        if (want_velocity) {
            scene->export_field(ExportField::VelX, h.vx.data());
            scene->export_field(ExportField::VelY, h.vy.data());
            scene->export_field(ExportField::VelZ, h.vz.data());
        }
        if (want_vorticity) scene->export_field(ExportField::Vorticity, h.vort.data());
        if (want_age) scene->export_field(ExportField::Age, h.age.data());
        const RestFields* rest = scene->rest_fields();
        h.has_rest = rest != nullptr;
        h.rest_weight = -1.f;
        if (rest) {
            h.rest_grid = rest->grid();
            for (int c = 0; c < 6; ++c) {
                const Buffer<float>& b = rest->component(c / 3, c % 3);
                h.rest[c].resize(b.size());
                b.download(h.rest[c].data(), b.size());
            }
            const std::size_t rn = std::size_t(h.rest_grid.count());
            for (std::vector<float>& v : h.stretch) v.resize(rn);
            rest->distortion_to_host(0, h.stretch[0].data());
            rest->distortion_to_host(1, h.stretch[1].data());
            std::fill(h.stretch[2].begin(), h.stretch[2].end(), 0.f);
            h.rest_weight = rest->weight_a(t);
        }
        h.grid = scene->grid();  // the domain may have grown
        const std::string status = scene->status();
        const std::string prof = scene->profile_report();
        t_download += step.seconds();

        // Everything below works on host data only: compression, files, previews, manifest.
        worker.submit([&, number, t, sim_dt, frame_sim, status, prof, hp = &h] {
            const HostFrame& hf = *hp;
            const Timer write_timer;
            const GridInfo fg = hf.grid;
            VdbFrame frame;
            frame.grid = fg;
            if (wants(cfg.output.fields, "density")) frame.scalars.push_back({"density", hf.density.data()});
            if (wants(cfg.output.fields, "dust")) frame.scalars.push_back({"dust", hf.dust.data()});
            if (wants(cfg.output.fields, "condensate")) frame.scalars.push_back({"condensate", hf.cond.data()});
            if (wants(cfg.output.fields, "temperature")) frame.scalars.push_back({"temperature", hf.temperature.data()});
            if (wants(cfg.output.fields, "flame")) frame.scalars.push_back({"flame", hf.flame.data()});
            if (wants(cfg.output.fields, "vorticity")) frame.scalars.push_back({"vorticity", hf.vort.data()});
            if (want_age) frame.scalars.push_back({"age", hf.age.data()});
            if (want_velocity) {
                // Exported in world units per *video* second, so Blender's motion blur matches the slow motion.
                const float scale = float(cfg.output.world_scale * sim_dt * cfg.output.fps);
                frame.vectors.push_back({"velocity", hf.vx.data(), hf.vy.data(), hf.vz.data(), scale});
            }
            if (hf.has_rest) {
                // Texture coordinates for render-time noise: full precision, on the rest grid.
                frame.vectors.push_back({"rest_a", hf.rest[0].data(), hf.rest[1].data(), hf.rest[2].data(), 1.f, &hf.rest_grid, true});
                frame.vectors.push_back({"rest_b", hf.rest[3].data(), hf.rest[4].data(), hf.rest[5].data(), 1.f, &hf.rest_grid, true});
                // x = distortion of rest_a, y = of rest_b: the renderer weighs the two per voxel.
                frame.vectors.push_back({"rest_stretch", hf.stretch[0].data(), hf.stretch[1].data(), hf.stretch[2].data(),
                                         1.f, &hf.rest_grid, false});
            }
            frame.metadata["sim_time"] = float(t);
            frame.metadata["sim_dt"] = float(sim_dt);

            const std::string file = frame_file_name(cfg.output.prefix, number);
            const VdbWriteStats stats = write_vdb((out_dir / file).string(), frame, vdb_opt);
            total_bytes += stats.file_bytes;
            last_file_bytes.store(stats.file_bytes);

            ManifestFrame mf;
            mf.number = number;
            mf.file = file;
            mf.sim_time = t;
            mf.sim_dt = sim_dt;
            mf.voxel_size = fg.dx * cfg.output.world_scale;
            mf.domain_min = fg.origin * cfg.output.world_scale;
            mf.domain_max = (fg.origin + fg.extent()) * cfg.output.world_scale;
            measure_light(fg, hf.flame, mf.light_position, mf.light_power);
            measure_cloud(fg, hf.density, hf.dust, hf.flame, mf.cloud_min, mf.cloud_max);
            {
                Float3 lo, hi;  // cloud water counts as visible too
                measure_cloud(fg, hf.cond, hf.cond, hf.cond, lo, hi);
                if (hi.z > lo.z) {
                    if (mf.cloud_max.z > mf.cloud_min.z) {
                        mf.cloud_min = Float3{std::min(lo.x, mf.cloud_min.x), std::min(lo.y, mf.cloud_min.y), std::min(lo.z, mf.cloud_min.z)};
                        mf.cloud_max = Float3{std::max(hi.x, mf.cloud_max.x), std::max(hi.y, mf.cloud_max.y), std::max(hi.z, mf.cloud_max.z)};
                    } else {
                        mf.cloud_min = lo;
                        mf.cloud_max = hi;
                    }
                }
            }
            mf.cloud_min = mf.cloud_min * cfg.output.world_scale;
            mf.cloud_max = mf.cloud_max * cfg.output.world_scale;
            mf.light_position = mf.light_position * cfg.output.world_scale;
            mf.active_voxels = stats.active_voxels;
            mf.rest_weight = hf.rest_weight;
            if (want_vorticity) mf.vorticity_ref = rms_vorticity(hf.vort, hf.density, hf.dust, hf.cond);
            mf.file_bytes = stats.file_bytes;
            // A resumed run rewrites frames after its checkpoint: replace them in the manifest.
            while (!manifest.frames.empty() && manifest.frames.back().number >= number) manifest.frames.pop_back();
            manifest.frames.push_back(mf);
            write_manifest((out_dir / "manifest.json").string(), manifest);

            const std::size_t fi = std::size_t(number - 1);
            if (cfg.output.preview_every > 0 && (fi % std::size_t(cfg.output.preview_every) == 0 || fi + 1 == times.size())) {
                char name[32];
                std::snprintf(name, sizeof(name), "preview_%04d.png", number);
                PreviewInput pin{fg, hf.density.data(), hf.temperature.data(), hf.flame.data(), hf.dust.data(), hf.cond.data()};
                render_preview_png((preview_dir / name).string(), pin, PreviewOptions{});
            }
            if (cfg.output.slices_every > 0 && (fi % std::size_t(cfg.output.slices_every) == 0 || fi + 1 == times.size())) {
                char name[32];
                std::snprintf(name, sizeof(name), "slice_%04d.png", number);
                const SliceInput sin{fg, hf.density.data(), hf.dust.data(), hf.cond.data(), hf.vort.data()};
                render_slice_png((slice_dir / name).string(), sin);
            }
            const double written = write_timer.seconds();
            t_write += written;
            frames_written = fi + 1;

            log_info("frame %4d/%zu  t=%9.4f s  sim %s  write %s  active=%9zu voxels  file=%s  %s", number, times.size(), t,
                     format_seconds(frame_sim).c_str(), format_seconds(written).c_str(), stats.active_voxels,
                     format_bytes(double(stats.file_bytes)).c_str(), status.c_str());
            if (!prof.empty()) log_info("  profile: %s", prof.c_str());
        });
        if (host_frames.size() == 1) worker.wait_idle();

        const bool last = f + 1 == times.size();
        const bool stop = g_stop_requested.load();
        const int every = cfg.output.checkpoint_every;
        if (every > 0 && !last && (stop || number % every == 0)) {
            save_checkpoint(f + 1, t);
            last_checkpoint = f + 1;
        }
        if (stop && !last) {
            worker.wait_idle();
            log_info("stopped by Ctrl+C after frame %d of %zu%s", number, times.size(),
                     every > 0 ? ": continue later with --resume" : " (checkpoints are off: a restart begins at frame 1)");
            return 130;
        }
    }
    worker.wait_idle();

    if (times.size() >= scheduled_frames) {
        std::error_code ec;
        if (std::filesystem::remove(checkpoint_path, ec)) log_info("all frames done: checkpoint removed");
    } else if (cfg.output.checkpoint_every > 0 && last_checkpoint < times.size() && frames_written == times.size()) {
        // Stopped early by --frames: keep the state so a later --resume continues from here.
        save_checkpoint(times.size(), times.back());
    }

    log_info("done: %zu frames in %s (compute %s, download %s, waiting for the disk %s; writing %s%s), %s written to %s",
             times.size() - first_frame, format_seconds(total.seconds()).c_str(), format_seconds(t_sim).c_str(),
             format_seconds(t_download).c_str(), format_seconds(t_wait).c_str(), format_seconds(t_write).c_str(),
             host_frames.size() > 1 ? " in the background" : "", format_bytes(double(total_bytes)).c_str(),
             out_dir.string().c_str());
    return 0;
}

}  // namespace sim
