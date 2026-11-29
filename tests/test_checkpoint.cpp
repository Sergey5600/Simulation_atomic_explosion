#include <doctest/doctest.h>

#include <omp.h>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "app/background_worker.h"
#include "io/checkpoint.h"
#include "io/config.h"
#include "scenes/scene.h"

using namespace sim;

namespace {

std::filesystem::path temp_path(const char* name) {
    return std::filesystem::temp_directory_path() / name;
}

// A small surface burst that uses every piece of state: blast stage, handoff, rest fields,
// moisture, hot-gas age, disturbance and a growing domain.
SceneConfig small_burst() {
    SceneConfig cfg;
    cfg.type = "surface_burst";
    cfg.device = cuda_available() ? "cuda" : "cpu";
    cfg.seed = 5;
    cfg.grid.dims = Int3{32, 32, 32};
    cfg.grid.dx = 10.f;
    cfg.grid.origin = Float3{-160.f, -160.f, 0.f};
    cfg.blast.yield_kt = 0.02f;
    cfg.blast.deposit_radius = 25.f;
    cfg.blast.start_time = 0.001f;
    cfg.blast.handoff_time = 0.3f;
    cfg.wind.points = {{0.f, 2.f}, {1000.f, 4.f}};
    cfg.humidity.enabled = true;
    cfg.humidity.points = {{0.f, 0.5f}, {200.f, 0.95f}, {400.f, 0.6f}};
    cfg.solver.track_age = true;
    cfg.solver.disturbance = 0.5f;
    cfg.domain.expand = true;
    cfg.domain.trigger = 0.25f;  // grow early so the test covers it
    cfg.output.fields = {"density", "dust", "temperature", "velocity", "rest"};
    return cfg;
}

std::vector<float> field(Scene& s, ExportField f) {
    std::vector<float> h(std::size_t(s.grid().count()));
    s.export_field(f, h.data());
    return h;
}

double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double d = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, double(std::fabs(a[i] - b[i])));
    return d;
}

// Single-threaded CPU reductions are reproducible bit for bit; GPU atomics are not.
struct DeterministicThreads {
    int saved = omp_get_max_threads();
    DeterministicThreads() { omp_set_num_threads(1); }
    ~DeterministicThreads() { omp_set_num_threads(saved); }
};

}  // namespace

TEST_CASE("checkpoint records round-trip and damaged files are rejected") {
    const std::filesystem::path p = temp_path("nukesim_test_records.bin");
    std::filesystem::remove(p);
    Buffer<float> buf(cuda_available() ? Device::CUDA : Device::CPU, 1000);
    std::vector<float> values(1000);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = float(i) * 0.5f - 3.f;
    buf.upload(values.data(), values.size());
    {
        CheckpointWriter w(p.string());
        w.put("a", 42);
        w.put("b", 2.5);
        w.put_string("name", "mushroom");
        w.put_buffer("buf", buf);
        // Not committed yet: the final file does not exist, only the temporary one.
        CHECK_FALSE(std::filesystem::exists(p));
        w.commit();
    }
    CHECK(std::filesystem::exists(p));
    CHECK_FALSE(std::filesystem::exists(p.string() + ".tmp"));
    {
        CheckpointReader r(p.string());
        CHECK(r.get<int>("a") == 42);
        CHECK(r.get<double>("b") == 2.5);
        CHECK(r.get_string("name") == "mushroom");
        Buffer<float> back(cuda_available() ? Device::CUDA : Device::CPU, 1000);
        r.get_buffer("buf", back);
        CHECK(back.to_host() == values);
        CHECK_THROWS_AS(r.get<int>("missing"), std::runtime_error);
        CHECK_THROWS_AS(r.get<float>("b"), std::runtime_error);  // wrong size
        Buffer<float> small(Device::CPU, 10);
        CHECK_THROWS_AS(r.get_buffer("buf", small), std::runtime_error);
    }
    // A file cut short (crash while copying) is refused.
    const auto size = std::filesystem::file_size(p);
    std::filesystem::resize_file(p, size - 100);
    CHECK_THROWS_AS(CheckpointReader(p.string()), std::runtime_error);
    std::filesystem::remove(p);

    // A writer destroyed without commit leaves the previous checkpoint untouched.
    {
        CheckpointWriter w(p.string());
        w.put("x", 1);
        w.commit();
    }
    {
        CheckpointWriter w(p.string());
        w.put("x", 2);
    }
    CHECK(CheckpointReader(p.string()).get<int>("x") == 1);
    CHECK_FALSE(std::filesystem::exists(p.string() + ".tmp"));
    std::filesystem::remove(p);
}

TEST_CASE("a surface burst resumed from checkpoints continues exactly like the original") {
    const DeterministicThreads threads;
    const SceneConfig cfg = small_burst();
    const Device dev = parse_device(cfg.device);
    const std::filesystem::path p = temp_path("nukesim_test_scene.bin");

    auto original = make_scene(cfg, dev);
    original->advance_to(0.1);  // blast stage
    {
        CheckpointWriter w(p.string());
        original->save_checkpoint(w);
        w.commit();
    }
    auto resumed = make_scene(cfg, dev);
    {
        CheckpointReader r(p.string());
        resumed->load_checkpoint(r);
    }
    original->advance_to(0.6);  // through the handoff
    resumed->advance_to(0.6);
    CHECK(resumed->status().rfind("[rise]", 0) == 0);
    const double tol = dev == Device::CPU ? 0.0 : 1e-3;
    CHECK(max_diff(field(*original, ExportField::Temperature), field(*resumed, ExportField::Temperature)) <= tol * 1e3);
    CHECK(max_diff(field(*original, ExportField::Density), field(*resumed, ExportField::Density)) <= tol);

    // Second checkpoint in the buoyant phase, then until after the domain has grown.
    {
        CheckpointWriter w(p.string());
        original->save_checkpoint(w);
        w.commit();
    }
    auto resumed2 = make_scene(cfg, dev);
    {
        CheckpointReader r(p.string());
        resumed2->load_checkpoint(r);
    }
    const float dx0 = original->grid().dx;
    original->advance_to(4.0);
    resumed2->advance_to(4.0);
    CHECK(original->grid().dx > dx0);  // the domain grew after the checkpoint
    CHECK(resumed2->grid().dx == original->grid().dx);
    for (ExportField f : {ExportField::Density, ExportField::Dust, ExportField::Condensate, ExportField::Temperature,
                          ExportField::VelZ, ExportField::Age}) {
        CHECK(max_diff(field(*original, f), field(*resumed2, f)) <= (f == ExportField::Temperature ? tol * 1e3 : tol));
    }
    REQUIRE(original->rest_fields());
    REQUIRE(resumed2->rest_fields());
    CHECK(original->rest_fields()->component(0, 0).to_host() == resumed2->rest_fields()->component(0, 0).to_host());

    // A checkpoint taken after the domain grew loads into a fresh scene too.
    {
        CheckpointWriter w(p.string());
        original->save_checkpoint(w);
        w.commit();
    }
    auto resumed3 = make_scene(cfg, dev);
    {
        CheckpointReader r(p.string());
        resumed3->load_checkpoint(r);
    }
    CHECK(resumed3->grid().dx == original->grid().dx);
    original->advance_to(4.5);
    resumed3->advance_to(4.5);
    CHECK(max_diff(field(*original, ExportField::Density), field(*resumed3, ExportField::Density)) <= tol);

    // A scene with another grid refuses the checkpoint.
    SceneConfig other = cfg;
    other.grid.dims = Int3{32, 32, 16};
    auto wrong = make_scene(other, dev);
    {
        CheckpointReader r(p.string());
        CHECK_THROWS_AS(wrong->load_checkpoint(r), std::runtime_error);
    }
    std::filesystem::remove(p);
}

TEST_CASE("background worker runs jobs in order and reports errors") {
    std::vector<int> order;
    {
        BackgroundWorker w;
        for (int i = 0; i < 5; ++i) w.submit([&order, i] { order.push_back(i); });
        w.wait_idle();
        CHECK(order == std::vector<int>{0, 1, 2, 3, 4});

        std::atomic<int> after{0};
        w.submit([] { throw std::runtime_error("disk full"); });
        w.submit([&after] { ++after; });  // skipped: an earlier write failed
        CHECK_THROWS_WITH_AS(w.wait_idle(), "disk full", std::runtime_error);
        CHECK(after.load() == 0);
    }
    // Jobs still queued when the worker goes away are finished first.
    std::atomic<int> done{0};
    {
        BackgroundWorker w;
        for (int i = 0; i < 3; ++i) w.submit([&done] { ++done; });
    }
    CHECK(done.load() == 3);
}
