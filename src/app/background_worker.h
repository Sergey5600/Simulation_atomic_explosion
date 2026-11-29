#pragma once
// One background thread that runs jobs in the order they were submitted. The main loop
// uses it to write frame N to disk (OpenVDB compression, previews, manifest) while the
// GPU already computes frame N + 1.

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

namespace sim {

class BackgroundWorker {
public:
    BackgroundWorker() : thread_([this] { loop(); }) {}

    // Finishes the jobs already submitted (frames that were computed get written), then stops.
    ~BackgroundWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        thread_.join();
    }

    BackgroundWorker(const BackgroundWorker&) = delete;
    BackgroundWorker& operator=(const BackgroundWorker&) = delete;

    void submit(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            jobs_.push_back(std::move(job));
            ++outstanding_;
        }
        wake_.notify_all();
    }

    // Blocks until at most `n` jobs are queued or running. Rethrows the first error a job
    // raised (later jobs are skipped once one has failed).
    void wait_until_at_most(std::size_t n) {
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [&] { return outstanding_ <= n || error_; });
        if (error_) {
            std::exception_ptr e = error_;
            error_ = nullptr;
            failed_ = true;
            std::rethrow_exception(e);
        }
    }
    void wait_idle() { wait_until_at_most(0); }

private:
    void loop() {
        while (true) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            bool skip;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                skip = failed_ || error_;
            }
            std::exception_ptr err;
            if (!skip) {
                try {
                    job();
                } catch (...) {
                    err = std::current_exception();
                }
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --outstanding_;
                if (err && !error_ && !failed_) error_ = err;
            }
            done_.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::deque<std::function<void()>> jobs_;
    std::size_t outstanding_ = 0;
    std::exception_ptr error_;
    bool failed_ = false;  // an error was already reported: skip the rest
    bool stop_ = false;
    std::thread thread_;  // last: starts after the members above exist
};

}  // namespace sim
