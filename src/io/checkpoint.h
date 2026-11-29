#pragma once
// Checkpoints: the full simulation state in one file, so a long run can continue after a
// crash, a reboot or a deliberate stop (Ctrl+C) instead of starting over.
//
// Only the state in memory is stored (a few GB for the largest scenes); the exported
// frames stay where they are. The file is a flat list of named records:
//   "NUKECKPT" (8 bytes), uint32 version, then per record:
//   uint32 name length, name, uint64 byte count, bytes.
// It is written to <path>.tmp and renamed over <path> only when complete, so a crash
// while writing leaves the previous checkpoint intact.

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/memory.h"

namespace sim {

class CheckpointWriter {
public:
    explicit CheckpointWriter(std::string path);
    ~CheckpointWriter();  // discards the temporary file unless commit() was called

    CheckpointWriter(const CheckpointWriter&) = delete;
    CheckpointWriter& operator=(const CheckpointWriter&) = delete;

    void put_bytes(const std::string& name, const void* data, std::size_t bytes);
    template <class T>
    void put(const std::string& name, const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        put_bytes(name, &value, sizeof(T));
    }
    void put_string(const std::string& name, const std::string& s) { put_bytes(name, s.data(), s.size()); }
    // Device buffers go through a host staging block, so no copy of the whole buffer is needed.
    void put_buffer(const std::string& name, const Buffer<float>& b);

    // Flushes and renames the temporary file over the final path.
    void commit();
    std::size_t bytes_written() const { return bytes_; }

private:
    void begin_record(const std::string& name, std::size_t bytes);
    void write_raw(const void* data, std::size_t bytes);

    std::string path_, tmp_path_;
    std::ofstream out_;
    std::size_t bytes_ = 0;
    bool committed_ = false;
};

class CheckpointReader {
public:
    explicit CheckpointReader(std::string path);

    bool has(const std::string& name) const { return index_.count(name) != 0; }
    std::size_t size_of(const std::string& name) const;

    void get_bytes(const std::string& name, void* data, std::size_t bytes);
    template <class T>
    T get(const std::string& name) {
        static_assert(std::is_trivially_copyable_v<T>);
        T v{};
        get_bytes(name, &v, sizeof(T));
        return v;
    }
    std::string get_string(const std::string& name);
    // The buffer must already have the stored size.
    void get_buffer(const std::string& name, Buffer<float>& b);

    const std::string& path() const { return path_; }

private:
    struct Entry {
        std::uint64_t offset = 0, bytes = 0;
    };
    const Entry& entry(const std::string& name) const;

    std::string path_;
    std::ifstream in_;
    std::map<std::string, Entry> index_;
};

// Serialises a sequence of values into a byte blob (for small structured records).
class ByteWriter {
public:
    template <class T>
    void put(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const auto* p = reinterpret_cast<const unsigned char*>(&v);
        data_.insert(data_.end(), p, p + sizeof(T));
    }
    void put_string(const std::string& s) {
        put(std::uint64_t(s.size()));
        data_.insert(data_.end(), s.begin(), s.end());
    }
    const std::vector<unsigned char>& data() const { return data_; }

private:
    std::vector<unsigned char> data_;
};

class ByteReader {
public:
    explicit ByteReader(std::vector<unsigned char> data) : data_(std::move(data)) {}
    template <class T>
    T get() {
        static_assert(std::is_trivially_copyable_v<T>);
        T v{};
        read(&v, sizeof(T));
        return v;
    }
    std::string get_string();

private:
    void read(void* dst, std::size_t bytes);
    std::vector<unsigned char> data_;
    std::size_t pos_ = 0;
};

// FNV-1a hash of a file's contents (0 if it cannot be read): tells whether the scene
// file changed between the run that wrote a checkpoint and the run resuming it.
std::uint64_t hash_file(const std::string& path);

}  // namespace sim
