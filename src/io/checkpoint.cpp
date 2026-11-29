#include "io/checkpoint.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace sim {

namespace {

constexpr char kMagic[8] = {'N', 'U', 'K', 'E', 'C', 'K', 'P', 'T'};
constexpr std::uint32_t kVersion = 1;
constexpr std::size_t kStagingFloats = std::size_t(16) << 20;  // 64 MiB host block for device buffers

}  // namespace

CheckpointWriter::CheckpointWriter(std::string path) : path_(std::move(path)), tmp_path_(path_ + ".tmp") {
    out_.open(tmp_path_, std::ios::binary | std::ios::trunc);
    if (!out_) throw std::runtime_error("cannot create checkpoint " + tmp_path_);
    write_raw(kMagic, sizeof(kMagic));
    write_raw(&kVersion, sizeof(kVersion));
}

CheckpointWriter::~CheckpointWriter() {
    if (committed_) return;
    out_.close();
    std::error_code ec;
    std::filesystem::remove(tmp_path_, ec);
}

void CheckpointWriter::write_raw(const void* data, std::size_t bytes) {
    out_.write(static_cast<const char*>(data), std::streamsize(bytes));
    if (!out_) throw std::runtime_error("writing checkpoint " + tmp_path_ + " failed (disk full?)");
    bytes_ += bytes;
}

void CheckpointWriter::begin_record(const std::string& name, std::size_t bytes) {
    const std::uint32_t len = std::uint32_t(name.size());
    const std::uint64_t n = bytes;
    write_raw(&len, sizeof(len));
    write_raw(name.data(), name.size());
    write_raw(&n, sizeof(n));
}

void CheckpointWriter::put_bytes(const std::string& name, const void* data, std::size_t bytes) {
    begin_record(name, bytes);
    if (bytes) write_raw(data, bytes);
}

void CheckpointWriter::put_buffer(const std::string& name, const Buffer<float>& b) {
    begin_record(name, b.bytes());
    if (b.device() == Device::CPU) {
        if (b.size()) write_raw(b.data(), b.bytes());
        return;
    }
    std::vector<float> stage(std::min(b.size(), kStagingFloats));
    for (std::size_t first = 0; first < b.size(); first += stage.size()) {
        const std::size_t count = std::min(stage.size(), b.size() - first);
        device_copy(stage.data(), Device::CPU, b.data() + first, b.device(), count * sizeof(float));
        write_raw(stage.data(), count * sizeof(float));
    }
}

void CheckpointWriter::commit() {
    put_bytes("end", nullptr, 0);
    out_.flush();
    if (!out_) throw std::runtime_error("writing checkpoint " + tmp_path_ + " failed (disk full?)");
    out_.close();
    std::filesystem::rename(tmp_path_, path_);  // replaces the previous checkpoint
    committed_ = true;
}

CheckpointReader::CheckpointReader(std::string path) : path_(std::move(path)) {
    in_.open(path_, std::ios::binary);
    if (!in_) throw std::runtime_error("cannot open checkpoint " + path_);
    char magic[8] = {};
    std::uint32_t version = 0;
    in_.read(magic, sizeof(magic));
    in_.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (!in_ || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) throw std::runtime_error(path_ + " is not a checkpoint");
    if (version != kVersion) {
        throw std::runtime_error(path_ + " was written by another version of nukesim (checkpoint format " +
                                 std::to_string(version) + ", expected " + std::to_string(kVersion) + ")");
    }
    bool complete = false;
    while (true) {
        std::uint32_t len = 0;
        if (!in_.read(reinterpret_cast<char*>(&len), sizeof(len))) break;
        if (len > 4096) break;
        std::string name(len, '\0');
        std::uint64_t bytes = 0;
        if (!in_.read(name.data(), len) || !in_.read(reinterpret_cast<char*>(&bytes), sizeof(bytes))) break;
        if (name == "end") {
            complete = true;
            break;
        }
        Entry e;
        e.offset = std::uint64_t(in_.tellg());
        e.bytes = bytes;
        index_[name] = e;
        in_.seekg(std::streamoff(bytes), std::ios::cur);
        if (!in_) break;
    }
    if (!complete) throw std::runtime_error("checkpoint " + path_ + " is incomplete or damaged");
    in_.clear();
}

const CheckpointReader::Entry& CheckpointReader::entry(const std::string& name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) throw std::runtime_error("checkpoint " + path_ + " has no record '" + name + "'");
    return it->second;
}

std::size_t CheckpointReader::size_of(const std::string& name) const { return std::size_t(entry(name).bytes); }

void CheckpointReader::get_bytes(const std::string& name, void* data, std::size_t bytes) {
    const Entry& e = entry(name);
    if (e.bytes != bytes) {
        throw std::runtime_error("checkpoint record '" + name + "' has " + std::to_string(e.bytes) + " bytes, expected " +
                                 std::to_string(bytes) + " (different scene or grid?)");
    }
    in_.seekg(std::streamoff(e.offset));
    if (bytes && !in_.read(static_cast<char*>(data), std::streamsize(bytes))) {
        throw std::runtime_error("reading checkpoint record '" + name + "' failed");
    }
}

std::string CheckpointReader::get_string(const std::string& name) {
    std::string s(size_of(name), '\0');
    get_bytes(name, s.data(), s.size());
    return s;
}

void CheckpointReader::get_buffer(const std::string& name, Buffer<float>& b) {
    const Entry& e = entry(name);
    if (e.bytes != b.bytes()) {
        throw std::runtime_error("checkpoint record '" + name + "' has " + std::to_string(e.bytes) + " bytes, expected " +
                                 std::to_string(b.bytes()) + " (different scene or grid?)");
    }
    in_.seekg(std::streamoff(e.offset));
    if (b.device() == Device::CPU) {
        if (b.size() && !in_.read(reinterpret_cast<char*>(b.data()), std::streamsize(b.bytes()))) {
            throw std::runtime_error("reading checkpoint record '" + name + "' failed");
        }
        return;
    }
    std::vector<float> stage(std::min(b.size(), kStagingFloats));
    for (std::size_t first = 0; first < b.size(); first += stage.size()) {
        const std::size_t count = std::min(stage.size(), b.size() - first);
        if (!in_.read(reinterpret_cast<char*>(stage.data()), std::streamsize(count * sizeof(float)))) {
            throw std::runtime_error("reading checkpoint record '" + name + "' failed");
        }
        device_copy(b.data() + first, b.device(), stage.data(), Device::CPU, count * sizeof(float));
    }
}

void ByteReader::read(void* dst, std::size_t bytes) {
    if (pos_ + bytes > data_.size()) throw std::runtime_error("checkpoint record is truncated");
    std::memcpy(dst, data_.data() + pos_, bytes);
    pos_ += bytes;
}

std::string ByteReader::get_string() {
    const std::uint64_t n = get<std::uint64_t>();
    if (pos_ + n > data_.size()) throw std::runtime_error("checkpoint record is truncated");
    std::string s(reinterpret_cast<const char*>(data_.data() + pos_), std::size_t(n));
    pos_ += std::size_t(n);
    return s;
}

std::uint64_t hash_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    std::uint64_t h = 1469598103934665603ull;
    char buf[4096];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
        for (std::streamsize i = 0; i < f.gcount(); ++i) {
            h ^= std::uint64_t(static_cast<unsigned char>(buf[i]));
            h *= 1099511628211ull;
        }
    }
    return h;
}

}  // namespace sim
