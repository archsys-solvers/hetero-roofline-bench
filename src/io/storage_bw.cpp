// Storage tier I/O benchmark: sequential write/read bandwidth + metadata ops/s.
//
// - Sequential write: O_DIRECT (falls back to buffered + fsync), timed including fsync.
// - Sequential read:  O_DIRECT (falls back to buffered after posix_fadvise DONTNEED).
// - Multi-stream:     N threads, each streaming its own file (aggregate bandwidth).
// - Metadata:         create / stat / unlink of many small files (ops/s).
//
// Usage:
//   storage_bw --dir PATH [--size-mib 2048] [--block-kib 1024] [--streams 1]
//              [--reps 3] [--meta-files 0] [--csv]

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t kAlign = 4096;

struct Options {
    std::string dir;
    std::size_t size_mib = 2048;
    std::size_t block_kib = 1024;
    int streams = 1;
    int reps = 3;
    int meta_files = 0;
    bool csv = false;
};

struct Stats {
    double best = 0.0;
    double median = 0.0;
};

Stats summarize(std::vector<double> t) {
    std::sort(t.begin(), t.end());
    return {t.front(), t[t.size() / 2]};
}

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

[[noreturn]] void die(const std::string& what) {
    std::fprintf(stderr, "error: %s: %s\n", what.c_str(), std::strerror(errno));
    std::exit(1);
}

// Opens with O_DIRECT when the filesystem supports it, otherwise buffered.
int open_file(const std::string& path, int flags, bool& direct) {
    int fd = ::open(path.c_str(), flags | O_DIRECT, 0600);
    if (fd >= 0) {
        direct = true;
        return fd;
    }
    fd = ::open(path.c_str(), flags, 0600);
    if (fd < 0) die("open " + path);
    direct = false;
    return fd;
}

bool write_file(const std::string& path, std::size_t bytes, std::size_t block, const char* buf) {
    bool direct = false;
    int fd = open_file(path, O_WRONLY | O_CREAT | O_TRUNC, direct);
    for (std::size_t done = 0; done < bytes; done += block) {
        ssize_t n = ::write(fd, buf, block);
        if (n != static_cast<ssize_t>(block)) die("write " + path);
    }
    if (::fsync(fd) != 0) die("fsync " + path);
    ::close(fd);
    return direct;
}

bool read_file(const std::string& path, std::size_t bytes, std::size_t block, char* buf) {
    // Evict cached pages so buffered fallback still measures the storage, not RAM.
    int evict = ::open(path.c_str(), O_RDONLY);
    if (evict >= 0) {
        ::posix_fadvise(evict, 0, 0, POSIX_FADV_DONTNEED);
        ::close(evict);
    }
    bool direct = false;
    int fd = open_file(path, O_RDONLY, direct);
    for (std::size_t done = 0; done < bytes; done += block) {
        ssize_t n = ::read(fd, buf, block);
        if (n != static_cast<ssize_t>(block)) die("read " + path);
    }
    ::close(fd);
    return direct;
}

// Runs `fn(stream_id)` on N threads and returns wall time in seconds.
template <typename Fn>
double run_streams(int streams, Fn fn) {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(streams));
    auto t0 = Clock::now();
    for (int s = 0; s < streams; ++s) pool.emplace_back(fn, s);
    for (auto& th : pool) th.join();
    return seconds_since(t0);
}

void print_row(const Options& o, const char* test, std::size_t total_bytes, bool direct,
               const Stats& st, double ops_per_sec) {
    const double gb = static_cast<double>(total_bytes) / 1e9;
    const double best_gbs = total_bytes ? gb / st.best : 0.0;
    const double median_gbs = total_bytes ? gb / st.median : 0.0;
    if (o.csv) {
        // test,block_bytes,streams,total_bytes,direct_io,reps,best_sec,median_sec,best_gbs,median_gbs,ops_per_sec
        std::printf("%s,%zu,%d,%zu,%d,%d,%.6f,%.6f,%.3f,%.3f,%.1f\n", test,
                    o.block_kib * 1024, o.streams, total_bytes, direct ? 1 : 0, o.reps,
                    st.best, st.median, best_gbs, median_gbs, ops_per_sec);
    } else if (total_bytes) {
        std::printf("%-12s | block=%6zu KiB | streams=%2d | %s | best=%7.3f GB/s | median=%7.3f GB/s\n",
                    test, o.block_kib, o.streams, direct ? "O_DIRECT" : "buffered",
                    best_gbs, median_gbs);
    } else {
        std::printf("%-12s | files=%d | %10.1f ops/s\n", test, o.meta_files, ops_per_sec);
    }
}

void bench_bandwidth(const Options& o) {
    const std::size_t block = o.block_kib * 1024;
    const std::size_t total = o.size_mib * 1024 * 1024;
    const std::size_t per_stream = (total / static_cast<std::size_t>(o.streams)) / block * block;
    const std::size_t moved = per_stream * static_cast<std::size_t>(o.streams);

    // One aligned, non-zero buffer per stream (avoids storage-side zero compression).
    std::vector<char*> bufs(static_cast<std::size_t>(o.streams), nullptr);
    for (auto& b : bufs) {
        if (::posix_memalign(reinterpret_cast<void**>(&b), kAlign, block) != 0) die("posix_memalign");
        for (std::size_t i = 0; i < block; ++i) b[i] = static_cast<char>((i * 131u + 7u) & 0xFF);
    }

    auto path_of = [&](int s) { return o.dir + "/hrb_io_stream" + std::to_string(s) + ".dat"; };
    std::atomic<bool> direct_w{true}, direct_r{true};
    std::vector<double> tw, tr;

    for (int r = 0; r < o.reps; ++r) {
        tw.push_back(run_streams(o.streams, [&](int s) {
            if (!write_file(path_of(s), per_stream, block, bufs[static_cast<std::size_t>(s)])) direct_w = false;
        }));
        tr.push_back(run_streams(o.streams, [&](int s) {
            if (!read_file(path_of(s), per_stream, block, bufs[static_cast<std::size_t>(s)])) direct_r = false;
        }));
    }

    print_row(o, "seq_write", moved, direct_w, summarize(tw), 0.0);
    print_row(o, "seq_read", moved, direct_r, summarize(tr), 0.0);

    for (int s = 0; s < o.streams; ++s) ::unlink(path_of(s).c_str());
    for (auto* b : bufs) std::free(b);
}

void bench_metadata(const Options& o) {
    const std::string sub = o.dir + "/hrb_meta";
    ::mkdir(sub.c_str(), 0700);
    auto name = [&](int i) { return sub + "/f" + std::to_string(i); };
    std::vector<double> tc, ts, tu;

    for (int r = 0; r < o.reps; ++r) {
        auto t0 = Clock::now();
        for (int i = 0; i < o.meta_files; ++i) {
            int fd = ::open(name(i).c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (fd < 0) die("create " + name(i));
            ::close(fd);
        }
        tc.push_back(seconds_since(t0));

        struct stat sb {};
        t0 = Clock::now();
        for (int i = 0; i < o.meta_files; ++i) {
            if (::stat(name(i).c_str(), &sb) != 0) die("stat " + name(i));
        }
        ts.push_back(seconds_since(t0));

        t0 = Clock::now();
        for (int i = 0; i < o.meta_files; ++i) {
            if (::unlink(name(i).c_str()) != 0) die("unlink " + name(i));
        }
        tu.push_back(seconds_since(t0));
    }
    ::rmdir(sub.c_str());

    const double n = static_cast<double>(o.meta_files);
    Options mo = o;
    mo.block_kib = 0;
    mo.streams = 1;
    for (auto [label, times] : {std::pair{"meta_create", &tc}, std::pair{"meta_stat", &ts},
                                std::pair{"meta_unlink", &tu}}) {
        Stats st = summarize(*times);
        print_row(mo, label, 0, false, st, n / st.median);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--dir") o.dir = next();
        else if (a == "--size-mib") o.size_mib = std::stoull(next());
        else if (a == "--block-kib") o.block_kib = std::stoull(next());
        else if (a == "--streams") o.streams = std::stoi(next());
        else if (a == "--reps") o.reps = std::stoi(next());
        else if (a == "--meta-files") o.meta_files = std::stoi(next());
        else if (a == "--csv") o.csv = true;
        else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 1;
        }
    }
    if (o.dir.empty() || o.streams < 1 || o.reps < 1 || o.block_kib < 4 || o.block_kib % 4 != 0) {
        std::fprintf(stderr, "usage: storage_bw --dir PATH [--size-mib N] [--block-kib N (multiple of 4)] "
                             "[--streams N] [--reps N] [--meta-files N] [--csv]\n");
        return 1;
    }

    if (o.meta_files > 0) bench_metadata(o);
    else bench_bandwidth(o);
    return 0;
}
