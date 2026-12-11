// test/unit/test_mpi_mem_util.cpp
//
// The MPI driver's MPI-free parts (src/mpi_mem_util.h): which lines of a
// rank's stderr are printed, which variables the ranks compare, the
// BWA_MEM3_MPI_* values, the launcher's process count, the temporary output
// name and identity marker, the startup order of batch requests, the batch
// entry a rank receives, and the scanner's spool.

#include "doctest/doctest.h"
#include "../../src/mpi_mem_util.h"
#include "../../src/gzip_index.h"
#include "temp_dir.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace {

bool err(const std::string &s, bool failing) { return mpi_error_line(s.data(), s.size(), failing); }
bool cont(const std::string &s) { return mpi_error_continuation(s.data(), s.size()); }
void note_request(void *ctx, int rank) { static_cast<std::vector<int> *>(ctx)->push_back(rank); }
// Scratch files go under $TMPDIR, or /tmp: never into the source checkout.
// Production polls every 50 ms; tests poll every millisecond to stay fast.
const double POLL_S = 0.001;
std::string scratch_dir()
{
    const char *dir = getenv("TMPDIR");
    return dir != NULL && *dir != '\0' ? dir : "/tmp";
}
double now_s()
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}
// Runs `f` after the first failed attempt of mpi_output_peer_open or
// mpi_output_cookie_await, and never again: the fixture appears only once the
// code under test has seen it missing, so code that checks once fails.
struct after_first_retry {
    std::function<void()> f;
    int calls = 0;
    explicit after_first_retry(std::function<void()> fn) : f(std::move(fn))
    {
        mpi_retry_hook = [](void *ctx) {
            auto *self = static_cast<after_first_retry *>(ctx);
            if (self->calls++ == 0) self->f();
        };
        mpi_retry_hook_ctx = this;
    }
    ~after_first_retry()
    {
        mpi_retry_hook = NULL;
        mpi_retry_hook_ctx = NULL;
    }
};
// One read of the marker: mpi_output_cookie_await with no time to wait.
int read_once(int fd, const mpi_output_cookie_t &cookie) { return mpi_output_cookie_await(fd, "", cookie, 0.0, POLL_S); }
int failing_errno = ENOSYS, failing_calls = 0;
int failing_entropy(void *, size_t)
{
    ++failing_calls;
    errno = failing_errno;
    return -1;
}
// Write a fixture file: true when it was written whole.
bool put(const std::string &path, const void *data, size_t n)
{
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    const bool ok = write(fd, data, n) == (ssize_t)n;
    return close(fd) == 0 && ok;
}


// A bitwise CRC-32 (zlib's): an oracle independent of the library's.
uint32_t crc32_ref(const unsigned char *p, size_t n)
{
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
    }
    return ~c;
}

// A BGZF file written block by block (stored deflate), recording each block's
// file and text offsets. flags_extra adds header flags to a block's FLG.
struct bgzf_file_t {
    std::string file, text;
    std::vector<uint64_t> coff, uoff;
    void block(const std::string &t, unsigned flags_extra = 0)
    {
        coff.push_back(file.size());
        uoff.push_back(text.size());
        const size_t n = t.size();
        std::string cdata;
        cdata += (char)0x01;   // final, stored
        cdata += (char)(n & 0xff);
        cdata += (char)((n >> 8) & 0xff);
        cdata += (char)(~n & 0xff);
        cdata += (char)((~n >> 8) & 0xff);
        cdata += t;
        const size_t bsize = 12 + 6 + cdata.size() + 8 - 1;
        const unsigned char head[] = {0x1f, 0x8b, 0x08, (unsigned char)(0x04 | flags_extra), 0, 0, 0, 0, 0, 0xff,
                                      6, 0, 'B', 'C', 2, 0, (unsigned char)(bsize & 0xff),
                                      (unsigned char)(bsize >> 8)};
        file.append((const char *)head, sizeof(head));
        file += cdata;
        const uint32_t crc = crc32_ref((const unsigned char *)t.data(), n);
        for (int k = 0; k < 4; ++k) file += (char)((crc >> (8 * k)) & 0xff);
        for (int k = 0; k < 4; ++k) file += (char)((n >> (8 * k)) & 0xff);
        text += t;
    }
};

std::string text_of(size_t n, char seed)
{
    std::string t(n, 'A');
    for (size_t i = 0; i < n; ++i) t[i] = "ACGT\n"[(i * 7 + (size_t)seed) % 5];
    return t;
}

// A descriptor closed when the case ends, however it ends (a failed REQUIRE
// included).
struct owned_fd_t {
    int fd;
    explicit owned_fd_t(int f) : fd(f) {}
    ~owned_fd_t()
    {
        if (fd >= 0) close(fd);
    }
    owned_fd_t(const owned_fd_t &) = delete;
    owned_fd_t &operator=(const owned_fd_t &) = delete;
};

// The file `name` in `dir` (which removes it when the case ends), holding
// `bytes`, open for reading.
int temp_fd(const bwa_tests::TempDir &dir, const std::string &name, const std::string &bytes)
{
    dir.write(name, bytes);
    const int fd = open(dir.file(name).c_str(), O_RDONLY | O_CLOEXEC);
    REQUIRE(fd >= 0);
    return fd;
}
}  // namespace

TEST_SUITE("unit/mpi_mem_util")
{

TEST_CASE("mpi_mem_util: error lines, failing or not") {
    for (const char *s : {"[E::bwa_idx_load] fail", "ERROR! Unable to open the file: x.bwt", "Error: can't open x",
                          "error while reading", "FATAL: x", "Fatal: x", "x.cpp:12: f: Assertion `a' failed.",
                          "terminate called after throwing an instance of 'std::bad_alloc'", "[x] Abort!"}) {
        CAPTURE(s);
        CHECK(err(s, true));
        CHECK(err(s, false));
    }
    // err_fatal's "[<function>] ..." ends the process: an error only when the
    // rank is failing. A finished rank prints that shape only as a warning or
    // a statistic.
    for (const char *s : {"[bseq_read_fast] malformed FASTQ record", "[main_mem] fail to open file `x'.",
                          "[dedup] mode '2' was removed; using 'auto'", "[xbatch] align item 3"}) {
        CAPTURE(s);
        CHECK(err(s, true));
        CHECK_FALSE(err(s, false));
    }
    for (const char *s : {"[M::mem_process_seqs] Processed 10 reads", "[W::mpi] x", "[0000] 12 reads", "[] x",
                          "[name]x", "Executing in AVX2 mode!!", "* Entering FMI_search", "", "["}) {
        CAPTURE(s);
        CHECK_FALSE(err(s, true));
        CHECK_FALSE(err(s, false));
    }
}

TEST_CASE("mpi_mem_util: the lines that continue an error line") {
    CHECK(cont("The index may be incomplete. Copy the complete index again"));
    CHECK(cont("This may be a --meth-only index"));
    CHECK(cont("  at line 3"));
    CHECK_FALSE(cont(""));
    CHECK_FALSE(cont("[M::mem_process_seqs] Processed 10 reads"));
    CHECK_FALSE(cont("* Entering FMI_search"));
    CHECK_FALSE(cont("Executing in AVX2 mode!!"));
    CHECK(MPI_ERROR_CONTINUATION > 0);
}

TEST_CASE("mpi_mem_util: the bwa-mem3 variables the ranks compare") {
    std::vector<std::string> vars = {"PATH=/bin", "BWA_MEM3_CHUNK_CAP=1", "BWAMEM3_FORCE_TIER=avx2", "BWA3_X=",
                                     "BWA_MEM3_MPI_WINDOW=3", "BWA_MEM3_MPI_GZIP_INDEX1=/root/only.gzi",
                                     "BWA_MEM3=x", "BWA3", "XBWA3_Y=1", "bwa3_z=1"};
    std::vector<char *> env;
    for (std::string &v : vars) env.push_back(&v[0]);
    env.push_back(NULL);
    const std::vector<std::string> got = mpi_bwa_environment(env.data());
    const std::vector<std::string> want = {"BWA_MEM3_CHUNK_CAP=1", "BWAMEM3_FORCE_TIER=avx2", "BWA3_X="};
    CHECK(got == want);
    CHECK(mpi_bwa_environment(NULL).empty());
}

TEST_CASE("mpi_mem_util: a launcher that says it started more than one process") {
    auto check = [](std::vector<const char *> vars, bool want, const char *want_name, const char *want_value) {
        std::vector<char *> env;
        for (const char *v : vars) env.push_back(const_cast<char *>(v));
        env.push_back(NULL);
        std::string name = "unset", value = "unset";
        CAPTURE(vars.size());
        CHECK(mpi_launcher_size_above_one(env.data(), &name, &value) == want);
        CHECK(name == want_name);
        CHECK(value == want_value);
    };
    check({"PMI_SIZE=2"}, true, "PMI_SIZE", "2");
    check({"HOME=/x", "OMPI_COMM_WORLD_SIZE=16"}, true, "OMPI_COMM_WORLD_SIZE", "16");
    check({"MV2_COMM_WORLD_SIZE=3"}, true, "MV2_COMM_WORLD_SIZE", "3");
    // PMI_SIZE is looked at first, whatever the order of the environment.
    check({"OMPI_COMM_WORLD_SIZE=4", "PMI_SIZE=2"}, true, "PMI_SIZE", "2");
    // One process, or nothing a launcher set: no claim.
    check({}, false, "unset", "unset");
    check({"PMI_SIZE=1", "OMPI_COMM_WORLD_SIZE=1"}, false, "unset", "unset");
    check({"PMI_SIZE=0"}, false, "unset", "unset");
    // Malformed values say nothing, and do not hide a later variable.
    for (const char *bad : {"PMI_SIZE=", "PMI_SIZE=2x", "PMI_SIZE=-2", "PMI_SIZE= 2", "PMI_SIZE=1234567890"}) {
        CAPTURE(bad);
        check({bad}, false, "unset", "unset");
        check({bad, "OMPI_COMM_WORLD_SIZE=2"}, true, "OMPI_COMM_WORLD_SIZE", "2");
    }
    // Only the exact name: a longer one, or a local size, is not the world size.
    check({"PMI_SIZE_X=2", "XPMI_SIZE=2", "PMI_LOCAL_SIZE=2", "SLURM_NTASKS=4"}, false, "unset", "unset");
    // A NULL environment says nothing.
    std::string name, value;
    CHECK_FALSE(mpi_launcher_size_above_one(NULL, &name, &value));
}

TEST_CASE("mpi_mem_util: BWA_MEM3_MPI_* values") {
    long long v = 0;
    CHECK(mpi_knob_value(NULL, 65536, 1 << 26, 1 << 20, true, &v) == 0);
    CHECK(v == 1 << 20);
    CHECK(mpi_knob_value("", 65536, 1 << 26, 1 << 20, true, &v) == 0);
    CHECK(v == 1 << 20);
    CHECK(mpi_knob_value("65536", 65536, 1 << 26, 1 << 20, true, &v) == 0);
    CHECK(v == 65536);
    // In range but not a power of two; out of range; malformed.
    for (const char *bad : {"100000", "1000", "134217728", "64k", "-65536", " 65536", "0x10000"}) {
        CAPTURE(bad);
        v = 0;
        CHECK(mpi_knob_value(bad, 65536, 1 << 26, 1 << 20, true, &v) == -1);
        CHECK(v == 1 << 20);
    }
    CHECK(mpi_knob_value("3", 1, 1 << 20, 0, false, &v) == 0);
    CHECK(v == 3);
    CHECK(mpi_knob_value("0", 1, 1 << 20, 0, false, &v) == -1);
    CHECK(mpi_knob_value("2", 0, 1, 0, false, &v) == -1);
    CHECK(v == 0);
}

TEST_CASE("mpi_mem_util: BWA_MEM3_MPI_INPUT names one of its choices") {
    static const char *const modes[] = {"auto", "fed"};
    int k = -1;
    CHECK(mpi_knob_choice(NULL, modes, 2, &k) == 0);
    CHECK(k == 0);
    CHECK(mpi_knob_choice("", modes, 2, &k) == 0);
    CHECK(k == 0);
    CHECK(mpi_knob_choice("auto", modes, 2, &k) == 0);
    CHECK(k == 0);
    CHECK(mpi_knob_choice("fed", modes, 2, &k) == 0);
    CHECK(k == 1);
    // Exact names only: case, spaces, prefixes and other words are not choices.
    for (const char *bad : {"FED", "fed ", " fed", "fe", "feed", "direct", "1"}) {
        CAPTURE(bad);
        k = -1;
        CHECK(mpi_knob_choice(bad, modes, 2, &k) == -1);
        CHECK(k == 0);
    }
}

TEST_CASE("mpi_mem_util: a direct input is a regular file of rank 0's size, read through a blocking descriptor") {
    bwa_tests::TempDir dir("mpi-direct");
    const std::string plain = dir.file("r1.fq");
    {
        const int w = open(plain.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        REQUIRE(w >= 0);
        REQUIRE(write(w, "@r\nACGT\n+\nIIII\n", 16) == 16);
        close(w);
    }
    int fd = -1;
    CHECK(mpi_open_direct(plain.c_str(), 16, &fd) == "");
    REQUIRE(fd >= 0);
    const int fl = fcntl(fd, F_GETFL);
    CHECK(fl >= 0);
    CHECK((fl & O_NONBLOCK) == 0);   // opened nonblocking, then made blocking
    close(fd);

    fd = -1;
    CHECK(mpi_open_direct(plain.c_str(), 17, &fd) == "16 bytes here, 17 on rank 0");
    if (fd >= 0) close(fd);

    fd = -1;
    CHECK(mpi_open_direct(dir.file("absent.fq").c_str(), 16, &fd) == strerror(ENOENT));
    CHECK(fd < 0);

    // A FIFO with no writer: the open returns at once, and it is refused.
    const std::string fifo = dir.file("fifo.fq");
    REQUIRE(mkfifo(fifo.c_str(), 0600) == 0);
    fd = -1;
    CHECK(mpi_open_direct(fifo.c_str(), 16, &fd) == "not a regular file here");
    if (fd >= 0) close(fd);

    // A directory is not a regular file either.
    fd = -1;
    CHECK(mpi_open_direct(dir.path().c_str(), 16, &fd) == "not a regular file here");
    if (fd >= 0) close(fd);
}

TEST_CASE("mpi_mem_util: the output's directory and temporary name") {
    CHECK(mpi_dir_of("out.sam") == ".");
    CHECK(mpi_dir_of("/out.sam") == "/");
    CHECK(mpi_dir_of("a/b/out.sam") == "a/b");
    CHECK(mpi_dir_of("/a/out.sam") == "/a");
    std::string t;
    REQUIRE(mpi_tmp_name("a/out.sam", 123, 255, 4096, &t));
    CHECK(t == "a/out.sam.mpi-tmp.123");
    // A last component a single process accepts, which the suffix pushes past
    // NAME_MAX; and a path past PATH_MAX.
    const std::string longname(250, 'n');
    t = "unchanged";
    CHECK_FALSE(mpi_tmp_name("dir/" + longname, 12345, 255, 4096, &t));
    CHECK(t == "unchanged");
    CHECK(mpi_tmp_name("dir/" + longname, 12345, 0, 4096, &t));   // no NAME_MAX known
    CHECK_FALSE(mpi_tmp_name(std::string(4090, 'p'), 1, 255, 4096, &t));
    CHECK(mpi_tmp_name(std::string(200, 'd') + "/" + longname.substr(0, 200), 1, 255, 4096, &t));
    REQUIRE(mpi_output_tmp_name("dir/out.sam", 12345, 255, 4096, &t));
    CHECK(t == "dir/out.sam.mpi-tmp.12345");
    REQUIRE(mpi_output_tmp_name("dir/" + longname, 12345, 255, 4096, &t));
    CHECK(t == "dir/bwa-mem3.mpi-tmp.12345");
    t = "unchanged";
    CHECK_FALSE(mpi_output_tmp_name("dir/x", 12345, 10, 4096, &t));
    CHECK(t == "unchanged");
    CHECK_FALSE(mpi_output_tmp_name(std::string(4090, 'd') + "/x", 12345, 255, 4096, &t));
    CHECK(t == "unchanged");
}

TEST_CASE("mpi_mem_util: BWA_MEM3_MPI_FSYNC flushes a regular file, skips a pipe or device, and fails an unknown type") {
    bwa_tests::TempDir dir("mpi-fsync");
    const int fd = open(dir.file("out.sam").c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    REQUIRE(fd >= 0);
    CHECK(mpi_out_fsync(fd) == 0);   // a regular file is flushed
    close(fd);
    int p[2];
    REQUIRE(pipe(p) == 0);
    CHECK(mpi_out_fsync(p[1]) == 0);   // a pipe is skipped
    close(p[0]);
    close(p[1]);
    const int dn = open("/dev/null", O_WRONLY);
    REQUIRE(dn >= 0);
    CHECK(mpi_out_fsync(dn) == 0);   // so is a device
    close(dn);
    // fstat fails: the type is unknown, so the flush cannot be skipped.
    CHECK(mpi_out_fsync(p[1]) == EBADF);
    CHECK(mpi_out_fsync(-1) == EBADF);
}

TEST_CASE("mpi_mem_util: output identity is checked through a retained regular descriptor") {
    bwa_tests::TempDir dir("mpi-cookie");   // removes the files however the case ends
    const std::string path = dir.file("out.tmp");
    const int root = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    REQUIRE(root >= 0);
    const int peer = open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    REQUIRE(peer >= 0);
    unlink(path.c_str());
    mpi_output_cookie_t cookie = {};
    REQUIRE(mpi_output_cookie_generate(&cookie) == 0);
    errno = ENOSPC;  // EOF is a mismatch, not an unrelated stale errno.
    CHECK(read_once(peer, cookie) == MPI_ID_MISMATCH);
    REQUIRE(mpi_output_cookie_write(root, cookie) == 0);
    CHECK(lseek(root, 0, SEEK_CUR) == 0);  // positioned write, not a shifted SAM header
    CHECK(read_once(peer, cookie) == 0);
    mpi_output_cookie_t next = {};
    REQUIRE(mpi_output_cookie_generate(&next) == 0);
    CHECK(memcmp(cookie.bytes, next.bytes, sizeof(cookie.bytes)) != 0);
    CHECK(read_once(peer, next) == MPI_ID_MISMATCH);
    CHECK(read_once(peer, cookie) == 0);
    CHECK(mpi_output_cookie_write(-1, cookie) == EBADF);
    CHECK(read_once(-1, cookie) == EBADF);
    auto different = cookie;
    different.bytes[17] ^= 1;
    CHECK(read_once(peer, different) == MPI_ID_MISMATCH);
    // Only a whole marker verifies: a marker that ends in 0, of which the file
    // holds all but the last byte, is still to come, not verified.
    auto ends_in_zero = cookie;
    ends_in_zero.bytes[31] = 0;
    REQUIRE(ftruncate(root, 0) == 0);
    REQUIRE(pwrite(root, ends_in_zero.bytes, 31, 0) == 31);
    CHECK(read_once(peer, ends_in_zero) == MPI_ID_MISMATCH);
    REQUIRE(mpi_output_cookie_write(root, ends_in_zero) == 0);
    CHECK(read_once(peer, ends_in_zero) == 0);
    REQUIRE(mpi_output_cookie_write(root, cookie) == 0);
    const int unrelated = open(dir.file("unrelated.tmp").c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    REQUIRE(unrelated >= 0);
    unlink(dir.file("unrelated.tmp").c_str());
    const char header[] = "@SQ\tSN:matching-header\tLN:1234\nforeign file\n";
    REQUIRE(write(unrelated, header, sizeof(header)) == (ssize_t)sizeof(header));
    CHECK(read_once(unrelated, cookie) == MPI_ID_MISMATCH);
    char after[sizeof(header)] = {};
    REQUIRE(pread(unrelated, after, sizeof(after), 0) == (ssize_t)sizeof(after));
    CHECK(memcmp(header, after, sizeof(header)) == 0);
    int p[2]; REQUIRE(pipe(p) == 0);
    CHECK(read_once(p[0], cookie) == MPI_ID_NOT_REGULAR);
    const int device = open("/dev/null", O_RDONLY | O_NONBLOCK);
    REQUIRE(device >= 0);
    CHECK(read_once(device, cookie) == MPI_ID_NOT_REGULAR);
    close(device); close(p[0]); close(p[1]); close(unrelated); close(peer); close(root);
}

TEST_CASE("mpi_mem_util: the marker falls back to /dev/urandom when the system call fails") {
    for (int err : {ENOSYS, EPERM}) {
        CAPTURE(err);
        failing_errno = err;
        failing_calls = 0;
        mpi_output_cookie_t a = {}, b = {};
        REQUIRE(mpi_output_cookie_generate_from(&a, failing_entropy) == 0);
        REQUIRE(mpi_output_cookie_generate_from(&b, failing_entropy) == 0);
        CHECK(failing_calls == 2);   // the system call was tried first
        CHECK(memcmp(a.bytes, b.bytes, sizeof(a.bytes)) != 0);
    }
}

TEST_CASE("mpi_mem_util: a peer opens only a regular file, retrying only a missing path") {
    bwa_tests::TempDir dir("mpi-peer");   // removes the files, FIFO and links however the case ends
    const std::string regular = dir.file("out.tmp"), missing = dir.file("missing.tmp"), fifo = dir.file("fifo.tmp"),
                      null_link = dir.file("null-link.tmp"), link = dir.file("link.tmp"), late = dir.file("late.tmp"),
                      under_file = regular + "/x";
    REQUIRE(put(regular, "x", 1));
    int fd = -1, phase = -1;
    CHECK(mpi_output_peer_open(regular.c_str(), 0.0, POLL_S, &fd, &phase) == 0);
    CHECK(phase == 0);
    REQUIRE(fd >= 0);
    CHECK(mpi_regular_fd(fd) == 0);
    close(fd);
    double t0 = now_s();
    CHECK(mpi_output_peer_open(missing.c_str(), 0.02, POLL_S, &fd, &phase) == ENOENT);
    CHECK(now_s() - t0 >= 0.02);   // a path not yet visible is retried, then reported
    CHECK(phase == 1);
    CHECK(fd == -1);
    // A path that appears while the peer waits is opened: it appears only
    // after the first attempt found it missing.
    {
        bool wrote = false;
        after_first_retry appear([&] { wrote = put(late, "x", 1); });
        CHECK(mpi_output_peer_open(late.c_str(), 2.0, POLL_S, &fd, &phase) == 0);
        CHECK(appear.calls == 1);
        CHECK(wrote);
    }
    CHECK(phase == 0);
    if (fd >= 0) close(fd);
    REQUIRE(mkfifo(fifo.c_str(), 0600) == 0);
    t0 = now_s();
    CHECK(mpi_output_peer_open(fifo.c_str(), 5.0, POLL_S, &fd, &phase) == MPI_ID_NOT_REGULAR);
    CHECK(now_s() - t0 < 1.0);
    CHECK(phase == 2);
    CHECK(fd >= 0);   // the caller closes it, as for every failed check
    if (fd >= 0) close(fd);
    // A real device reaches the type check (no root needed for /dev/null).
    CHECK(mpi_output_peer_open("/dev/null", 5.0, POLL_S, &fd, &phase) == MPI_ID_NOT_REGULAR);
    CHECK(phase == 2);
    if (fd >= 0) close(fd);
    // A link, even to /dev/null or to a regular file, is refused, never opened;
    // like any error but a missing path, at once.
    REQUIRE(symlink("/dev/null", null_link.c_str()) == 0);
    REQUIRE(symlink(regular.c_str(), link.c_str()) == 0);
    for (const std::string &l : {null_link, link}) {
        CAPTURE(l);
        t0 = now_s();
        CHECK(mpi_output_peer_open(l.c_str(), 5.0, POLL_S, &fd, &phase) == ELOOP);
        CHECK(now_s() - t0 < 1.0);
        CHECK(phase == 1);
        CHECK(fd == -1);
    }
    t0 = now_s();
    CHECK(mpi_output_peer_open(under_file.c_str(), 5.0, POLL_S, &fd, &phase) == ENOTDIR);
    CHECK(now_s() - t0 < 1.0);
    CHECK(phase == 1);
    int p[2];
    REQUIRE(pipe(p) == 0);
    CHECK(mpi_regular_fd(p[0]) == MPI_ID_NOT_REGULAR);
    CHECK(mpi_regular_fd(-1) == EBADF);
    close(p[0]);
    close(p[1]);
}

TEST_CASE("mpi_mem_util: the warning's reason for each phase and result") {
    const auto with = [](const char *what, int err) { return std::string(what) + ": " + strerror(err); };
    CHECK(mpi_identity_reason(MPI_ID_PHASE_OPEN, ENOENT) == with("cannot open it", ENOENT));
    CHECK(mpi_identity_reason(MPI_ID_PHASE_OPEN, EACCES) == with("cannot open it", EACCES));
    CHECK(mpi_identity_reason(MPI_ID_PHASE_OPEN, ELOOP) == "the path is a symbolic link");
    CHECK(mpi_identity_reason(MPI_ID_PHASE_TYPE, MPI_ID_NOT_REGULAR) == "not a regular file");
    CHECK(mpi_identity_reason(MPI_ID_PHASE_TYPE, EIO) == with("cannot check its type", EIO));
    CHECK(mpi_identity_reason(MPI_ID_PHASE_MARKER, MPI_ID_MISMATCH) ==
          "a different file with the same name, or not yet visible");
    CHECK(mpi_identity_reason(MPI_ID_PHASE_MARKER, MPI_ID_NOT_REGULAR) == "not a regular file");
    CHECK(mpi_identity_reason(MPI_ID_PHASE_MARKER, EACCES) == with("cannot read the marker", EACCES));
}

TEST_CASE("mpi_mem_util: a peer waits for the marker to become visible, but not for another file") {
    bwa_tests::TempDir dir("mpi-marker");   // removes the file however the case ends
    const std::string path = dir.file("out.tmp");
    const int root = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    REQUIRE(root >= 0);
    int peer = -1, phase = -1;
    REQUIRE(mpi_output_peer_open(path.c_str(), 0.0, POLL_S, &peer, &phase) == 0);
    mpi_output_cookie_t cookie = {};
    REQUIRE(mpi_output_cookie_generate(&cookie) == 0);
    // Written after the peer's first read found nothing: read through the
    // retained descriptor.
    {
        int wrote = -1;
        after_first_retry late([&] { wrote = mpi_output_cookie_write(root, cookie); });
        CHECK(mpi_output_cookie_await(peer, path.c_str(), cookie, 5.0, POLL_S) == 0);
        CHECK(late.calls == 1);
        CHECK(wrote == 0);
    }
    double t0 = 0;
    // Zero bytes, the marker's first bytes then zeros, or the marker's first
    // bytes then the end of the file may be pages not yet visible: wait for
    // the whole marker over them.
    const unsigned char zero[32] = {};
    unsigned char head_zero[32] = {};
    memcpy(head_zero, cookie.bytes, 16);
    struct shape { const char *what; const unsigned char *bytes; size_t n; };
    for (const shape &sh : {shape{"zeros", zero, sizeof(zero)}, shape{"head then zeros", head_zero, sizeof(head_zero)},
                            shape{"head then end of file", cookie.bytes, 16}}) {
        const std::string what = sh.what;
        CAPTURE(what);
        REQUIRE(ftruncate(root, 0) == 0);
        REQUIRE(pwrite(root, sh.bytes, sh.n, 0) == (ssize_t)sh.n);
        int wrote = -1;
        after_first_retry over([&] { wrote = mpi_output_cookie_write(root, cookie); });
        CHECK(mpi_output_cookie_await(peer, path.c_str(), cookie, 5.0, POLL_S) == 0);
        CHECK(over.calls == 1);
        CHECK(wrote == 0);
    }
    // Other bytes are another file, also when it is shorter than the marker: no wait.
    const char header[] = "@SQ\tSN:matching-header\tLN:1234\nforeign file\n";
    for (size_t n : {sizeof(header), (size_t)5}) {
        CAPTURE(n);
        REQUIRE(ftruncate(root, 0) == 0);
        REQUIRE(pwrite(root, header, n, 0) == (ssize_t)n);
        t0 = now_s();
        CHECK(mpi_output_cookie_await(peer, path.c_str(), cookie, 5.0, POLL_S) == MPI_ID_MISMATCH);
        CHECK(now_s() - t0 < 1.0);
    }
    // Nothing ever appears: reported once the wait ends.
    REQUIRE(ftruncate(root, 0) == 0);
    t0 = now_s();
    CHECK(mpi_output_cookie_await(peer, path.c_str(), cookie, 0.02, POLL_S) == MPI_ID_MISMATCH);
    CHECK(now_s() - t0 >= 0.02);
    // The path now names a different file holding this run's marker: the
    // retained descriptor is not that file, so it fails at once, not later.
    REQUIRE(unlink(path.c_str()) == 0);
    REQUIRE(put(path, cookie.bytes, sizeof(cookie.bytes)));
    t0 = now_s();
    CHECK(mpi_output_cookie_await(peer, path.c_str(), cookie, 5.0, POLL_S) == MPI_ID_MISMATCH);
    CHECK(now_s() - t0 < 1.0);
    close(peer);
    close(root);
}

TEST_CASE("mpi_mem_util: non-root repeats wait for every first, including delayed root") {
    mpi_startup_requests startup;
    startup.init(4);
    std::vector<int> forwarded;
    REQUIRE(startup.request(1, note_request, &forwarded) == NULL);
    startup.answered(1, false);
    REQUIRE(startup.request(1, note_request, &forwarded) == NULL);
    CHECK(forwarded == std::vector<int>({1}));
    REQUIRE(startup.request(2, note_request, &forwarded) == NULL);
    startup.answered(2, false);
    REQUIRE(startup.request(2, note_request, &forwarded) == NULL);
    CHECK(forwarded == std::vector<int>({1, 2}));
    REQUIRE(startup.request(3, note_request, &forwarded) == NULL);
    startup.answered(3, false);
    CHECK(forwarded == std::vector<int>({1, 2, 3}));
    CHECK(startup.active());
    REQUIRE(startup.request(0, note_request, &forwarded) == NULL);
    CHECK(forwarded == std::vector<int>({1, 2, 3, 0, 1, 2}));
    CHECK_FALSE(startup.active());
    // Once all firsts passed, the coordinator alone decides when to answer.
    REQUIRE(startup.request(3, note_request, &forwarded) == NULL);
    REQUIRE(startup.request(0, note_request, &forwarded) == NULL);
    CHECK(forwarded == std::vector<int>({1, 2, 3, 0, 1, 2, 3, 0}));
}

TEST_CASE("mpi_mem_util: root and peer deferred repeats flush in FIFO order") {
    mpi_startup_requests startup;
    startup.init(4);
    std::vector<int> forwarded;
    for (int rank : {0, 1}) {
        REQUIRE(startup.request(rank, note_request, &forwarded) == NULL);
        startup.answered(rank, false);
    }
    for (int rank : {1, 0}) REQUIRE(startup.request(rank, note_request, &forwarded) == NULL);
    REQUIRE(startup.request(2, note_request, &forwarded) == NULL);
    startup.answered(2, false);
    REQUIRE(startup.request(2, note_request, &forwarded) == NULL);
    CHECK(forwarded == std::vector<int>({0, 1, 2}));
    REQUIRE(startup.request(3, note_request, &forwarded) == NULL);
    CHECK(forwarded == std::vector<int>({0, 1, 2, 3, 1, 0, 2}));
    REQUIRE(startup.request(2, note_request, &forwarded) == NULL);
    CHECK(forwarded.back() == 2);
}

TEST_CASE("mpi_mem_util: startup rejects duplicate pending and no-more requests") {
    mpi_startup_requests startup;
    startup.init(3);
    std::vector<int> forwarded;
    REQUIRE(startup.request(1, note_request, &forwarded) == NULL);
    const char *error = startup.request(1, note_request, &forwarded);
    REQUIRE(error != NULL);
    CHECK(std::string(error) == "asked for a batch while its last request was pending");
    startup.answered(1, true);
    error = startup.request(1, note_request, &forwarded);
    REQUIRE(error != NULL);
    CHECK(std::string(error) == "asked for a batch after it was told there are no more");
    REQUIRE(startup.request(0, note_request, &forwarded) == NULL);
    startup.answered(0, false);
    REQUIRE(startup.request(0, note_request, &forwarded) == NULL);
    error = startup.request(0, note_request, &forwarded);
    REQUIRE(error != NULL);
    CHECK(std::string(error) == "asked for a batch while its last request was pending");
    CHECK(forwarded == std::vector<int>({1, 0}));
    CHECK(startup.active());
}

TEST_CASE("mpi_mem_util: empty input needs no repeat; one rank has no startup gate") {
    for (size_t ranks : {1, 4}) {
        mpi_startup_requests startup;
        startup.init(ranks);
        std::vector<int> forwarded, expected;
        for (int rank = (int)ranks - 1; rank >= 0; --rank) {
            REQUIRE(startup.request(rank, note_request, &forwarded) == NULL);
            startup.answered(rank, true);
            expected.push_back(rank);
            CHECK(forwarded == expected);
        }
        CHECK_FALSE(startup.active());
        REQUIRE(startup.request(0, note_request, &forwarded) == NULL);
        expected.push_back(0);  // Steady-state protocol errors belong to coordinator.
        CHECK(forwarded == expected);
        CHECK(startup.request(-1, note_request, &forwarded) != NULL);
        CHECK(startup.request((int)ranks, note_request, &forwarded) != NULL);
        CHECK(forwarded == expected);
    }
}

TEST_CASE("mpi_mem_util: the spool hands out the input's bytes in order") {
    mpi_spool_t s;
    const std::string in = "@r1\nACGT\n+\nIIII\n@r2\nTTTT\n+\nIIII\n";
    // Read in pieces that do not follow the records.
    REQUIRE(mpi_spool_append(&s, in.data(), 5) == 0);
    REQUIRE(mpi_spool_append(&s, in.data() + 5, 20) == 0);
    REQUIRE(mpi_spool_append(&s, in.data() + 25, in.size() - 25) == 0);
    char *out = (char *)1;
    // An empty batch range.
    REQUIRE(mpi_spool_take(&s, 0, 0, &out) == 0);
    CHECK(out == NULL);
    // The first record, then the second.
    REQUIRE(mpi_spool_take(&s, 0, 16, &out) == 0);
    REQUIRE(out != NULL);
    CHECK(std::string(out, 16) == in.substr(0, 16));
    free(out);
    CHECK(s.base == 16);
    // A range that does not start at what is held, or runs past it.
    CHECK(mpi_spool_take(&s, 0, 16, &out) == -1);
    CHECK(mpi_spool_take(&s, 17, 20, &out) == -1);
    CHECK(mpi_spool_take(&s, 16, in.size() + 1, &out) == -1);
    CHECK(mpi_spool_take(&s, 20, 16, &out) == -1);
    REQUIRE(mpi_spool_take(&s, 16, in.size(), &out) == 0);
    CHECK(std::string(out, in.size() - 16) == in.substr(16));
    free(out);
    CHECK(s.len == 0);
    // Bytes read after a take go on from there.
    REQUIRE(mpi_spool_append(&s, "@r3\n", 4) == 0);
    REQUIRE(mpi_spool_take(&s, in.size(), in.size() + 4, &out) == 0);
    CHECK(std::string(out, 4) == "@r3\n");
    free(out);
    mpi_spool_free(&s);
    CHECK(s.buf == NULL);
}

TEST_CASE("mpi_mem_util: a take copies its batch only, and appends reuse the room taken") {
    mpi_spool_t s;
    // One large read, then many small batches off its front: the held bytes
    // stay where they are (no copy of the rest per batch).
    std::string in;
    for (int i = 0; i < 5000; ++i) in += "@r" + std::to_string(i) + "\nACGT\n+\nIIII\n";
    REQUIRE(mpi_spool_append(&s, in.data(), in.size()) == 0);
    const char *const buf = s.buf;
    const size_t cap = s.cap;
    uint64_t at = 0;
    char *out = NULL;
    for (int i = 0; i < 100; ++i) {
        const size_t rec = in.find('@', (size_t)at + 1) - (size_t)at;
        REQUIRE(mpi_spool_take(&s, at, at + rec, &out) == 0);
        CHECK(std::string(out, rec) == in.substr((size_t)at, rec));
        free(out);
        at += rec;
    }
    CHECK(s.buf == buf);
    CHECK(s.buf + s.head == buf + at);   // the rest was not moved
    CHECK(s.base == at);
    CHECK(s.len == in.size() - at);
    // Appending past the end moves what is held to the front, in order,
    // before it grows the buffer.
    const std::string more(cap - s.len, 'x');
    REQUIRE(mpi_spool_append(&s, more.data(), more.size()) == 0);
    CHECK(s.cap == cap);
    CHECK(s.len == cap);
    REQUIRE(mpi_spool_take(&s, at, at + (in.size() - at) + more.size(), &out) == 0);
    CHECK(std::string(out, in.size() - at) == in.substr((size_t)at));
    CHECK(std::string(out + (in.size() - at), more.size()) == more);
    free(out);
    CHECK(s.len == 0);
    mpi_spool_free(&s);
}

TEST_CASE("mpi_mem_util: a direct BGZF input is read directly up to where its block map ends, then fed") {
    // Blocks 0 and 1 are entry points; member 2 has FNAME set as well as
    // FEXTRA, so the reader leaves it to its gzip decoder and the walk stops
    // there; another member follows it. Only the walk reads this file.
    bgzf_file_t z;
    z.block(text_of(1000, 1));
    z.block(text_of(900, 2));
    z.block(text_of(800, 3), 0x08);
    z.block(text_of(700, 4));
    const uint64_t U = z.uoff[2];
    bwa_tests::TempDir dir("mpi-bgzf");   // removes the file however the case ends
    const owned_fd_t file(temp_fd(dir, "in.gz", z.file));
    const int fd = file.fd;
    bgzf_walk_t *w = bgzf_walk_new(fd);
    mpi_input_spool_t s;
    s.walk = w;
    s.keep_from = UINT64_MAX;
    mpi_walk_stop_t stop;
    std::string e;
    // Reads in pieces that cross block borders, as the parser asks for them.
    // keep_from is found in the read that reaches past the stop, mid-read.
    REQUIRE(mpi_input_spool_add(&s, z.text.data(), 600, &stop, &e) == 0);
    REQUIRE(mpi_input_spool_add(&s, z.text.data() + 600, (size_t)(U - 5 - 600), &stop, &e) == 0);
    CHECK(s.keep_from == UINT64_MAX);
    CHECK(s.held.len == 0);
    REQUIRE(mpi_input_spool_add(&s, z.text.data() + U - 5, 30, &stop, &e) == 1);
    CHECK(s.keep_from == U);
    CHECK(stop.text_offset == U);
    CHECK(stop.file_offset == z.coff[2]);
    REQUIRE(stop.why != nullptr);
    CHECK(std::string(stop.why) == "a gzip member with header flags other than FEXTRA");
    CHECK(s.held.base == U);
    CHECK(s.held.len == 25);   // the bytes of that read at and past U
    REQUIRE(mpi_input_spool_add(&s, z.text.data() + U + 25, z.text.size() - (size_t)(U + 25), &stop, &e) == 0);
    CHECK(s.held.len == z.text.size() - U);

    mpi_in_entry_t in;
    char *out = nullptr;
    // A batch inside block 1 is entered at block 1.
    REQUIRE(mpi_input_spool_take(&s, 0, 1200, &in, &out, &e) == 0);
    CHECK(in.how == MPI_IN_BGZF);
    CHECK(in.coff == z.coff[0]);
    CHECK(in.skip == 0);
    CHECK(out == nullptr);
    // A batch that starts before U and ends past it is still read directly
    // (from block 1), and the held bytes it covers are dropped.
    REQUIRE(mpi_input_spool_take(&s, 1200, U + 100, &in, &out, &e) == 0);
    CHECK(in.how == MPI_IN_BGZF);
    CHECK(in.coff == z.coff[1]);
    CHECK(in.skip == 200);
    CHECK(out == nullptr);
    CHECK(s.held.base == U + 100);
    // The batches from there on are fed, with exactly their text.
    REQUIRE(mpi_input_spool_take(&s, U + 100, U + 400, &in, &out, &e) == 0);
    CHECK(in.how == MPI_IN_FED);
    REQUIRE(out != nullptr);
    CHECK(std::string(out, 300) == z.text.substr((size_t)U + 100, 300));
    free(out);
    // Not the next range: refused, with a message.
    CHECK(mpi_input_spool_take(&s, U + 401, U + 500, &in, &out, &e) == -1);
    CHECK(e.find("is not within the") != std::string::npos);
    mpi_input_spool_free(&s);
    bgzf_walk_free(w);
}

TEST_CASE("mpi_mem_util: a fed batch that starts exactly where the block map ends") {
    bgzf_file_t z;
    z.block(text_of(500, 1));
    z.block(text_of(400, 2), 0x08);
    const uint64_t U = z.uoff[1];
    bwa_tests::TempDir dir("mpi-bgzf");   // removes the file however the case ends
    const owned_fd_t file(temp_fd(dir, "in.gz", z.file));
    const int fd = file.fd;
    bgzf_walk_t *w = bgzf_walk_new(fd);
    mpi_input_spool_t s;
    s.walk = w;
    s.keep_from = UINT64_MAX;
    mpi_walk_stop_t stop;
    std::string e;
    REQUIRE(mpi_input_spool_add(&s, z.text.data(), z.text.size(), &stop, &e) == 1);
    CHECK(s.keep_from == U);
    mpi_in_entry_t in;
    char *out = nullptr;
    REQUIRE(mpi_input_spool_take(&s, 0, U, &in, &out, &e) == 0);
    CHECK(in.how == MPI_IN_BGZF);
    CHECK(s.held.base == U);   // nothing dropped: the range ends where the map does
    REQUIRE(mpi_input_spool_take(&s, U, z.text.size(), &in, &out, &e) == 0);
    CHECK(in.how == MPI_IN_FED);
    REQUIRE(out != nullptr);
    CHECK(std::string(out, z.text.size() - U) == z.text.substr((size_t)U));
    free(out);
    mpi_input_spool_free(&s);
    bgzf_walk_free(w);
}

TEST_CASE("mpi_mem_util: fed and plain direct inputs, and a reader that reads past the block map") {
    std::string e;
    mpi_walk_stop_t stop;
    mpi_in_entry_t in;
    char *out = nullptr;
    // Fed: every byte held and handed out.
    mpi_input_spool_t fed;
    REQUIRE(mpi_input_spool_add(&fed, "@r\nAC\n+\nII\n", 11, &stop, &e) == 0);
    REQUIRE(mpi_input_spool_take(&fed, 0, 11, &in, &out, &e) == 0);
    CHECK(in.how == MPI_IN_FED);
    REQUIRE(out != nullptr);
    CHECK(std::string(out, 11) == "@r\nAC\n+\nII\n");
    free(out);
    mpi_input_spool_free(&fed);
    // Plain direct: nothing held, ranges checked.
    mpi_input_spool_t plain;
    plain.keep_from = UINT64_MAX;
    REQUIRE(mpi_input_spool_add(&plain, "0123456789", 10, &stop, &e) == 0);
    CHECK(plain.held.len == 0);
    REQUIRE(mpi_input_spool_take(&plain, 0, 4, &in, &out, &e) == 0);
    CHECK(in.how == MPI_IN_PLAIN);
    CHECK(out == nullptr);
    CHECK(mpi_input_spool_take(&plain, 4, 11, &in, &out, &e) == -1);
    mpi_input_spool_free(&plain);
    // More bytes than the BGZF blocks hold: the reader and the map disagree.
    bgzf_file_t z;
    z.block(text_of(300, 1));
    bwa_tests::TempDir dir("mpi-bgzf");   // removes the file however the case ends
    const owned_fd_t file(temp_fd(dir, "in.gz", z.file));
    const int fd = file.fd;
    bgzf_walk_t *w = bgzf_walk_new(fd);
    mpi_input_spool_t s;
    s.walk = w;
    s.keep_from = UINT64_MAX;
    std::string more = z.text + "extra";
    CHECK(mpi_input_spool_add(&s, more.data(), more.size(), &stop, &e) == -1);
    CHECK(e.find("read past the end of its BGZF block map") != std::string::npos);
    mpi_input_spool_free(&s);
    bgzf_walk_free(w);
}

TEST_CASE("mpi_mem_util: the CRC-32 of a BGZF range is of its decompressed bytes only") {
    bgzf_file_t z;
    z.block(text_of(1000, 1));
    z.block(text_of(900, 2));
    bwa_tests::TempDir dir("mpi-bgzf");   // removes the file however the case ends
    const owned_fd_t file(temp_fd(dir, "in.gz", z.file));
    const int fd = file.fd;
    uint32_t crc = 0;
    REQUIRE(mpi_crc_bgzf_range(fd, z.coff[0], 700, 800, &crc) == 0);
    CHECK(crc == crc32_ref((const unsigned char *)z.text.data() + 700, 800));
    REQUIRE(mpi_crc_bgzf_range(fd, z.coff[1], 0, 0, &crc) == 0);
    CHECK(crc == 0);
    CHECK(mpi_crc_bgzf_range(fd, z.coff[0] + 1, 0, 10, &crc) == -1);   // not a block start
}

TEST_CASE("mpi_mem_util: a reopened BGZF input needs an open file description of its own") {
    bgzf_file_t z;
    z.block(text_of(1000, 1));
    bwa_tests::TempDir dir("mpi-reopen");   // removes the files however the case ends
    const std::string path = dir.file("in.gz");
    const owned_fd_t scanner_fd(temp_fd(dir, "in.gz", z.file));
    const int scanner = scanner_fd.fd;
    char hdr[18];
    REQUIRE(read(scanner, hdr, sizeof(hdr)) == (ssize_t)sizeof(hdr));   // as fast_reader_dopen has
    struct stat st;
    REQUIRE(fstat(scanner, &st) == 0);
    const char *why = nullptr;
    // The path: a description of its own, at 0, blocking.
    const owned_fd_t f_fd(mpi_reopen_independent(path.c_str(), scanner, &st, &why));
    const int f = f_fd.fd;
    REQUIRE(f >= 0);
    CHECK(lseek(f, 0, SEEK_CUR) == 0);
    CHECK((fcntl(f, F_GETFL) & O_NONBLOCK) == 0);
    REQUIRE(lseek(f, 500, SEEK_SET) == 500);
    CHECK(lseek(scanner, 0, SEEK_CUR) == 18);
    // /dev/fd/N: on macOS and BSD the scanner's own description, which must be
    // refused; where it is a new description (Linux), it must be independent.
    const std::string devfd = "/dev/fd/" + std::to_string(scanner);
    const owned_fd_t g_fd(mpi_reopen_independent(devfd.c_str(), scanner, &st, &why));
    const int g = g_fd.fd;
#if defined(__APPLE__) || defined(__FreeBSD__)
    CHECK(g == -1);
    REQUIRE(why != nullptr);
    CHECK(std::string(why).find("not the file") != std::string::npos);
#endif
    if (g >= 0) {
        REQUIRE(lseek(g, 700, SEEK_SET) == 700);
        CHECK(lseek(scanner, 0, SEEK_CUR) == 18);
    }
    // Another file at the path: refused.
    const owned_fd_t other_fd(temp_fd(dir, "other.gz", z.file));
    const int other = other_fd.fd;
    struct stat ost;
    REQUIRE(fstat(other, &ost) == 0);
    CHECK(mpi_reopen_independent(path.c_str(), other, &ost, &why) == -1);
}
}  // TEST_SUITE

TEST_CASE("mpi_mem_util: a received batch entry is checked before its dictionary is taken" *
          doctest::test_suite("unit/mpi_mem_util")) {
    // An indexed gzip batch [ubeg, uend) of an input of 10000 compressed and
    // 200000 decompressed bytes, restarting 50000 bytes into a member whose
    // dictionary is full.
    const uint64_t csize = 10000, usize = 200000, ubeg = 120000, uend = 130000;
    mpi_in_entry_t good = {};
    good.how = MPI_IN_GZIP;
    good.coff = 4000;
    good.skip = 20000;  // restart at 100000
    good.member_bytes = 50000;
    good.member_crc32 = 0x12345678;
    good.dictionary_length = GZIP_INDEX_WINDOW;
    good.bits = 3;
    CHECK(mpi_in_entry_error(good, ubeg, uend, csize, usize) == NULL);
    mpi_in_entry_t start = good;  // a member start: empty prefix, no dictionary
    start.member_bytes = 0;
    start.member_crc32 = 0;
    start.dictionary_length = 0;
    start.bits = 0;
    CHECK(mpi_in_entry_error(start, ubeg, uend, csize, usize) == NULL);
    mpi_in_entry_t plain = {};
    plain.how = MPI_IN_PLAIN;
    CHECK(mpi_in_entry_error(plain, ubeg, uend, csize, 0) == NULL);

    struct bad_t {
        const char *what;
        void (*edit)(mpi_in_entry_t &);
        uint64_t ubeg, uend;
    };
    const bad_t bad[] = {
        {"unknown mode", [](mpi_in_entry_t &e) { e.how = 4; }, ubeg, uend},
        {"pad", [](mpi_in_entry_t &e) { e.pad = 1; }, ubeg, uend},
        {"reserved", [](mpi_in_entry_t &e) { e.reserved = 1; }, ubeg, uend},
        {"reversed range", [](mpi_in_entry_t &) {}, uend, ubeg},
        {"range past the input", [](mpi_in_entry_t &) {}, ubeg, usize + 1},
        {"skip past the batch", [](mpi_in_entry_t &e) { e.skip = ubeg + 1; }, ubeg, uend},
        {"no compressed offset", [](mpi_in_entry_t &e) { e.coff = 0; }, ubeg, uend},
        {"compressed offset at the end", [](mpi_in_entry_t &e) { e.coff = csize; }, ubeg, uend},
        {"eight residual bits", [](mpi_in_entry_t &e) { e.bits = 8; }, ubeg, uend},
        {"dictionary over the window", [](mpi_in_entry_t &e) { e.dictionary_length = GZIP_INDEX_WINDOW + 1; }, ubeg, uend},
        {"dictionary under the prefix", [](mpi_in_entry_t &e) { e.dictionary_length = GZIP_INDEX_WINDOW - 1; }, ubeg, uend},
        {"short prefix, full dictionary", [](mpi_in_entry_t &e) { e.member_bytes = 100; }, ubeg, uend},
        {"prefix before the input start", [](mpi_in_entry_t &e) { e.member_bytes = 100001; }, ubeg, uend},
        {"empty prefix with a CRC", [](mpi_in_entry_t &e) {
             e.member_bytes = 0; e.dictionary_length = 0; e.bits = 0; e.member_crc32 = 1; }, ubeg, uend},
        {"empty prefix with bits", [](mpi_in_entry_t &e) {
             e.member_bytes = 0; e.dictionary_length = 0; e.member_crc32 = 0; e.bits = 1; }, ubeg, uend},
    };
    for (const bad_t &b : bad) {
        const std::string what = b.what;
        CAPTURE(what);
        mpi_in_entry_t e = good;
        b.edit(e);
        CHECK(mpi_in_entry_error(e, b.ubeg, b.uend, csize, usize) != NULL);
    }
    // Gzip restart fields on an entry of another mode.
    for (int field = 0; field < 4; ++field) {
        CAPTURE(field);
        mpi_in_entry_t e = plain;
        if (field == 0) e.member_bytes = 1;
        if (field == 1) e.member_crc32 = 1;
        if (field == 2) e.dictionary_length = 1;
        if (field == 3) e.bits = 1;
        const char *why = mpi_in_entry_error(e, ubeg, uend, csize, 0);
        REQUIRE(why != NULL);
        CHECK(std::string(why) == "gzip restart metadata for another input mode");
    }
}
