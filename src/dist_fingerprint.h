/* src/dist_fingerprint.h -- what every process of a split run must agree on.
 *
 * When the batches of one `bwa-mem3 mem` run are aligned by several processes
 * (src/mem_dist.h), each writes what a single process would only if all of
 * them run the same program with the same settings on the same reference:
 * the batch borders come from the root's border search with the root's
 * task_size, the read numbering from the root's count, and every batch's text
 * from the aligner of the process that holds it. A process started with
 * another command line, another BWA_MEM3_CHUNK_CAP or other bwa-mem3
 * variable (which mpirun does not forward to remote nodes unless asked),
 * another version or another index would write different bytes for its
 * batches, silently.
 *
 * The index is compared by its reference: the SAM header (contig names and
 * lengths, ALT flags) and a hash of the packed sequence, loaded contig
 * metadata, ambiguous runs and effective ALT projection/exclusion mappings
 * (dist_index_hash). The .bwt and .sa built from that
 * reference are not compared.
 *
 * So each process describes itself as a fingerprint (a list of named fields),
 * the root sends its own to every other process, and each compares; a
 * difference stops the run and names the field. The fields are compared as
 * text, so the comparison and the encoding that carries a fingerprint between
 * processes need no MPI and are unit-tested (test/unit/test_dist_fingerprint.cpp).
 */
#ifndef BWA_DIST_FINGERPRINT_H
#define BWA_DIST_FINGERPRINT_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "bntseq.h"
#include "alt_lift.h"

/* A process's fingerprint: (name, value) fields, in the order they are
 * compared. Values are arbitrary bytes. */
struct dist_fingerprint_t {
    std::vector<std::pair<std::string, std::string>> fields;
    void add(const char *name, const std::string &value) { fields.emplace_back(name, value); }
};

/* What a process of a split run is fingerprinted from. The first part is
 * known as soon as the process starts, so it is compared before the index is
 * loaded; the second only once the index is loaded and the header written. */
struct dist_fingerprint_in_t {
    /* At the start. */
    const char *version = NULL;  /* the program version (PACKAGE_VERSION) */
    int argc = 0;                /* the command line, argv[0] included */
    char *const *argv = NULL;
    std::vector<std::string> environment;   /* the bwa-mem3 variables that are set, as NAME=VALUE */
    /* Before the first batch. */
    int64_t task_size = 0;       /* bases per batch (aux->task_size) */
    int flag = 0;                /* mem_opt_t.flag */
    int n_threads = 0;           /* -t */
    uint64_t header_len = 0;     /* the SAM header's length and its hash */
    uint64_t header_hash = 0;
    uint64_t index_hash = 0;     /* the reference's content: dist_index_hash */
};

/* The fingerprint a process compares at the start, with these fields in this
 * order: version, argv (the arguments joined with NUL bytes), long_size
 * (sizeof(long)), byte_order and environment (the variables sorted and joined
 * with NUL bytes). */
dist_fingerprint_t dist_fingerprint_make_start(const dist_fingerprint_in_t &in);

/* The fingerprint a process compares before its first batch: task_size, flag,
 * threads, header_length, header_hash and index_hash. */
dist_fingerprint_t dist_fingerprint_make_run(const dist_fingerprint_in_t &in);

/* An encoding of `f` as bytes, for sending to another process. */
std::string dist_fingerprint_encode(const dist_fingerprint_t &f);

/* Decode bytes from dist_fingerprint_encode into *f: 0, or -1 (with *f
 * emptied) when they are malformed. */
int dist_fingerprint_decode(const void *data, size_t len, dist_fingerprint_t *f);

/* The longest line dist_fingerprint_diff returns, in bytes, so a caller can
 * send it in a fixed-size message. */
constexpr size_t DIST_DIFF_MAX = 400;

/* Compare this process's fingerprint with the root's: "" when they agree,
 * otherwise one line naming the first field that differs, with both values
 * ("task_size: this process has 100000, rank 0 has 20000000"); a field one
 * side lacks is reported as missing. For a field of NUL-separated items
 * (argv, environment) the first item that differs is shown, with its number
 * ("argv: item 3: this process has 16, rank 0 has 8"); a long value is shown
 * from shortly before its first difference. Bytes other than printable ASCII
 * are shown escaped, and long values cut short, so the line is shorter than
 * DIST_DIFF_MAX bytes. */
std::string dist_fingerprint_diff(const dist_fingerprint_t &mine, const dist_fingerprint_t &root);

/* A 64-bit hash of `len` bytes, continued from `h` (start from 0), that reads
 * them a word at a time: for content too large for a byte-at-a-time hash (a
 * reference's packed sequence). Not FNV-1a; equal bytes hash equal on every
 * host of the same byte order. */
uint64_t dist_content_hash(uint64_t h, const void *data, size_t len);

/* Loaded-reference identity: bntseq's scalar metadata, contig geometry,
 * names, annotations and effective is_alt, ambiguous runs, packed sequence
 * (`pac`, bns->l_pac / 4 + 1 bytes; NULL leaves it out), and the effective
 * `lift` table after exclusion: each entry's target, strand, position,
 * lengths and CIGAR, not addresses, the per-op offsets alt_lift_load derives
 * from those, or diagnostic counters. `lift` has no default: a caller passes
 * opt->alt_lift, or NULL only when it has none. Strings have explicit
 * lengths; NULL and empty agree. */
uint64_t dist_index_hash(const bntseq_t *bns, const uint8_t *pac, const alt_lift_t *lift);

#endif
