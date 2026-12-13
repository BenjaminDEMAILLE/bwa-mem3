#!/usr/bin/env bash
# test/regression/dist_objects_unlinked.sh
#
# The objects of a run split over several processes (the rank-side engine,
# the batch-border search, the segment byte source, the BGZF block map, the
# SAM text sink, the coordinator, the offset writer, the settings fingerprint,
# the MPI driver's MPI-free parts and the test-only driver) are in libbwa.a
# for the unit tests, but a default build must link none of them into bwa-mem3:
# main_mem reaches them only through g_mem_dist (src/mem_dist.h), which a
# default build never sets, so the linker leaves their archive members out.
# Nothing else would notice one call from the default path pulling them in.
#
# The check reads the symbol tables with nm:
#   1. positive control: libbwa.a defines a symbol of each object, so the
#      names below match this toolchain's symbols (C++ names are mangled, and
#      macOS adds a leading underscore, so they are matched as substrings);
#   2. bwa-mem3 has a symbol table (a stripped binary would pass vacuously);
#   3. bwa-mem3 has none of those symbols, and no MPI symbol: the MPI driver
#      is linked into bwa-mem3.mpi only (make USE_MPI=1), never into bwa-mem3.
# A TESTING_BUILD=1 binary links them through the test-only driver, so this
# check applies to a default build only (it fails on a testing build).
#
# Inputs:
#   BWA_MEM3 — path to a default-build bwa-mem3 binary
#   BWA_LIB  — path to the libbwa.a it was linked from (default: libbwa.a
#              next to BWA_MEM3)

set -euo pipefail
export LC_ALL=C

if [[ -z ${BWA_MEM3:-} ]]; then
    echo "FAIL: BWA_MEM3 must be set" >&2
    exit 1
fi
BWA_LIB=${BWA_LIB:-$(dirname "$BWA_MEM3")/libbwa.a}
for f in "$BWA_MEM3" "$BWA_LIB"; do
    if [[ ! -f $f ]]; then
        echo "FAIL: $f does not exist" >&2
        exit 1
    fi
done
if ! command -v nm > /dev/null; then
    echo "FAIL: nm is not installed" >&2
    exit 1
fi

# One defined symbol of each object, as a substring of its (mangled) name.
symbols="cohort_engine cohort_scan_new read_source_new bgzf_walk_new cohort_sink_new cohort_coord out_write_range"
symbols+=" mem_dist_local_from_env dist_fingerprint_make mpi_spool_take"

WORK="$(mktemp -d -t bwamem3-dist-objects-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

nm "$BWA_LIB" > "$WORK/lib.nm" 2> "$WORK/lib.err" || true
nm "$BWA_MEM3" > "$WORK/bin.nm" 2> "$WORK/bin.err" || {
    echo "FAIL: nm $BWA_MEM3 failed" >&2
    cat "$WORK/bin.err" >&2
    exit 1
}

failed=0
for s in $symbols; do
    # mem_dist_local.o is empty unless TESTING_BUILD=1, so the library holds
    # that one only in a testing build; the others are always there.
    if [[ $s != mem_dist_local_from_env ]] && ! grep -qF "$s" "$WORK/lib.nm"; then
        echo "FAIL: $BWA_LIB defines no symbol named like '$s'; this check no longer matches the library" >&2
        failed=1
    fi
done
if [[ $(wc -l < "$WORK/bin.nm") -lt 100 ]]; then
    echo "FAIL: $BWA_MEM3 has (almost) no symbol table, so this check cannot see what it links" >&2
    failed=1
fi
for s in $symbols; do
    if grep -F "$s" "$WORK/bin.nm" > "$WORK/hit"; then
        echo "FAIL: $BWA_MEM3 links split-run code ('$s'):" >&2
        head -3 "$WORK/hit" >&2
        failed=1
    fi
done
# MPI's C API (MPI_Init, PMPI_*) or the MPI driver (mpi_mem_begin, which has
# C++ linkage, so its name is inside a mangled one). The matcher is first
# shown to match the forms nm prints for both, so it cannot pass by matching
# nothing.
mpi_symbols() { grep -E '[ _]P?MPI_[A-Z][a-z_]+|mpi_mem_begin' "$@"; }
printf '%s\n' '                 U _MPI_Abort' '                 U PMPI_Init_thread' \
    '0000000100001000 T __Z13mpi_mem_beginPiPPPc' '0000000000401000 T _Z13mpi_mem_beginPiPPPc' > "$WORK/control"
if [[ $(mpi_symbols -c "$WORK/control") -ne 4 ]]; then
    echo "FAIL: the MPI symbol matcher misses a form nm prints" >&2
    exit 1
fi
if mpi_symbols "$WORK/bin.nm" > "$WORK/hit"; then
    echo "FAIL: $BWA_MEM3 links MPI or the MPI driver:" >&2
    head -3 "$WORK/hit" >&2
    failed=1
fi
[[ $failed -eq 0 ]] || exit 1
echo "PASS: $BWA_MEM3 links none of the split-run objects that libbwa.a holds, and no MPI"
