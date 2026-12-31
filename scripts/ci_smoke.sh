#!/usr/bin/env bash
# Quick correctness checks for every benchmark binary.
# Runs in seconds with tiny problem sizes; used by CI and can be run by hand:
#   ./scripts/ci_smoke.sh build
set -euo pipefail

BUILD_DIR="${1:-build}"
MPIRUN="${MPIRUN:-mpirun}"
MPI_FLAGS="${MPI_FLAGS:---oversubscribe}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

fail() { echo "FAIL: $*" >&2; exit 1; }
step() { echo; echo "== $* =="; }

for bin in stream_triad fp64_roofline stencil3d_omp storage_bw mpi_pingpong mpi_allreduce stencil3d_mpi; do
    [ -x "$BUILD_DIR/$bin" ] || fail "missing binary $BUILD_DIR/$bin"
done

step "STREAM Triad"
out=$("$BUILD_DIR/stream_triad" 2000000 5)
echo "$out"
grep -q "Check=3.50" <<<"$out" || fail "stream_triad checksum is not 3.50"

step "FP64 roofline (12 points, all positive)"
rf=$("$BUILD_DIR/fp64_roofline" 1000000 2 --csv)
echo "$rf" | tail -n 3
[ "$(wc -l <<<"$rf")" -eq 12 ] || fail "fp64_roofline should print 12 rows"
awk -F, '$9 <= 0 { bad=1 } END { exit bad }' <<<"$rf" || fail "fp64_roofline reported non-positive GFLOP/s"

step "Storage (small O_DIRECT test + metadata)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
io=$("$BUILD_DIR/storage_bw" --dir "$tmp" --size-mib 32 --block-kib 1024 --streams 2 --reps 1 --csv)
echo "$io"
[ "$(wc -l <<<"$io")" -eq 2 ] || fail "storage_bw should print a write and a read row"
awk -F, '$9 <= 0 { bad=1 } END { exit bad }' <<<"$io" || fail "storage_bw reported zero bandwidth"
meta=$("$BUILD_DIR/storage_bw" --dir "$tmp" --meta-files 200 --reps 1 --csv)
echo "$meta"
awk -F, '$11 <= 0 { bad=1 } END { exit bad }' <<<"$meta" || fail "metadata test reported zero ops/s"
[ -z "$(ls -A "$tmp")" ] || fail "storage_bw left files behind in $tmp"

step "3D stencil, OpenMP (naive vs tiled must agree)"
l2_naive=$("$BUILD_DIR/stencil3d_omp" --n 48 --steps 10 --kernel naive --csv | awk -F, '{print $NF}')
l2_tiled=$("$BUILD_DIR/stencil3d_omp" --n 48 --steps 10 --kernel tiled --csv | awk -F, '{print $NF}')
echo "naive L2=$l2_naive  tiled L2=$l2_tiled"
[ "$l2_naive" = "$l2_tiled" ] || fail "naive and tiled kernels give different results"
awk -v e="$l2_tiled" 'BEGIN { exit !(e < 1e-3) }' || fail "stencil error too large: $l2_tiled"

step "3D stencil, OpenMP (result must not depend on thread count)"
for t in 1 3; do
    l2_t=$(OMP_NUM_THREADS=$t "$BUILD_DIR/stencil3d_omp" --n 48 --steps 10 --kernel tiled --csv | awk -F, '{print $NF}')
    echo "$t threads L2=$l2_t"
    [ "$l2_t" = "$l2_tiled" ] || fail "stencil result changes with $t threads"
done

step "3D stencil, finer grid must be more accurate (2nd-order convergence)"
l2_fine=$("$BUILD_DIR/stencil3d_omp" --n 96 --steps 10 --kernel tiled --csv | awk -F, '{print $NF}')
echo "48^3 L2=$l2_tiled  96^3 L2=$l2_fine"
awk -v c="$l2_tiled" -v f="$l2_fine" 'BEGIN { exit !(f < c) }' || fail "error did not shrink on the finer grid"

step "MPI ping-pong (2 ranks, 23 sizes, latency grows with size)"
pp=$($MPIRUN -np 2 $MPI_FLAGS "$BUILD_DIR/mpi_pingpong" --csv)
echo "$pp" | tail -n 3
[ "$(wc -l <<<"$pp")" -eq 23 ] || fail "mpi_pingpong should print 23 message sizes"
first=$(head -n 1 <<<"$pp" | cut -d, -f5)
last=$(tail -n 1 <<<"$pp" | cut -d, -f5)
awk -v a="$first" -v b="$last" 'BEGIN { exit !(b > a) }' || fail "32 MiB latency should exceed 8 B latency"

step "MPI Allreduce (2 ranks, checksum must equal rank count)"
ar=$($MPIRUN -np 2 $MPI_FLAGS "$BUILD_DIR/mpi_allreduce" --csv)
echo "$ar" | tail -n 3
awk -F, '$NF != "2.0" { bad=1 } END { exit bad }' <<<"$ar" || fail "allreduce checksum mismatch"

step "3D stencil, MPI + OpenMP (must match the OpenMP result)"
for np in 2 3; do
    for halo in blocking overlap; do
        l2_mpi=$($MPIRUN -np "$np" $MPI_FLAGS -x OMP_NUM_THREADS=1 "$BUILD_DIR/stencil3d_mpi" \
            --n 48 --steps 10 --halo "$halo" --csv | awk -F, '{print $NF}')
        echo "mpi np=$np $halo L2=$l2_mpi"
        [ "$l2_mpi" = "$l2_tiled" ] || fail "MPI (np=$np, $halo) result $l2_mpi differs from OpenMP $l2_tiled"
    done
done

step "Bad arguments must be rejected"
expect_fail() { if "$@" >/dev/null 2>&1; then fail "expected failure: $*"; fi; echo "ok (rejected): $*"; }
expect_fail "$BUILD_DIR/storage_bw"
expect_fail "$BUILD_DIR/storage_bw" --dir "$tmp" --block-kib 3
expect_fail "$BUILD_DIR/stencil3d_omp" --kernel bogus
expect_fail "$BUILD_DIR/stencil3d_omp" --nonsense

echo
echo "All smoke tests passed."
