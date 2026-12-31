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

step "FP64 roofline"
"$BUILD_DIR/fp64_roofline" 1000000 2 --csv | tail -n 3

step "Storage (small O_DIRECT test + metadata)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$BUILD_DIR/storage_bw" --dir "$tmp" --size-mib 32 --block-kib 1024 --streams 2 --reps 1
"$BUILD_DIR/storage_bw" --dir "$tmp" --meta-files 200 --reps 1

step "3D stencil, OpenMP (naive vs tiled must agree)"
l2_naive=$("$BUILD_DIR/stencil3d_omp" --n 48 --steps 10 --kernel naive --csv | awk -F, '{print $NF}')
l2_tiled=$("$BUILD_DIR/stencil3d_omp" --n 48 --steps 10 --kernel tiled --csv | awk -F, '{print $NF}')
echo "naive L2=$l2_naive  tiled L2=$l2_tiled"
[ "$l2_naive" = "$l2_tiled" ] || fail "naive and tiled kernels give different results"
awk -v e="$l2_tiled" 'BEGIN { exit !(e < 1e-3) }' || fail "stencil error too large: $l2_tiled"

step "MPI ping-pong (2 ranks)"
$MPIRUN -np 2 $MPI_FLAGS "$BUILD_DIR/mpi_pingpong" --csv | tail -n 3

step "MPI Allreduce (2 ranks, checksum must equal rank count)"
ar=$($MPIRUN -np 2 $MPI_FLAGS "$BUILD_DIR/mpi_allreduce" --csv)
echo "$ar" | tail -n 3
awk -F, '$NF != "2.0" { bad=1 } END { exit bad }' <<<"$ar" || fail "allreduce checksum mismatch"

step "3D stencil, MPI + OpenMP (must match the OpenMP result)"
for halo in blocking overlap; do
    l2_mpi=$($MPIRUN -np 2 $MPI_FLAGS -x OMP_NUM_THREADS=1 "$BUILD_DIR/stencil3d_mpi" \
        --n 48 --steps 10 --halo "$halo" --csv | awk -F, '{print $NF}')
    echo "mpi $halo L2=$l2_mpi"
    [ "$l2_mpi" = "$l2_tiled" ] || fail "MPI ($halo) result $l2_mpi differs from OpenMP $l2_tiled"
done

echo
echo "All smoke tests passed."
