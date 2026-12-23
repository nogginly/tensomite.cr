#!/bin/sh
# Runs tensomite's Metal matmul kernels on the CPU and checks that every tiled
# variant, and the tiled two passes, give split-K's bits, on a set of shapes
# (matmul.cpp); then that the elementwise kernels, forward row ops, rotary
# embeddings and fused attention give on 16-bit sources the bits of their f32
# kernels rounded once, and that the cross-entropy kernels give the bits of
# log_softmax, pick, place and log_softmax_grad (rows.cpp). Exits non-zero on a
# mismatch.
#
#     scripts/emulate_metal/run.sh
#
# A reference for working on Metal kernels without a Mac, not part of CI: it
# checks indexing and the order of arithmetic, not MSL's own rules, which only
# the Metal compiler applies. Needs g++ with C++20.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "${work:?}"' EXIT

# The prelude, then the kernels from the serial matmul to the block formats.
python3 - "$root/src/tensomite/metal" "$work/kernels.inc" <<'PY'
import pathlib, sys
metal, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
prelude = (metal / "prelude.metal").read_text()
prelude = prelude.replace("#include <metal_stdlib>", "").replace("using namespace metal;", "")
source = (metal / "kernels.metal").read_text()
start = source.index("// Output element i of a batched matrix product")
end = source.index("// Block formats (Q8_0")
out.write_text(prelude + "\n" + source[start:end])
# The prelude, the elementwise kernels, the error reports, the reductions'
# sizes, then the row ops, attention and rotary embeddings, up to band attention.
elementwise = source[source.index("// Elementwise kernels"):source.index("// The hash dropout masks")]
elementwise += source[source.index("// Records the first out-of-range index"):source.index("// Output element i is column i % width")]
sizes = source[source.index("#define REDUCE_THREADS"):source.index("#define ATTENTION_POSITIONS")]
sizes += "#define ATTENTION_POSITIONS 4096\n#define CHUNK 64\n"
rows = source[source.index("// Fused row ops"):source.index("// Band attention (see Op::BandStats)")]
# A threadgroup pointer passed to a helper is an ordinary pointer here.
rows = rows.replace("threadgroup float*", "float*")
(out.parent / "rows.inc").write_text(prelude + "\n" + elementwise + sizes + rows)
PY

g++ -std=c++20 -O1 -ffp-contract=off -fno-fast-math -pthread -Wno-attributes \
  -I"$here" -I"$work" "$here/matmul.cpp" -o "$work/matmul"
g++ -std=c++20 -O1 -ffp-contract=off -fno-fast-math -pthread -Wno-attributes \
  -I"$here" -I"$work" "$here/rows.cpp" -o "$work/rows"
"$work/matmul"
"$work/rows"
