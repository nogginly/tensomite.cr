"""Prints a REGISTER line (see emulate.h) for each kernel in a CUDA source file.

A kernel is a function declared `extern "C" __global__`, or one a BINARY,
UNARY, MATMUL_SERIAL, MATMUL_SPLIT, MATMUL_CHUNKS, TILED or TILED_CHUNKS
macro defines. One that uses shared memory, directly or through
the tiled matmul templates, or warp shuffles, is marked to
run its threads as OS threads: every kernel that synchronises its threads
shares memory between them, and may reach __syncthreads or a shuffle through a
helper or a macro.
"""
import re
import sys

source = "".join(open(path).read() for path in sys.argv[1:])
for name in re.findall(r"^(?:BINARY|UNARY|MATMUL_SERIAL)\((\w+),", source, re.M):
    print(f"REGISTER({name}, false)")
for name in re.findall(r"^(?:TILED|TILED_CHUNKS|MATMUL_SPLIT|MATMUL_CHUNKS)\((\w+),", source, re.M):
    print(f"REGISTER({name}, true)")
parts = re.split(r'(?=^extern "C" __global__ void )', source, flags=re.M)
for part in parts:
    match = re.match(r'extern "C" __global__ void (\w+)\(', part)
    if match:
        print(f"REGISTER({match.group(1)}, {'true' if '__shared__' in part or '__syncthreads' in part or 'matmul_tiled' in part or '__shfl' in part else 'false'})")
