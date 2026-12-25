#!/bin/sh
# Runs the specs that need only `tensomite/core` with nothing else loaded, so
# that the core cannot come to depend on the layers above it. Extra arguments go
# to `crystal spec`, e.g. `scripts/spec_core.sh -Dcuda`.
set -eu
cd "$(dirname "$0")/.."
set -- "$@" --order random -Dcore
for name in attention autograd bf16 blas buffer_pool composite cross_entropy device diagram dtype \
  elementwise f16 half_compute host_kernels kernel maths profile_report reduce row_ops structural tensor view; do
  set -- "$@" "spec/${name}_spec.cr"
done
exec crystal spec "$@"
