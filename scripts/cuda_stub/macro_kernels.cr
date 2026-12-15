# Prints the CUDA C++ of every kernel defined with `Tensomite.kernel`, tensomite's
# own and the specs', for each float dtype, for scripts/cuda_stub/setup.sh to
# compile as host C++.
require "../../src/tensomite"
require "../../spec/support/kernels"

{% for kernel in Tensomite::Kernel.all_subclasses %}
  {% unless kernel.abstract? %}
    {Tensomite::DType::F32, Tensomite::DType::BF16, Tensomite::DType::F16}.each { |dtype| puts {{ kernel }}::INSTANCE.cuda(dtype) }
  {% end %}
{% end %}
