# Tensors, automatic gradients and the host devices, without the neural-network
# layers, optimisers, model files and models that `require "tensomite"` adds:
#
# ```
# require "tensomite/core"
#
# x = Tensomite::Tensor.from([1_f32, 2_f32, 3_f32], [3])
# Tensomite.grad((x * x).sum, [x]).first.to_a(Float32) # => [2.0, 4.0, 6.0]
# ```
require "./errors"
require "./dtype"
require "./bf16"
require "./f16"
require "./quant"
require "./memory"
require "./view"
require "./device"
require "./buffer_pool"
require "./maths"
require "./scope"
require "./node"
require "./tensor"
require "./tensor/*"
require "./attention_block"
require "./scheduler"
require "./autograd"
require "./diagram"
require "./kernel"
require "./kernels"
require "./mapped_file"
require "./devices/host"
require "./devices/band_kernel"
require "./devices/cpu"
require "./devices/sim_discrete"
require "./profile_report"

module Tensomite
  # :nodoc:
  VERSION = {{ `shards version #{__DIR__}`.chomp.stringify }}
end
