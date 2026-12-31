require "spec"
# `-Dcore` runs a spec against `tensomite/core` alone.
{% if flag?(:core) %}
  require "../src/tensomite/core"
{% else %}
  require "../src/tensomite"
{% end %}
require "../src/tensomite/blas"
{% if flag?(:darwin) && flag?(:aarch64) %}
  require "../src/tensomite/metal"
{% end %}
{% if flag?(:cuda) %}
  require "../src/tensomite/cuda"
{% end %}

include Tensomite

# Devices every op spec runs on; results must agree exactly.
DEVICES = [CPU.default, SimDiscrete.default, BLAS.default] of Device

# GPU devices present on this machine, compared with the CPU in `gpu_spec.cr`.
# Empty where there is none, such as on Linux or a hosted macOS runner. CUDA
# joins when built with `-Dcuda`.
GPUS = {% if flag?(:darwin) && flag?(:aarch64) %}
         Metal.available? ? [Metal.default] of Device : [] of Device
       {% elsif flag?(:cuda) %}
         CUDA.available? ? [CUDA.default] of Device : [] of Device
       {% else %}
         [] of Device
       {% end %}

def f32(*values : Number) : Array(Float32)
  values.map(&.to_f32).to_a
end

def tensor(device : Device, shape : Array(Int32), data : Array(T)) : Tensor forall T
  Tensor.from(data, shape, device)
end

# Checks *actual* against *expected* element by element, within *tolerance*.
def expect_close(actual : Array(Float32), expected : Array(Float32), tolerance = 1e-6) : Nil
  actual.size.should eq expected.size
  actual.zip(expected) { |a, e| a.should be_close(e, tolerance) }
end

# Returns *n* values in [-1, 1) from a fixed seed.
def random_values(n : Int32, seed : Int32) : Array(Float32)
  rng = Random.new(seed)
  Array.new(n) { rng.rand(-1.0..1.0).to_f32 }
end

# Returns a copy of *data* with element *j* of input *i* moved by *delta*.
def nudge(data : Array(Array(Float32)), i : Int32, j : Int32, delta : Float64) : Array(Array(Float32))
  data.map(&.dup).tap { |copy| copy[i][j] += delta }
end

# Checks the gradients `Tensomite.grad` gives for `f(inputs)` against central
# finite differences, on every device.
#
# The loss is the sum of `f`'s output times fixed random weights, so that every
# output element contributes differently. *shapes* gives the input shapes; inputs
# are random unless *data* supplies them.
def check_gradients(shapes : Array(Array(Int32)), data : Array(Array(Float32))? = nil,
                    eps = 1e-2, tolerance = 2e-3, &f : Array(Tensor) -> Tensor) : Nil
  data ||= shapes.map_with_index { |shape, i| random_values(shape.product(1), 7 + i) }
  DEVICES.each do |device|
    loss_of = ->(xs : Array(Array(Float32))) do
      inputs = xs.zip(shapes).map { |(x, shape)| Tensor.from(x, shape, device) }
      output = f.call(inputs)
      weights = Tensor.from(random_values(output.size, 99), output.shape, device)
      {inputs, (output * weights).sum}
    end
    inputs, loss = loss_of.call(data)
    analytic = Tensomite.grad(loss, inputs).map(&.to_a(Float32))
    data.each_with_index do |x, i|
      x.size.times do |j|
        up = nudge(data, i, j, eps)
        down = nudge(data, i, j, -eps)
        numeric = (loss_of.call(up)[1].to_a(Float32)[0] - loss_of.call(down)[1].to_a(Float32)[0]) / (2 * eps)
        analytic[i][j].should be_close(numeric, tolerance * (1 + numeric.abs))
      end
    end
  end
end

# Kernels used only by the specs, so that every spec file sees them.
require "./support/kernels"

# Returns queries, keys and values `[batch, heads, length, width]` as
# `CausalSelfAttention` makes them: thirds of one `[batch * length, 3 *
# heads * width]` array, each split into heads, so strided.
def band_qkv(device : Device, batch : Int32, heads : Int32, length : Int32, width : Int32, seed : Int32) : Array(Tensor)
  joined = Tensor.from(random_values(batch * length * 3 * heads * width, seed), [batch * length, 3 * heads * width], device)
  (0..2).map do |part|
    joined.slice(1, part * heads * width, (part + 1) * heads * width)
      .reshape([batch, length, heads, width]).permute([0, 2, 1, 3])
  end
end

# Returns the outputs and the gradients of q, k and v, as flat arrays, of
# attention under *band*, in *form* when *causal* and as the composite with
# the band's mask otherwise, for a loss of the output times fixed weights.
def band_results(q : Tensor, k : Tensor, v : Tensor, causal : Bool, window : Int32? = nil, group : Int32 = 1,
                 form : AttentionForm = AttentionForm::Band) : Array(Array(Float32))
  scale = 1 / Math.sqrt(q.shape[-1])
  output = if causal
             Tensor.attention(q, k, v, scale: scale, causal: true, window: window, group: group, form: form)
           else
             length = q.shape[-2] // group
             mask = Tensor.causal_mask(length, k.shape[-2], q.device, window: window)
             mask = mask.expand([group, length, k.shape[-2]]).reshape([group * length, k.shape[-2]]) if group > 1
             Tensor.attention(q, k, v, scale: scale, mask: mask)
           end
  weights = Tensor.from(random_values(output.size, 99), output.shape, q.device)
  grads = Tensomite.grad((output * weights).sum, [q, k, v])
  [output.to_a(Float32)] + grads.map(&.to_a(Float32))
end

# Checks that each of *actual* is within *tolerance* of the largest magnitude
# in its counterpart in *expected*, element by element.
def within_rounding(actual : Array(Array(Float32)), expected : Array(Array(Float32)), tolerance = 1e-5) : Nil
  actual.size.should eq expected.size
  actual.zip(expected) do |got, want|
    got.size.should eq want.size
    bound = tolerance * want.max_of(&.abs)
    got.zip(want) { |a, e| (a - e).abs.should be <= bound }
  end
end

# Returns the cross-entropy of *logits* against *ids* as the composite
# `-log_softmax.pick` computes it, with *reduction*, as `Tensor#cross_entropy`
# reduced it before the fused op.
def composite_cross_entropy(logits : Tensor, ids : Tensor, reduction : Reduction, ignore : Int32?) : Tensor
  picked = logits.log_softmax.pick(ids, ignore)
  return -picked if reduction.none?
  return -picked.sum if reduction.sum?
  return -picked.mean unless ignore
  -(picked.sum / Tensor.scalar(1, logits.dtype, logits.device).expand(logits.shape).pick(ids, ignore).sum)
end

# Returns, for each case of cross-entropy on *device* (each reduction, ignored
# rows, weighted rows, transposed and long rows), the loss and the logits'
# gradient from `Tensor#cross_entropy` and from the composite, flattened.
def cross_entropy_cases(device : Device) : Array({Array(Float32), Array(Float32)})
  results = [] of {Array(Float32), Array(Float32)}
  [{7, 50, false}, {5, 700, false}, {6, 40, true}, {3, 5000, false}].each_with_index do |(rows, classes, transposed), seed|
    values = random_values(rows * classes, 10 + seed).map { |x| x * 8 }
    logits = transposed ? Tensor.from(values, [classes, rows], device).transpose : Tensor.from(values, [rows, classes], device)
    ids = Array.new(rows) { |i| (i * 37 + seed) % classes }
    with_ignored = ids.map_with_index { |id, i| i % 3 == 1 ? -1 : id }
    weights = Tensor.from(random_values(rows, 20 + seed), [rows], device)
    [{ids, nil}, {with_ignored, -1}].each do |(targets, ignore)|
      t = Tensor.from(targets, [rows], device)
      [Reduction::Mean, Reduction::Sum, Reduction::None].each do |reduction|
        pair = [logits.cross_entropy(t, reduction, ignore), composite_cross_entropy(logits, t, reduction, ignore)].map do |loss|
          scalar = reduction.none? ? (loss * weights).sum : loss
          grad = Tensomite.grad(scalar, [logits]).first
          loss.to_a(Float32) + grad.to_a(Float32)
        end
        results << {pair[0], pair[1]}
      end
    end
  end
  results
end

# Returns *count* `Q4_K` blocks of random bytes, their two scales such
# that every value is in (-1, 1).
def random_q4_k(count : Int32, seed : Int32) : Memory
  rng = Random.new(seed)
  size = DType::Q4_K.block_bytes
  Memory.allocate(DType::Q4_K.bytes_for(count * DType::Q4_K.block_values)).tap do |blocks|
    blocks.size.times { |i| blocks.pointer[i] = rng.rand(UInt8) }
    count.times do |block|
      2.times do |i|
        bits = F16.new(rng.rand(1e-4..1e-3).to_f32).bits
        blocks.pointer[block * size + 2 * i] = (bits & 0xff).to_u8
        blocks.pointer[block * size + 2 * i + 1] = (bits >> 8).to_u8
      end
    end
  end
end
