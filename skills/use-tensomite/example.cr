# Fits a circle to noisy points on its edge by gradient descent: the centre and
# radius are plain tensors, the error is the mean squared gap between each
# point's distance from the centre and the radius, and AdamW moves all three.
# It runs on the CPU in well under a second and prints the circle it finds.
#
# In a project that depends on the tensomite shard, the require below finds it
# in `lib/tensomite`. To run this file inside the tensomite repository, copy it
# to the repository root and change the require to "./src/tensomite".
#
#     crystal run --release example.cr
require "tensomite"

include Tensomite

# Returns *count* points on the circle of *centre* and *radius*, each moved by
# up to *noise* along both axes, as a flat [x, y, x, y, ...] array.
def noisy_circle(centre : {Float64, Float64}, radius : Float64, count : Int32, noise : Float64, rng : Random) : Array(Float32)
  (0...count).flat_map do |i|
    angle = 2 * Math::PI * i / count
    [centre[0] + radius * Math.cos(angle) + rng.rand(-noise..noise),
     centre[1] + radius * Math.sin(angle) + rng.rand(-noise..noise)].map(&.to_f32)
  end
end

device = CPU.default
count = 200
points = Tensor.from(noisy_circle({1.5, -0.5}, 2.0, count, 0.05, Random.new(1)), [count, 2], device)

centre = Tensor.from([0f32, 0f32], [1, 2], device)
radius = Tensor.from([1f32], [1], device)
optimizer = AdamW.new(lr: 0.05, weight_decay: 0.0)

300.times do |step|
  offsets = points - centre                   # [count, 2], centre broadcast over rows
  distances = (offsets * offsets).sum(1).sqrt # [count]
  gaps = distances - radius
  loss = (gaps * gaps).mean
  grads = Tensomite.grad(loss, [centre, radius]) # before reading the loss
  centre, radius = optimizer.step([centre, radius], grads)
  puts "step #{step}: loss #{loss.to_a(Float32).first.round(5)}" if step % 50 == 0
  GC.collect
end

found = centre.to_a(Float32).map(&.round(3))
puts "centre (#{found[0]}, #{found[1]}), radius #{radius.to_a(Float32).first.round(3)}"
puts "expected about (1.5, -0.5), radius 2.0"
