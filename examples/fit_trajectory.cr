# Recovers a ball's drag coefficient and launch speed from noisy sightings of
# six throws, by gradient descent through a simulation of their flight. Each
# iteration simulates every throw step by step as tensors, compares the
# simulated positions with the sightings, and lets autograd carry the error back
# through every step to the two unknowns.
#
#     crystal run --release examples/fit_trajectory.cr
require "../src/tensomite"

include Tensomite

GRAVITY = 9.81
STEP    = 0.02 # seconds
STEPS   =  120
ANGLES  = [20, 30, 40, 50, 60, 70].map { |degrees| degrees * Math::PI / 180 }

# Returns sightings of each throw at every step, [STEPS, throws, 2], simulated in
# Float64 with drag *drag* and launch speed *speed*, each position moved by up
# to *noise* metres.
def sightings(drag : Float64, speed : Float64, noise : Float64, rng : Random) : Tensor
  states = ANGLES.map { |angle| {0.0, 0.0, speed * Math.cos(angle), speed * Math.sin(angle)} }
  values = [] of Float32
  STEPS.times do
    states = states.map do |(x, y, vx, vy)|
      pull = drag * Math.sqrt(vx * vx + vy * vy)
      vx, vy = vx - STEP * pull * vx, vy - STEP * (GRAVITY + pull * vy)
      {x + STEP * vx, y + STEP * vy, vx, vy}
    end
    states.each { |(x, y, _, _)| values << (x + rng.rand(-noise..noise)).to_f32 << (y + rng.rand(-noise..noise)).to_f32 }
  end
  Tensor.from(values, [STEPS, ANGLES.size, 2])
end

# Returns the simulated positions of every throw at every step, [STEPS, throws, 2],
# lazily, for drag `exp(log_drag)` and launch speed `10 · tens` ([1] each). The
# unknowns are scaled to change by similar amounts, as AdamW's steps are alike.
def simulate(log_drag : Tensor, tens : Tensor) : Tensor
  drag = log_drag.exp
  speed = tens * 10
  directions = Tensor.from(ANGLES.flat_map { |angle| [Math.cos(angle), Math.sin(angle)].map(&.to_f32) }, [ANGLES.size, 2])
  gravity = Tensor.from([0f32, -GRAVITY.to_f32], [1, 2])
  position = Tensor.zeros([ANGLES.size, 2])
  velocity = directions * speed
  positions = Array.new(STEPS) do
    pull = (velocity * velocity).sum(1, keepdims: true).sqrt * drag
    velocity = velocity + (gravity - pull * velocity) * STEP
    position = position + velocity * STEP
  end
  Tensor.stack(positions, 0)
end

seen = sightings(drag: 0.03, speed: 22.0, noise: 0.25, rng: Random.new(1))

log_drag = Tensor.from([Math.log(0.005).to_f32], [1])
tens = Tensor.from([1.5f32], [1])
optimizer = AdamW.new(lr: 0.05, weight_decay: 0.0)

201.times do |iteration|
  error = simulate(log_drag, tens) - seen
  loss = (error * error).mean
  grads = Tensomite.grad(loss, [log_drag, tens])
  log_drag, tens = optimizer.step([log_drag, tens], grads)
  if iteration % 50 == 0
    drag = Math.exp(log_drag.to_a(Float32).first)
    puts "iteration #{iteration}: loss #{loss.to_a(Float32).first.round(4)}, drag #{drag.round(4)}, speed #{(tens.to_a(Float32).first * 10).round(2)}"
  end
  GC.collect
end
puts "true: drag 0.03, speed 22.0"
puts "a perfect fit leaves the sightings' noise, a loss of 0.25² / 3 = #{(0.25**2 / 3).round(4)}"
