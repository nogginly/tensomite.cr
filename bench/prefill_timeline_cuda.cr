# Shows where the GPU waits during a prefill on CUDA: whether kernels run slower
# one after another than alone, or the GPU stands idle between them. Takes the
# arguments of bench/profile_decode_cuda.cr:
#
#     crystal run --release -Dcuda bench/prefill_timeline_cuda.cr -- PATH --prefill 512
#
# It prefills three times over: as normal, then with an event before and after
# each op but no waiting, then timing each op alone.
require "../src/tensomite"
require "../src/tensomite/cuda"
require "./profile_load"

include Tensomite

class Tensomite::CUDA
  # An op as the GPU ran it: its label, the events around it, and the seconds
  # since tracing began at which the host had queued it.
  record Span, label : String, start : Void*, stop : Void*, queued : Float64

  getter spans = [] of Span
  @tracing : Time::Instant? = nil

  # Traces the ops that run in the block, and returns the event it begins with.
  def trace(&) : Void*
    origin = context.event
    context.record(origin)
    @tracing = Time.instant
    yield
    @tracing = nil
    origin
  end

  private def launch_profiled(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
    return previous_def unless began = @tracing
    start, stop = context.event, context.event
    context.record(start)
    launched = launch(kernels, node, output)
    context.record(stop)
    spans << Span.new(ProfileReport.label(node, true), start, stop, (Time.instant - began).total_seconds) if launched
    launched
  end
end

IDLE_US = 20

def profile(model : M, cuda : CUDA, prefill : Int32) : Nil forall M
  runs = ProfileBench::PREFILLS
  vocab = model.config.vocab
  prompt = Array.new(prefill) { |i| (i * 37) % vocab }
  ProfileBench.run(model, prefill) { }
  wall = ProfileBench.run(model, prefill) { } / runs
  walls = [] of Float64
  tables = Array.new(runs) do
    cuda.spans.clear
    began = Time.instant
    origin = cuda.trace do
      model.forward_last(prompt, model.new_cache(prefill))
      cuda.sync
    end
    walls << (Time.instant - began).total_seconds
    cuda.spans.map { |span| {span.label, cuda.context.elapsed(origin, span.start), cuda.context.elapsed(origin, span.stop), span.queued} }
  end
  timed = CUDA::Profile.new(per_kernel: true, shapes: true)
  ProfileBench.run(model, prefill) { |measuring| cuda.profile = measuring ? timed : nil }

  puts "Per prefill of #{prefill} tokens (#{cuda.name}), ms:"
  puts
  puts "part|#{(1..runs).join('|') { |run| "run #{run}" }}"
  puts "----|#{(1..runs).join('|') { "--" }}"
  row = ->(name : String, values : Array(Float64)) { puts "#{name}|#{values.map { |value| "%.1f" % (value * 1e3) }.join('|')}" }
  row.call("wall, traced", walls)
  row.call("before the first op starts", tables.map(&.first[1]))
  row.call("ops running", tables.map(&.sum { |span| span[2] - span[1] }))
  row.call("idle between ops", tables.map { |table| table.each_cons_pair.sum { |a, b| b[1] - a[2] } })
  row.call("from the last op's end", tables.map_with_index { |table, i| walls[i] - table.last[2] })
  row.call("the host queues its last op at", tables.map(&.last[3]))
  alone = timed.kernels.values.sum(&.[1]) / runs
  puts
  puts "wall, not traced: %.1f; ops timed alone: %.1f" % {wall * 1e3, alone * 1e3}

  puts
  puts "Idle for more than #{IDLE_US} µs in the last run, by the op that follows:"
  puts
  puts "op|times|ms"
  puts "--|-----|--"
  waits = tables.last.each_cons_pair.map { |a, b| {b[0], b[1] - a[2]} }.select { |(_, idle)| idle * 1e6 > IDLE_US }.to_a
  waits.group_by(&.[0]).map { |label, list| {label, list.size, list.sum(&.[1])} }.sort_by! { |entry| -entry[2] }.first(10).each do |(label, count, idle)|
    puts "#{label}|#{count}|%.2f" % (idle * 1e3)
  end

  puts
  puts "op|times|alone, ms|in the last run, ms"
  puts "--|-----|---------|-------------------"
  running = Hash(String, Float64).new(0.0)
  tables.last.each { |span| running[span[0]] += span[2] - span[1] }
  timed.kernels.to_a.sort_by! { |(_, (_, seconds))| -seconds }.first(16).each do |(label, (count, seconds))|
    puts "#{label}|#{count // runs}|%.1f|%.1f" % {seconds / runs * 1e3, running[label] * 1e3}
  end
end

abort "no CUDA GPU" unless CUDA.available?
path, heads, prefill, quantize = ProfileBench.arguments
prefill || abort ProfileBench::USAGE
cuda = CUDA.default
ProfileBench.profile_model(path, heads, cuda, quantize, prefill)
