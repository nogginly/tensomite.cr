# Shows where the GPU waits during a prefill on CUDA: whether kernels run slower
# one after another than alone, or the GPU stands idle between them. Takes the
# arguments of bench/profile_decode_cuda.cr:
#
#     crystal run --release -Dcuda bench/prefill_timeline_cuda.cr -- PATH --prefill 512
#
# Prefills take turns in three modes, for what the events themselves change:
# without any; with one at the start, and around the first op and the last; and
# around every op. Then each op is timed alone.
require "../src/tensomite"
require "../src/tensomite/cuda"
require "./profile_load"

include Tensomite

enum Events
  None
  Ends
  Every
end

class Tensomite::CUDA
  # An op as the GPU ran it: its label and the events around it.
  record Span, label : String, start : Void*, stop : Void*

  getter spans = [] of Span
  # The ops launched since tracing began, and the seconds until the last was queued.
  getter traced = 0
  getter queued = 0.0
  @tracing : {Time::Instant, Events, Int32}? = nil

  # Traces the ops that run in the block, of which there are *count*, and returns
  # the event it begins with, if any.
  def trace(events : Events, count : Int32, &) : Void*?
    spans.clear
    @traced = 0
    origin = context.event unless events.none?
    origin.try { |event| context.record(event) }
    @tracing = {Time.instant, events, count}
    yield
    @tracing = nil
    origin
  end

  private def launch_profiled(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
    return previous_def unless tracing = @tracing
    began, events, count = tracing
    marked = events.every? || (events.ends? && {0, count - 1}.includes?(@traced))
    start = marked ? context.event : Pointer(Void).null
    context.record(start) if marked
    launched = launch(kernels, node, output)
    if marked
      stop = context.event
      context.record(stop)
      spans << Span.new(ProfileReport.label(node, true), start, stop)
    end
    @traced += 1
    @queued = (Time.instant - began).total_seconds
    launched
  end
end

ROUNDS  =  7
IDLE_US = 20

# A prefill: its wall seconds, those until the host queued its last op, and the
# ops with events as {label, start, stop}, in seconds since it began.
record Run, wall : Float64, queued : Float64, ops : Array({String, Float64, Float64})

def median(values : Array(Float64)) : Float64
  values.sort[values.size // 2]
end

def profile(model : M, cuda : CUDA, prefill : Int32) : Nil forall M
  prompt = Array.new(prefill) { |i| (i * 37) % model.config.vocab }
  ProfileBench.run(model, prefill) { }
  count = 0
  prefilled = ->(events : Events) do
    began = Time.instant
    origin = cuda.trace(events, count) { model.forward_last(prompt, model.new_cache(prefill)) }
    wall = (Time.instant - began).total_seconds
    ops = [] of {String, Float64, Float64}
    if origin
      cuda.spans.each { |span| ops << {span.label, cuda.context.elapsed(origin, span.start), cuda.context.elapsed(origin, span.stop)} }
    end
    Run.new(wall, cuda.queued, ops)
  end
  prefilled.call(Events::None)
  count = cuda.traced
  runs = Events.values.to_h { |events| {events, [] of Run} }
  ROUNDS.times { Events.each { |events| runs[events] << prefilled.call(events) } }

  timed = CUDA::Profile.new(per_kernel: true, shapes: true)
  ProfileBench.run(model, prefill) { |measuring| cuda.profile = measuring ? timed : nil }
  alone = timed.kernels.values.sum(&.[1]) / ProfileBench::PREFILLS

  puts "Per prefill of #{prefill} tokens (#{cuda.name}), #{count} ops, ms, the median of #{ROUNDS}; ops timed alone: %.1f" % (alone * 1e3)
  puts
  puts "events|wall|last op queued at|first op starts at|first op's start to last op's end|walls in turn"
  puts "------|----|-----------------|------------------|--------------------------------|-------------"
  runs.each do |events, list|
    starts, spans = {->(run : Run) { run.ops.first[1] }, ->(run : Run) { run.ops.last[2] - run.ops.first[1] }}.map do |part|
      events.none? ? "" : "%.1f" % (median(list.map(&part)) * 1e3)
    end
    puts "#{events}|%.1f|%.1f|#{starts}|#{spans}|#{list.map { |run| "%.0f" % (run.wall * 1e3) }.join(", ")}" %
         {median(list.map(&.wall)) * 1e3, median(list.map(&.queued)) * 1e3}
  end

  last = runs[Events::Every].last.ops
  puts
  puts "Idle between ops in the last run: %.1f ms. Waits over #{IDLE_US} µs, by the op that follows:" % (last.each_cons_pair.sum { |a, b| b[1] - a[2] } * 1e3)
  puts
  puts "op|times|ms"
  puts "--|-----|--"
  waits = last.each_cons_pair.map { |a, b| {b[0], b[1] - a[2]} }.select { |(_, idle)| idle * 1e6 > IDLE_US }.to_a
  waits.group_by(&.[0]).map { |label, list| {label, list.size, list.sum(&.[1])} }.sort_by! { |entry| -entry[2] }.first(10).each do |(label, times, idle)|
    puts "#{label}|#{times}|%.2f" % (idle * 1e3)
  end

  puts
  puts "op|times|alone, ms|in the last run, ms"
  puts "--|-----|---------|-------------------"
  running = Hash(String, Float64).new(0.0)
  last.each { |(label, start, stop)| running[label] += stop - start }
  timed.kernels.to_a.sort_by! { |(_, (_, seconds))| -seconds }.first(16).each do |(label, (times, seconds))|
    puts "#{label}|#{times // ProfileBench::PREFILLS}|%.1f|%.1f" % {seconds / ProfileBench::PREFILLS * 1e3, running[label] * 1e3}
  end
end

abort "no CUDA GPU" unless CUDA.available?
path, heads, prefill, quantize = ProfileBench.arguments
prefill || abort ProfileBench::USAGE
cuda = CUDA.default
ProfileBench.profile_model(path, heads, cuda, quantize, prefill)
