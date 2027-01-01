require "./core"

{% unless flag?(:cuda) %}
  {% raise "tensomite/cuda needs -Dcuda, and the CUDA driver and NVRTC to link against" %}
{% end %}

require "./cuda/lib"

# Opt-in CUDA support: `require "tensomite/cuda"`, built with `-Dcuda`, links the
# NVIDIA driver (`libcuda`) and NVRTC (`libnvrtc`). If NVRTC is outside the
# linker's search path, give its directory in `LIBRARY_PATH`:
#
#     LIBRARY_PATH=/usr/local/cuda-13.1/targets/sbsa-linux/lib crystal build -Dcuda app.cr
module Tensomite
  # A buffer in a CUDA GPU's memory, with a host copy made when a host kernel
  # needs one.
  #
  # Device memory always holds the current data. The host copy is valid until
  # the device memory is written again: by an upload, or, once ops have CUDA
  # kernels, by a kernel.
  class CUDABuffer < HostBuffer
    # The device memory.
    getter pointer : LibCUDA::DevicePtr
    @copy : Memory? = nil
    @copy_valid = false
    # :nodoc:
    property? writing = false

    def initialize(device : CUDA, @pointer : LibCUDA::DevicePtr, bytesize : Int)
      super(device, bytesize, Memory.empty)
    end

    # Returns the host copy, current: downloaded when the device memory has
    # changed since, except while a host kernel writes this buffer.
    def memory : Memory
      copy = @copy ||= cuda.host_memory(bytesize)
      unless @copy_valid || writing?
        cuda.context.download(pointer, copy) unless bytesize == 0
        @copy_valid = true
      end
      copy
    end

    # Returns the host copy if it is current, otherwise `nil`.
    def current_copy : Memory?
      @copy if @copy_valid
    end

    # Notes that the device memory was written, so the host copy is stale.
    def device_written : Nil
      @copy_valid = false
    end

    # Uploads the host copy, which a host kernel has just written.
    def host_written : Nil
      copy = @copy || raise DeviceError.new("no host copy to upload")
      cuda.context.upload(pointer, copy) unless bytesize == 0
      @copy_valid = true
    end

    # Gives the host copy to the device's host pool and the device memory to the
    # device, which reuses or frees it.
    protected def give_back : Nil
      @copy.try { |copy| cuda.recycle(copy) }
      cuda.retire(pointer, bytesize)
    end

    private def cuda : CUDA
      device.as(CUDA)
    end
  end

  # An NVIDIA GPU through CUDA's driver API, with kernels compiled from CUDA C++
  # by NVRTC when they are first needed.
  #
  # Memory is the GPU's own: `#map` returns `nil`, and data moves through
  # `#upload` and `#download`, even on a GPU that shares memory with the CPU,
  # so one code path serves both (Decision AS).
  #
  # Ops with a CUDA kernel (`cuda/kernels.cu`, and `Tensomite.kernel` macros)
  # run on the GPU, queued in order on the default stream; copies to and from
  # the host wait for the kernels before them. Every other op runs the host
  # kernel: its sources are downloaded to host copies, and its output is
  # computed there and uploaded. Arithmetic, comparisons and reductions of up to
  # one chunk give the host's bits; `exp`, `log` and `tanh` may differ in the
  # last bits, and so may longer sums and `MatMul`, which add in fixed chunks
  # (Decisions K, S and X), as on Metal.
  #
  # Work may be issued from any thread: Crystal moves a fiber between threads,
  # as after a file write, and each call makes the device's context current on
  # the calling thread when it was last used on another.
  class CUDA < HostDevice
    private PRELUDE        = {{ read_file("#{__DIR__}/cuda/prelude.cu") }}
    private BLOCKS         = PRELUDE + {{ read_file("#{__DIR__}/cuda/blocks.cu") }}
    private SOURCE         = BLOCKS + {{ read_file("#{__DIR__}/cuda/kernels.cu") }}
    private UNITS_SOURCE   = BLOCKS + {{ read_file("#{__DIR__}/cuda/matrix_units.cu") }}
    private MAX_DIMS       =   8
    private REDUCE_THREADS = 256
    private REDUCE_CHUNK   =  16
    private SPAN_CHUNKS    = 256
    private NORM_THREADS   = 512
    # Threads in each block of fused attention, and of ragged attention, one
    # block per query row.
    private ATTENTION_THREADS = 512
    private RAGGED_THREADS    = 128
    private BLOCK             = 256
    # Warps in each block of a quantised matmul on lanes.
    private BLOCK_WARPS = 4
    # Outputs on each side of a tile of a quantised matmul, as
    # `cuda/kernels.cu` defines them.
    private BLOCK_TILE = 64
    # The rows of a tile on the tensor cores, whose columns are `BLOCK_TILE`.
    private BLOCK_UNIT_ROWS = 128
    # The fewest rows that `Auto` gives the tensor cores: more than one tile of
    # `BLOCK_TILE`, whose time is much the same for any rows up to that.
    private BLOCK_UNIT_LEAST_ROWS = BLOCK_TILE + 1
    # The fewest rows and outputs of a quantised matmul that `Auto` gives tiles.
    # A tile takes as long for a few of its outputs as for all, and a small
    # product leaves the GPU idle either way, so its outputs decide.
    private BLOCK_TILED_ROWS    =      4
    private BLOCK_TILED_OUTPUTS = 24_576
    private COLS                =     32
    private SLICES              =      8
    private TILE_PATCH          =      4
    private DECODE_COLS         =    128
    private DECODE_ROWS         =     16
    private CHUNK               =     64
    # Query rows a block of band attention takes, keys a tile holds, and the
    # widest head, as `cuda/kernels.cu` defines them.
    private BAND_ROWS    =  32
    private BAND_KEYS    =  16
    private BAND_WIDTH   = 128
    private BAND_THREADS = 256
    private BAND_KERNELS = {Op::BandStats => "band_stats_f32", Op::BandAttention => "band_attention_f32",
                            Op::BandRowGrad => "band_row_grad_f32", Op::BandQueryGrad => "band_query_grad_f32",
                            Op::BandKeyValueGrad => "band_key_value_grad_f32", Op::FlashAttention => "flash_attention_f32"}

    # How `MatMul` divides its work; the kernels are Metal's (see `Metal::MatMulMode`).
    enum MatMulMode
      # One thread per output, adding over `k` in index order: bit-identical to the host.
      Serial
      # Several threads per output, each summing fixed chunks of `k`, combined in
      # chunk order: deterministic and shape-invariant.
      Split
      # Blocks of outputs per thread block, with tiles of both operands in shared
      # memory (`#matmul_tile`): bit-identical to `Split`.
      Tiled
      # Two kernels: blocks of columns per chunk of `k` writing each chunk's sum,
      # then a thread per output adding them in chunk order. Bit-identical to
      # `Split`, with many more blocks when there are few rows.
      TwoPass
      # Two kernels: 64 x 64 blocks of outputs per block and run of chunks of
      # `k`, writing each chunk's sum, then a thread per output adding them in
      # chunk order. Bit-identical to `Split`, with many more blocks when there
      # are few blocks of outputs and a long `k`.
      TiledTwoPass
      # `Tiled` for products of at least `TILED_ROWS` rows, or `TiledTwoPass`
      # when they have fewer than `TWO_PASS_BLOCKS` blocks of outputs and at
      # least `TWO_PASS_CHUNKS` chunks of `k`. Below that, as in decoding one
      # token, `Split` when b's columns are contiguous in memory and `TwoPass`
      # when they are not, as in a transposed b. Bit-identical to all four. The
      # default.
      Auto
    end

    # The outputs a block of the tiled matmul computes, rows by columns.
    enum MatMulTile
      T32x32
      T64x64
      T32x64

      # Returns the block's rows and columns.
      def block : {Int32, Int32}
        case self
        in .t32x32? then {32, 32}
        in .t64x64? then {64, 64}
        in .t32x64? then {32, 64}
        end
      end

      protected def kernel(kind : String = "f32") : String
        rows, cols = block
        "matmul_tiled_#{rows}x#{cols}_#{kind}"
      end
    end

    # The fewest rows for which `MatMulMode::Auto` uses the tiled matmul.
    TILED_ROWS = 16

    # `MatMulMode::Auto` uses `TiledTwoPass` for a product of fewer blocks of
    # 64 x 64 outputs than this, with at least `TWO_PASS_CHUNKS` chunks of 64
    # along `k`.
    TWO_PASS_BLOCKS = 64
    TWO_PASS_CHUNKS =  4

    # `TiledTwoPass` gives each block enough chunks of `k` for about this many
    # blocks in all.
    private TWO_PASS_GROUPS = 256

    private BINARY = {
      Op::Add => "add", Op::Sub => "sub", Op::Mul => "mul", Op::Div => "div",
      Op::Maximum => "maximum", Op::GreaterEqual => "greater_equal",
    }
    private UNARY = {
      Op::Exp => "exp", Op::Log => "log", Op::Tanh => "tanh", Op::Sqrt => "sqrt", Op::Copy => "copy",
    }

    # A view as the kernels' `View` struct: ndim, offset, shape and strides of
    # `MAX_DIMS` each, and whether it is dense.
    alias ViewArgs = StaticArray(Int32, 19)

    # The kernels' `Inverse` struct; see `#inverse_args`.
    alias InverseArgs = StaticArray(Int32, 42)

    # Raised when NVRTC rejects a kernel's source; the message holds its log.
    class CompileError < DeviceError; end

    # A GPU, as the driver describes it.
    record GPU, ordinal : Int32, name : String, memory : UInt64,
      compute_capability : {Int32, Int32}, multiprocessors : Int32, integrated : Bool do
      # The compute capability as one number, such as 75 for 7.5.
      def arch : Int32
        compute_capability[0] * 10 + compute_capability[1]
      end
    end

    @@initialised : Bool? = nil

    # Returns the device on the first GPU; raises `DeviceError` if there is none.
    class_getter default : CUDA { CUDA.new(CUDA.gpus.first? || raise DeviceError.new("no CUDA GPU")) }

    getter gpu : GPU
    getter context : Context

    # Freed device memory kept for reuse; see `BufferPool`. Holds up to a quarter
    # of the GPU's memory, and at least 1 GiB. (`#pool`, inherited, holds host
    # copies.)
    getter buffer_pool : BufferPool(LibCUDA::DevicePtr)

    # Returns the number of uploads since creation.
    getter uploads = 0

    @device_bytes = Atomic(Int64).new(0)

    # Returns the bytes of device memory allocated from the driver and not yet
    # freed: in live buffers and in `#buffer_pool`.
    def device_bytes : Int64
      @device_bytes.get
    end

    # Returns the number of downloads since creation.
    getter downloads = 0

    # Returns how many ops have run on the GPU and on the host since creation.
    getter gpu_ops = 0
    getter host_ops = 0

    # How `MatMul` divides its work; see `MatMulMode`.
    property matmul_mode = MatMulMode::Auto

    # Decoding products read a transposed weight in two passes about as fast as
    # a contiguous one, and SmolLM2 decodes slightly faster so; see
    # `Device#prefers_transposed_weights?`.
    def prefers_transposed_weights? : Bool
      true
    end

    # How a quantised matmul divides its work; see `BlockMatMulMode`.
    property block_mode = BlockMatMulMode.from_env

    # Returns true when the GPU's tensor cores multiply rows of 32 bytes, which
    # quantised products of many rows then use: from compute capability 8.0.
    def tensor_cores? : Bool
      gpu.compute_capability[0] >= 8
    end

    # Fused attention runs in one kernel per op (see `Tensor.attention`).
    def fuses_attention? : Bool
      true
    end

    # Band attention's kernels add in the orders of the chunked matmul and the
    # softmax, so they have the composite's bits unless `#matmul_mode` is
    # `Serial`, for heads up to `BAND_WIDTH` wide.
    def fuses_band_attention?(width : Int32, value_width : Int32) : Bool
      !matmul_mode.serial? && width <= BAND_WIDTH && value_width <= BAND_WIDTH
    end

    # Flash attention keeps no other op's bits, so every matmul mode runs it,
    # for heads up to `BAND_WIDTH` wide.
    def fuses_flash_attention?(width : Int32, value_width : Int32) : Bool
      width <= BAND_WIDTH && value_width <= BAND_WIDTH
    end

    # The block size of the tiled matmul; see `MatMulTile`.
    property matmul_tile = MatMulTile::T64x64

    # Kernels defined with `Tensomite.kernel`, each compiled on first use, by name.
    @macro_kernels = {} of String => Kernels
    @unit_kernels = {} of DType => Kernels

    # Where a `CUDA` device's time goes, collected while `CUDA#profile` is set.
    #
    # ```
    # cuda.profile = CUDA::Profile.new
    # model.forward(ids, cache)
    # cuda.profile.try(&.launch) # => seconds spent launching kernels
    # ```
    class Profile
      # True when every op is timed on the GPU on its own, between two events,
      # waiting for it to finish. That gives GPU time per op, but serialises the
      # host and the GPU, so the wall time grows.
      getter? per_kernel : Bool

      # Count and GPU seconds per op; filled only when `#per_kernel?`.
      getter kernels = Hash(String, {Int32, Float64}).new({0, 0.0})

      # Count and wall seconds per op run on the host.
      getter host_ops = Hash(String, {Int32, Float64}).new({0, 0.0})

      # Seconds spent preparing and queuing kernels, allocating buffers, copying
      # to and from the host, and waiting for the GPU at `sync`.
      property launch = 0.0
      property alloc = 0.0
      property transfer = 0.0
      property wait = 0.0

      # Kernel launches, uploads and downloads.
      property launches = 0
      property uploads = 0
      property downloads = 0

      # Buffers allocated, those the pool could not serve, and device memory
      # freed because the pool was full.
      property allocations = 0
      property pool_misses = 0
      property frees = 0

      # True when `#kernels` keys each op by its shapes as well as its name: a
      # matmul's two sources, `MatMul [64,768]·[768,2304]`, and any other op's
      # output. Takes effect only with `#per_kernel?`.
      getter? shapes : Bool

      def initialize(@per_kernel = false, @shapes = false)
      end

      protected def add_kernel(name : String, seconds : Float64) : Nil
        count, total = kernels[name]
        kernels[name] = {count + 1, total + seconds}
      end

      protected def add_host_op(name : String, seconds : Float64) : Nil
        count, total = host_ops[name]
        host_ops[name] = {count + 1, total + seconds}
      end
    end

    # The profile being collected, or `nil` (the default) for none.
    property profile : Profile? = nil

    @events : {Void*, Void*}? = nil

    @retired = RetiredList(LibCUDA::DevicePtr).new
    @scratch : CUDABuffer? = nil
    @kernels : Kernels? = nil
    @kernels_loaded = false
    @errors : LibCUDA::DevicePtr? = nil
    @errors_pending = false

    def initialize(@gpu : GPU)
      @context = Context.new(gpu)
      @buffer_pool = BufferPool(LibCUDA::DevicePtr).new(Math.max(1_i64 << 30, (gpu.memory // 4).to_i64))
    end

    # Returns the hand-written kernels, compiled and loaded on first use, or
    # `nil` when the GPU cannot load them, as the host stub cannot.
    def kernels : Kernels?
      unless @kernels_loaded
        @kernels_loaded = true
        @kernels = context.load?(CUDA.compile(SOURCE, CUDA.target_arch(gpu), "kernels.cu"))
      end
      @kernels
    end

    # The GPU's name, such as `NVIDIA GB10`.
    def name : String
      gpu.name
    end

    # Returns a buffer of *bytesize* bytes of device memory, from the pool when
    # one is free.
    def alloc(bytesize : Int) : Buffer
      bytesize = bytesize.to_i64
      start = Time.instant
      recycle_retired
      pooled = buffer_pool.take(bytesize)
      pointer = pooled || begin
        @device_bytes.add(Math.max(bytesize, 4).to_i64)
        context.alloc(Math.max(bytesize, 4))
      end
      @profile.try do |profile|
        profile.alloc += (Time.instant - start).total_seconds
        profile.allocations += 1
        profile.pool_misses += 1 unless pooled
      end
      CUDABuffer.new(self, pointer, bytesize)
    end

    def map(buffer : Buffer) : Memory?
      cuda(buffer)
      nil
    end

    def upload(buffer : Buffer, data : Memory) : Nil
      target = cuda(buffer)
      @uploads += 1
      start = Time.instant
      context.upload(target.pointer, data) unless data.empty?
      @profile.try do |profile|
        profile.uploads += 1
        profile.transfer += (Time.instant - start).total_seconds
      end
      target.device_written
    end

    def download(buffer : Buffer, data : Memory) : Nil
      source = cuda(buffer)
      @downloads += 1
      start = Time.instant
      if copy = source.current_copy
        copy[0, data.size].copy_to(data)
      elsif !data.empty?
        context.download(source.pointer, data)
      end
      @profile.try do |profile|
        profile.downloads += 1
        profile.transfer += (Time.instant - start).total_seconds
      end
    end

    # Copies *memory* to a new buffer in device memory; a file mapping cannot be
    # shared with the GPU. Its pages are read first (see `MappedFile#touch`).
    def adopt(memory : Memory, owner : MappedFile) : Buffer
      alloc(memory.size).tap { |buffer| upload(buffer, owner.touch(memory)) }
    end

    # Queues the CUDA kernel for *node*, or, for an op without one, runs the
    # host kernel on host copies of its sources and uploads its output.
    def execute(node : Node, output : Buffer) : Nil
      target = cuda(output)
      if (kernels = self.kernels) && launch_profiled(kernels, node, target)
        target.device_written
        @gpu_ops += 1
        return
      end
      start = Time.instant
      # A write keeps the rest of its target, so the host copy must be current
      # before the host kernel writes into it.
      target.memory if node.op.try(&.in_place?)
      target.writing = true
      begin
        super
      ensure
        target.writing = false
      end
      target.host_written
      @host_ops += 1
      @profile.try(&.add_host_op("#{node.op} #{node.dtype}", (Time.instant - start).total_seconds))
    end

    # Waits for the GPU, reuses or frees memory given back meanwhile, and raises
    # `ExecutionError` if a kernel found an index out of range.
    def sync : Nil
      start = Time.instant
      begin
        context.synchronize
        recycle_retired
        check_errors
      ensure
        @profile.try { |profile| profile.wait += (Time.instant - start).total_seconds }
      end
    end

    # :nodoc:
    def host_memory(bytesize : Index) : Memory
      pool.take(bytesize) || Memory.allocate(bytesize)
    end

    # Takes back the device memory of a collected buffer. Finalizers run on any
    # thread and must never wait, so when the list is busy or full (see
    # `RetiredList`) the memory is freed at once instead, which needs this
    # context current on that thread.
    protected def retire(pointer : LibCUDA::DevicePtr, bytesize : Index) : Nil
      return if @retired.push(pointer, bytesize)
      context.free_from_any_thread(pointer)
      @device_bytes.sub(Math.max(bytesize, 4).to_i64)
      @profile.try { |profile| profile.frees += 1 }
    end

    # Moves retired device memory into the pool, freeing what it cannot hold.
    private def recycle_retired : Nil
      @retired.drain do |pointer, bytesize|
        free(pointer, bytesize) unless buffer_pool.give(pointer, bytesize) { |dropped, size| free(dropped, size) }
      end
    end

    private def free(pointer : LibCUDA::DevicePtr, bytesize : Index) : Nil
      context.free(pointer)
      @device_bytes.sub(Math.max(bytesize, 4).to_i64)
      @profile.try { |profile| profile.frees += 1 }
    end

    private def cuda(buffer : Buffer) : CUDABuffer
      own(buffer).as?(CUDABuffer) || raise DeviceError.new("buffer is not a CUDA buffer")
    end

    # Launches *node* as `#launch` does, recording the time it takes with a
    # profile, and, with a per-kernel profile, timing it on the GPU between two
    # events and waiting for it.
    private def launch_profiled(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
      return launch(kernels, node, output) unless profile = @profile
      launches = context.launches
      events = @events ||= {context.event, context.event}
      context.record(events[0]) if profile.per_kernel?
      start = Time.instant
      launched = launch(kernels, node, output)
      profile.launch += (Time.instant - start).total_seconds
      profile.launches += context.launches - launches
      if launched && profile.per_kernel?
        context.record(events[1])
        profile.add_kernel(profile_label(node, profile), context.elapsed(events[0], events[1]))
      end
      launched
    end

    private def profile_label(node : Node, profile : Profile) : String
      ProfileReport.label(node, profile.shapes?)
    end

    # Queues the kernel for *node* and returns true, or returns false when it has
    # none: an op not yet ported, a dtype other than `F32`, a block-format source, a view of more than 8
    # dimensions, or a view `Unview` cannot invert.
    private def launch(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
      return launch_float16(kernels, node, output) if node.float16?
      return launch_blocks(kernels, node, output) if node.reads_blocks?
      return false unless node.gpu_eligible?(MAX_DIMS)
      launch_native(kernels, node, output)
    end

    # Queues the kernel of an `F32` node, or of a 16-bit node whose kernels read
    # and write its dtype (see `#native_float16?`), as `#launch` does.
    private def launch_native(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
      case node.op
      when Op::Sum, Op::Max                                                                                                then launch_reduce(kernels, node, output)
      when Op::Cat                                                                                                         then launch_cat(kernels, node, output)
      when Op::Write, Op::WriteRows                                                                                        then launch_write(kernels, node, output)
      when Op::Gather, Op::ScatterAdd, Op::Pick, Op::Place                                                                 then launch_rows(kernels, node, output)
      when Op::Unview                                                                                                      then return launch_unview(kernels, node, output)
      when Op::MatMul                                                                                                      then launch_matmul(kernels, node, output)
      when Op::Softmax, Op::SoftmaxGrad, Op::LogSoftmax, Op::LogSoftmaxGrad, Op::LayerNorm, Op::LayerNormGrad, Op::RMSNorm then launch_row_op(kernels, node, output)
      when Op::CrossEntropy, Op::CrossEntropyGrad                                                                          then launch_cross_entropy(kernels, node, output)
      when Op::Kernel, Op::Dropout, Op::Rope                                                                               then launch_pointwise(kernels, node, output)
      when Op::Attention, Op::RaggedAttention, Op::BandStats, Op::BandAttention, Op::BandRowGrad, Op::BandQueryGrad,
           Op::BandKeyValueGrad, Op::FlashAttention
        launch_attention(kernels, node, output)
      else return launch_elementwise(kernels, node, output)
      end
      true
    end

    # Queues the kernels of a node that makes or reads `BF16` or `F16` values
    # and returns true, or returns false when they have none. `Convert` has its
    # own kernels, and the ops that only move elements move their bits.
    # `MatMul` and the ops `#native_float16?` accepts read and write 16-bit
    # values in their kernels, which compute in `F32` as for `F32` operands and
    # round each result once. Every other op widens its 16-bit sources to `F32`
    # copies, runs its `F32` kernels, and rounds its result once, as the host
    # does.
    private def launch_float16(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
      return false unless node.srcs.all? { |src| src.ndim <= MAX_DIMS }
      return launch_native(kernels, node, output) if native_float16?(node)
      case node.op
      when Op::Convert
        src = node.srcs.first
        run(kernels["convert_#{kind(src.dtype)}_#{kind(node.dtype)}"], node.size, pointer(src), output.pointer, view_args(src.view), node.size.to_u32)
      when Op::Copy
        src = node.srcs.first
        run(kernels["copy_into_u16"], node.size, pointer(src), output.pointer, view_args(src.view), view_args(View.contiguous(node.shape)), node.size.to_u32)
      when Op::Cat       then launch_cat(kernels, node, output, "copy_into_u16")
      when Op::Write     then launch_write(kernels, node, output, "copy_into_u16")
      when Op::WriteRows then launch_write_rows(kernels, node, output, "write_rows_u16")
      when Op::Gather    then launch_rows(kernels, node, output, "gather_u16")
      when Op::MatMul    then launch_matmul(kernels, node, output)
      else                    return launch_widened(kernels, node, output)
      end
      true
    end

    # The ops whose kernels read and write 16-bit values when every float
    # source is in the node's dtype.
    private NATIVE_FLOAT16 = [Op::Add, Op::Sub, Op::Mul, Op::Div, Op::Maximum, Op::GreaterEqual, Op::Exp, Op::Log,
                              Op::Tanh, Op::Sqrt, Op::Softmax, Op::LogSoftmax, Op::LayerNorm, Op::RMSNorm, Op::Rope,
                              Op::Kernel, Op::Attention, Op::RaggedAttention]

    # Returns true when *node*, in `BF16` or `F16`, runs its own kernels on its
    # 16-bit sources: an op in `NATIVE_FLOAT16` other than band attention,
    # every float source in the node's dtype.
    private def native_float16?(node : Node) : Bool
      return false unless node.dtype.float16? && NATIVE_FLOAT16.includes?(node.op) && node.band.nil?
      node.srcs.all? { |src| src.dtype == node.dtype || (src.dtype.i32? && node.op == Op::RaggedAttention) }
    end

    # Any other op: its `F32` kernels on widened sources, into the output or an
    # `F32` copy rounded into it; false when the op has no kernel.
    private def launch_widened(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
      temps = [] of CUDABuffer
      srcs = node.srcs.map { |src| src.dtype.float16? ? widen(kernels, src, temps) : src }
      target = node.dtype.float16? ? temp(node.size, temps) : output
      launched = launch(kernels, node.with(srcs, node.dtype.float16? ? DType::F32 : node.dtype), target)
      narrow(kernels, target, output, node) if launched && node.dtype.float16?
      temps.each(&.release)
      launched
    end

    # Returns *src* read from an `F32` copy of its node's buffer, through the
    # same view; the copy is added to *temps*.
    private def widen(kernels : Kernels, src : Tensor, temps : Array(CUDABuffer)) : Tensor
      node = src.node
      wide = temp(node.size, temps)
      run(kernels["convert_#{kind(node.dtype)}_f32"], node.size, pointer(src), wide.pointer, view_args(View.contiguous(node.shape)), node.size.to_u32)
      Tensor.new(Node.new(wide, node.shape, DType::F32, self), src.view)
    end

    # Rounds *wide*, *node*'s result in `F32`, into *output* in *node*'s dtype.
    private def narrow(kernels : Kernels, wide : CUDABuffer, output : CUDABuffer, node : Node) : Nil
      run(kernels["convert_f32_#{kind(node.dtype)}"], node.size, wide.pointer, output.pointer, view_args(View.contiguous(node.shape)), node.size.to_u32)
    end

    # Returns device memory for *count* `F32` values, added to *temps*, which
    # are released once their kernels are queued: memory released goes back
    # to the pool only when the device next waits for the GPU.
    private def temp(count : Int32, temps : Array(CUDABuffer)) : CUDABuffer
      alloc(DType::F32.bytes_for(Math.max(count, 1))).as(CUDABuffer).tap { |buffer| temps << buffer }
    end

    # Returns the suffix of the kernels for *dtype*'s elements.
    private def kind(dtype : DType) : String
      dtype.to_s.downcase
    end

    # Fused attention: one block of `ATTENTION_THREADS` per query row of a
    # head, or band attention (`#launch_band`).
    private def launch_attention(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      return launch_ragged_attention(kernels, node, output) if node.op.try(&.ragged_attention?)
      return launch_band(kernels, node, output) if node.band
      q, k, v = node.srcs
      mask = node.srcs[3]?
      width = q.shape[-1]
      items = q.size // width
      return if items == 0
      scale = node.scale || raise Error.new("attention needs a scale")
      context.launch(kernels["attention_#{kind(node.dtype)}"], items, ATTENTION_THREADS, pointer(q), pointer(k), pointer(v),
        mask ? pointer(mask) : pointer(q), output.pointer, view_args(q.view), view_args(k.view), view_args(v.view),
        view_args((mask || q).view), q.shape[-2].to_u32, k.shape[-2].to_u32, width.to_u32, v.shape[-1].to_u32,
        scale, mask ? 1_u32 : 0_u32)
    end

    # Band attention: a block of `BAND_THREADS` per `BAND_ROWS` query rows of a
    # batch matrix, or per `BAND_KEYS` keys for the keys' and values'
    # gradients. Every kernel takes q, k, v, the stats, g and the rows' sums,
    # as many as the op has, the rest standing in as q.
    private def launch_band(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      op = node.op || raise Error.new("band attention needs an op")
      band = node.band || raise Error.new("band attention needs a band")
      scale = node.scale || raise Error.new("band attention needs a scale")
      srcs = Array.new(6) { |i| node.srcs[i]? || node.srcs[0] }
      q, k, v = srcs
      rows, positions = q.shape[-2], k.shape[-2]
      batches = q.shape[0...-2].product(1)
      return if batches * rows == 0
      blocks = batches * (op.band_key_value_grad? ? (positions + BAND_KEYS - 1) // BAND_KEYS : (rows + BAND_ROWS - 1) // BAND_ROWS)
      context.launch(kernels[BAND_KERNELS[op]], blocks, BAND_THREADS, *band_pointers(srcs), output.pointer,
        *band_views(srcs), rows.to_u32, positions.to_u32, q.shape[-1].to_u32, v.shape[-1].to_u32,
        band.length.to_u32, band.window || -1, scale)
    end

    private def band_pointers(srcs : Array(Tensor))
      {pointer(srcs[0]), pointer(srcs[1]), pointer(srcs[2]), pointer(srcs[3]), pointer(srcs[4]), pointer(srcs[5])}
    end

    private def band_views(srcs : Array(Tensor))
      {view_args(srcs[0].view), view_args(srcs[1].view), view_args(srcs[2].view), view_args(srcs[3].view),
       view_args(srcs[4].view), view_args(srcs[5].view)}
    end

    # Ragged attention: one block of `RAGGED_THREADS` per query of a head.
    private def launch_ragged_attention(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      q, k, v, table = node.srcs
      items = q.shape[0] * q.shape[1]
      return if items == 0
      scale = node.scale || raise Error.new("attention needs a scale")
      context.launch(kernels["attention_ragged_#{kind(node.dtype)}"], items, RAGGED_THREADS, pointer(q), pointer(k), pointer(v),
        pointer(table), output.pointer, view_args(q.view), view_args(k.view), view_args(v.view), view_args(table.view),
        q.shape[1].to_u32, k.shape[1].to_u32, k.shape[2].to_u32, q.shape[2].to_u32, v.shape[3].to_u32, scale)
    end

    # Kernels from `Tensomite.kernel`, dropout and rotary embeddings, each one
    # thread per element.
    private def launch_pointwise(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      case node.op
      when Op::Kernel  then launch_kernel(node, output)
      when Op::Dropout then launch_dropout(kernels, node, output)
      else
        x, cos, sin = node.srcs
        run(kernels["rope_#{kind(node.dtype)}"], node.size, pointer(x), pointer(cos), pointer(sin), output.pointer,
          view_args(x.view), view_args(cos.view), view_args(sin.view), node.shape.last.to_u32, node.size.to_u32)
      end
    end

    # The elementwise primitives: one thread per element. Returns false for an op
    # with no elementwise kernel.
    private def launch_elementwise(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
      srcs = node.srcs
      n = node.size.to_u32
      if srcs.size == 2 && (name = BINARY[node.op]?)
        a, b = srcs
        run(kernels["#{name}_#{kind(node.dtype)}"], node.size, pointer(a), pointer(b), output.pointer, elementwise_view_args(a.view), elementwise_view_args(b.view), n)
      elsif srcs.size == 1 && (name = UNARY[node.op]?)
        a = srcs.first
        run(kernels["#{name}_#{kind(node.dtype)}"], node.size, pointer(a), output.pointer, elementwise_view_args(a.view), n)
      else
        return false
      end
      true
    end

    # Sum and Max, folding each output's run of the source permuted so the reduced
    # axis is last: one block per output, with a thread per chunk of the run up
    # to `REDUCE_THREADS`, or one thread per output when the run is one chunk.
    private def launch_reduce(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      src = node.srcs.first
      view = src.view
      run = view.size
      if axis = node.axis
        view = view.permute((0...view.ndim).reject(axis) + [axis])
        run = view.shape.last
      end
      name = node.op == Op::Sum ? "sum" : "max"
      chunks = (run + REDUCE_CHUNK - 1) // REDUCE_CHUNK
      # A run along the (permuted) last axis, or over a dense or constant view, is
      # walked by stride; one over several dimensions of another view is not.
      walk = (node.axis || view.dense? || view.constant? ? 1 : 0).to_u32
      if chunks <= 1
        run(kernels["#{name}_short_f32"], node.size, pointer(src), output.pointer, view_args(view), run.to_u32, node.size.to_u32, walk)
      elsif node.op == Op::Max
        context.launch(kernels["max_f32"], node.size, Math.min(chunks, REDUCE_THREADS),
          pointer(src), output.pointer, view_args(view), run.to_u32, walk) if node.size > 0
      else
        spans = (chunks + SPAN_CHUNKS - 1) // SPAN_CHUNKS
        target = spans > 1 ? scratch(4_i64 * node.size * spans) : output.pointer
        context.launch(kernels["sum_f32"], node.size * spans, Math.min(chunks, REDUCE_THREADS),
          pointer(src), target, view_args(view), run.to_u32, walk, spans.to_u32) if node.size > 0
        fold_spans(kernels, target, output, spans, node.size)
      end
    end

    # Cat: one launch per source, copying it into its slice of the output.
    private def launch_cat(kernels : Kernels, node : Node, output : CUDABuffer, name : String = "copy_into_f32") : Nil
      axis = node.axis || raise Error.new("cat needs an axis")
      out_view = View.contiguous(node.shape)
      start = 0
      node.srcs.each do |src|
        stop = start + src.shape[axis]
        region = out_view.slice(axis, start, stop)
        run(kernels[name], src.size, pointer(src), output.pointer, view_args(src.view), view_args(region), src.size.to_u32)
        start = stop
      end
    end

    # Write: one thread per element written, into the target's own buffer.
    private def launch_write(kernels : Kernels, node : Node, output : CUDABuffer, name : String = "copy_into_f32") : Nil
      return launch_write_rows(kernels, node, output) if node.op.try(&.write_rows?)
      value = node.srcs.last
      region = node.source_view || raise Error.new("write needs a region")
      run(kernels[name], value.size, pointer(value), output.pointer, view_args(value.view), view_args(region), value.size.to_u32)
    end

    # WriteRows: one thread per element written.
    private def launch_write_rows(kernels : Kernels, node : Node, output : CUDABuffer, name : String = "write_rows_f32") : Nil
      value, slots = node.srcs[1], node.srcs[2]
      run(kernels[name], value.size, pointer(value), pointer(slots), output.pointer, view_args(value.view),
        view_args(slots.view), node.shape[1].to_u32, node.shape[2].to_u32, node.shape[3].to_u32, value.size.to_u32)
    end

    # Gather, one thread per output element, and ScatterAdd, one thread per output
    # element to zero it and then one per column, or for one column one per id.
    # Both report an id out of range through the error buffer (see `#sync`).
    # Pick and Place go to `#launch_pick`.
    private def launch_rows(kernels : Kernels, node : Node, output : CUDABuffer, gather : String = "gather_f32") : Nil
      return launch_pick(kernels, node, output) if node.op.in?(Op::Pick, Op::Place)
      rows_src, ids = node.srcs
      rows, width = node.op == Op::Gather ? rows_src.shape : node.shape
      @errors_pending = true
      args = {pointer(rows_src), pointer(ids), output.pointer, errors, view_args(rows_src.view), view_args(ids.view), width.to_u32, rows}
      if node.op == Op::Gather
        run(kernels[gather], node.size, *args, node.size.to_u32)
      else
        run(kernels["fill_zero_f32"], node.size, output.pointer, node.size.to_u32)
        if width == 1
          run(kernels["scatter_add_column_f32"], ids.size, *args, ids.size.to_u32)
        else
          run(kernels["scatter_add_f32"], width, *args, ids.size.to_u32)
        end
      end
    end

    # Pick, one thread per row, and Place, one thread per output element. Both
    # report an id out of range through the error buffer (see `#sync`).
    private def launch_pick(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      src, ids = node.srcs
      columns = node.op == Op::Pick ? src.shape[1] : node.shape[1]
      ignore = node.ignore
      @errors_pending = true
      name = node.op == Op::Pick ? "pick_f32" : "place_f32"
      run(kernels[name], node.size, pointer(src), pointer(ids), output.pointer, errors, view_args(src.view), view_args(ids.view),
        columns, ignore ? 1 : 0, ignore || 0, node.size.to_u32)
    end

    # With more than one span, folds *partial*'s span results into *output*, a
    # thread per row (see `fold_spans_f32`).
    private def fold_spans(kernels : Kernels, partial : LibCUDA::DevicePtr, output : CUDABuffer, spans : Int32, rows : Int32) : Nil
      return unless spans > 1
      run(kernels["fold_spans_f32"], rows, partial, output.pointer, spans.to_u32, rows.to_u32)
    end

    # Unview: one thread per output position, summing what the view reads from it,
    # or, when each position gathers more than `REDUCE_CHUNK` elements, blocks of
    # adjacent positions by threads folding their chunks as `Sum` does (see
    # `Tensomite.unview_block`).
    # Returns false for a view whose positions are not each read by a regular grid
    # of indices; see `#inverse_args`.
    private def launch_unview(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
      view = node.source_view || raise Error.new("unview needs a source view")
      return false unless view.ndim <= MAX_DIMS && (inverse = inverse_args(view))
      src = node.srcs.first
      count = View.repeats(view)
      if count > REDUCE_CHUNK
        across, down = Tensomite.unview_block(node.size, count, REDUCE_CHUNK, SPAN_CHUNKS, REDUCE_THREADS)
        spans = ((count + REDUCE_CHUNK - 1) // REDUCE_CHUNK + SPAN_CHUNKS - 1) // SPAN_CHUNKS
        target = spans > 1 ? scratch(4_i64 * node.size * spans) : output.pointer
        context.launch(kernels["unview_chunks_f32"], {(node.size + across - 1) // across * spans, 1, 1}, {across, down},
          pointer(src), target, view_args(src.view), view_args(view), inverse, count.to_u32, node.size.to_u32, spans.to_u32) if node.size > 0
        fold_spans(kernels, target, output, spans, node.size)
      else
        run(kernels["unview_f32"], node.size, pointer(src), output.pointer, view_args(src.view), view_args(view), inverse, node.size.to_u32)
      end
      true
    end

    # MatMul, divided as `#matmul_mode` says.
    #
    # `Split` launches one block per output row and block of `COLS` columns, with
    # `SLICES` threads per column, each summing chunks of `k`. `Tiled` launches
    # one block per `#matmul_tile` outputs of each batch matrix, with a thread per
    # `TILE_PATCH` x `TILE_PATCH` patch. `TwoPass` launches one block per
    # `DECODE_COLS` columns, chunk of `k` and `DECODE_ROWS` rows of each batch
    # matrix, then one thread per output.
    private def launch_matmul(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      a, b = node.srcs[0], node.srcs[1]
      m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
      return if node.size == 0
      kind = matmul_kind(node)
      args = {pointer(a), pointer(b), output.pointer, view_args(a.view), view_args(b.view), bias_pointer(node), m.to_u32, k.to_u32, n.to_u32}
      case matmul_mode
      in .serial?
        run(kernels["matmul_#{kind}"], node.size, *args, node.size.to_u32)
      in .tiled_two_pass?
        launch_tiled_two_pass(kernels, node, output, m, k, n)
      in .split?, .tiled?, .auto?
        if matmul_mode.auto? && m >= TILED_ROWS && two_pass?(node, m, k, n)
          launch_tiled_two_pass(kernels, node, output, m, k, n)
        elsif matmul_mode.tiled? || (matmul_mode.auto? && m >= TILED_ROWS)
          rows, cols = matmul_tile.block
          grid = {(n + cols - 1) // cols, (m + rows - 1) // rows, node.size // (m * n)}
          context.launch(kernels[matmul_tile.kernel(kind)], grid, {cols // TILE_PATCH, rows // TILE_PATCH}, *args)
        elsif matmul_mode.split? || b.view.strides.last == 1
          context.launch(kernels["matmul_split_#{kind}"], {(n + COLS - 1) // COLS, node.size // n, 1}, {COLS, SLICES}, *args)
        else
          launch_two_pass(kernels, node, output, m, k, n)
        end
      in .two_pass?
        launch_two_pass(kernels, node, output, m, k, n)
      end
    end

    # Returns the suffix of a product's kernels: its operands' kind, then
    # `_f32` when 16-bit operands make an `F32` result.
    private def matmul_kind(node : Node) : String
      operands = node.srcs.first.dtype
      node.dtype == operands ? kind(operands) : "#{kind(operands)}_f32"
    end

    private def launch_two_pass(kernels : Kernels, node : Node, output : CUDABuffer, m : Int32, k : Int32, n : Int32) : Nil
      a, b = node.srcs[0], node.srcs[1]
      chunks = (k + CHUNK - 1) // CHUNK
      scratch = scratch(node.size * chunks * 4)
      if chunks > 0
        grid = {(n + DECODE_COLS - 1) // DECODE_COLS, chunks, node.size // (m * n) * ((m + DECODE_ROWS - 1) // DECODE_ROWS)}
        context.launch(kernels["matmul_chunks_#{kind(a.dtype)}"], grid, {DECODE_COLS, 1}, pointer(a), pointer(b), scratch,
          view_args(a.view), view_args(b.view), m.to_u32, k.to_u32, n.to_u32)
      end
      run(kernels["matmul_chunk_sums_#{matmul_kind(node)}"], node.size, scratch, output.pointer, bias_pointer(node), m.to_u32, k.to_u32, n.to_u32, node.size.to_u32)
    end

    # Returns true when a product has fewer than `TWO_PASS_BLOCKS` blocks of
    # 64 x 64 outputs and at least `TWO_PASS_CHUNKS` chunks of `k`.
    private def two_pass?(node : Node, m : Int32, k : Int32, n : Int32) : Bool
      blocks = (n + 63) // 64 * ((m + 63) // 64) * (node.size // (m * n))
      blocks < TWO_PASS_BLOCKS && (k + CHUNK - 1) // CHUNK >= TWO_PASS_CHUNKS
    end

    # TiledTwoPass: one block per 64 x 64 outputs of each batch matrix and run of
    # chunks of `k`, then one thread per output.
    private def launch_tiled_two_pass(kernels : Kernels, node : Node, output : CUDABuffer, m : Int32, k : Int32, n : Int32) : Nil
      a, b = node.srcs[0], node.srcs[1]
      chunks = (k + CHUNK - 1) // CHUNK
      blocks = {(n + 63) // 64, (m + 63) // 64, node.size // (m * n)}
      wanted = (TWO_PASS_GROUPS // blocks.product).clamp(1, Math.max(chunks, 1))
      run = Math.max((chunks + wanted - 1) // wanted, 1)
      runs = (chunks + run - 1) // run
      scratch = scratch(node.size * chunks * 4)
      if runs > 0
        context.launch(kernels["matmul_tiled_chunks_64x64_#{kind(a.dtype)}"], {blocks[0], blocks[1], blocks[2] * runs}, {64 // TILE_PATCH, 64 // TILE_PATCH},
          pointer(a), pointer(b), scratch, view_args(a.view), view_args(b.view), m.to_u32, k.to_u32, n.to_u32, run.to_u32)
      end
      run(kernels["matmul_chunk_sums_#{matmul_kind(node)}"], node.size, scratch, output.pointer, bias_pointer(node), m.to_u32, k.to_u32, n.to_u32, node.size.to_u32)
    end

    # Queues the kernels of an op that reads a block-format tensor and returns
    # true, or returns false for one with none: `BlockMatMul`, as a pass that
    # quantises each block of the activations, or for `Q4_K` each half block,
    # into scratch memory and then, as `#block_mode` says, on tiles, on tiles on
    # the tensor cores, one warp per output, `BLOCK_WARPS` to a block, or one
    # thread per output; and `Gather`, one thread per output element.
    private def launch_blocks(kernels : Kernels, node : Node, output : CUDABuffer) : Bool
      return false unless node.dtype.f32? && node.srcs.all? { |src| src.ndim <= MAX_DIMS }
      case node.op
      when Op::BlockMatMul
        return true if node.size == 0
        x, w = node.srcs[0], node.srcs[1]
        n, k = w.shape
        blocks = x.size // DType.block_size
        # The scratch memory holds each block's scale, then its d·Σq, then, from a
        # multiple of 16 bytes, the quantised activations. For `Q4_K`, the scales
        # are of half blocks, and the sums whole numbers of 16 bits.
        head = (blocks * 8 + 15) // 16 * 16
        scales = scratch(head + x.size)
        sums, qs = scales + blocks * 4, scales + head
        run(kernels[w.dtype.q4_k? ? "quantize_halves_q8_f32" : "quantize_rows_q8_f32"], blocks * 8, pointer(x), scales, sums, qs, view_args(x.view), blocks.to_u32)
        kind, bytes, offset = block_args(w)
        args = {pointer(w), scales, sums, qs, output.pointer, bias_pointer(node), kind, bytes, offset, n.to_u32, k.to_u32, node.size.to_u32}
        if block_mode.tiles?(node.size // n, node.size, BLOCK_TILED_ROWS, BLOCK_TILED_OUTPUTS) && offset.even?
          launch_block_tiles(kernels, w, node.size // n, n, args)
        elsif !block_mode.thread? && offset.even?
          launch_lanes(kernels, w.dtype, node.size, args)
        else
          run(kernels["block_matmul_f32"], node.size, *args)
        end
      when Op::Gather
        table, ids = node.srcs
        rows, width = table.shape
        @errors_pending = true
        kind, bytes, offset = block_args(table)
        run(kernels["gather_blocks_f32"], node.size, pointer(table), pointer(ids), output.pointer, errors,
          kind, bytes, offset, view_args(ids.view), width.to_u32, rows, node.size.to_u32)
      else
        return false
      end
      true
    end

    # Queues a product of *rows* rows by *w*, of *n* rows, on tiles, with the
    # thread kernel's *args*: on the tensor cores where the GPU has them and
    # `#block_mode` is `Units`, or `Auto` with `BLOCK_UNIT_LEAST_ROWS` rows. Few
    # rows get only the warps they fill.
    private def launch_block_tiles(kernels : Kernels, w : Tensor, rows : Int32, n : Int32, args : Tuple) : Nil
      units = block_mode.units? || (block_mode.auto? && rows >= BLOCK_UNIT_LEAST_ROWS)
      if units && tensor_cores? && (!w.dtype.q4_k? || (args[0] + args[8]) % 16 == 0)
        grid = {(rows + BLOCK_UNIT_ROWS - 1) // BLOCK_UNIT_ROWS, (n + BLOCK_TILE - 1) // BLOCK_TILE, 1}
        warps = (Math.min(rows, BLOCK_UNIT_ROWS) + 31) // 32
        context.launch(unit_kernel(w.dtype, args[6]), grid, {warps * 32, 1}, *args)
      else
        grid = {(n + BLOCK_TILE - 1) // BLOCK_TILE, (rows + BLOCK_TILE - 1) // BLOCK_TILE, 1}
        side = BLOCK_TILE // TILE_PATCH
        context.launch(kernels[w.dtype.q4_k? ? "block_matmul_tiled_q4_k" : "block_matmul_tiled_f32"], grid, {side, side}, *args)
      end
    end

    # Returns the tensor cores' kernel for weights in *format*, which the kernels
    # know as *kind*, compiled the first time it is used.
    private def unit_kernel(format : DType, kind : UInt32) : Void*
      compiled = @unit_kernels[format] ||= context.load(CUDA.compile("#define UNITS_KIND #{kind}\n" + UNITS_SOURCE, CUDA.target_arch(gpu), "matrix_units.cu"))
      compiled["block_matmul_units_#{format.to_s.downcase}"]
    end

    # Queues the lanes kernel for *count* outputs by a weight in *format*, with
    # the thread kernel's *args*. A warp computes one output unless
    # `TENSOMITE_LANE_OUTPUTS` says more: on the GB10, two or four outputs a
    # warp, sharing their activations, were no faster than one, which leaves
    # more warps to hide memory's latency. `Q4_K` has a kernel of its own, always
    # of one output a warp and in order.
    private def launch_lanes(kernels : Kernels, format : DType, count : Int32, args : Tuple) : Nil
      if format.q4_k?
        return context.launch(kernels["block_matmul_lanes_q4_k"], (count + BLOCK_WARPS - 1) // BLOCK_WARPS, 32 * BLOCK_WARPS, *args)
      end
      per = BlockMatMulMode.lane_outputs(1)
      blocks = (count + BLOCK_WARPS * per - 1) // (BLOCK_WARPS * per)
      name = block_mode.unordered? ? "block_matmul_unordered_f32" : "block_matmul_lanes_f32"
      context.launch(kernels[name], blocks, 32 * BLOCK_WARPS, *args, per.to_u32)
    end

    # Returns the kernels' description of a block-format tensor: its kind (0
    # Q8_0, 1 Q4_0, 2 Q4_1, 3 Q4_K), the bytes of a block, and the byte offset of the
    # first row it views.
    private def block_args(tensor : Tensor) : {UInt32, UInt32, UInt32}
      kind = case tensor.dtype
             when .q8_0? then 0_u32
             when .q4_0? then 1_u32
             when .q4_1? then 2_u32
             else             3_u32
             end
      {kind, tensor.dtype.block_bytes.to_u32, tensor.dtype.bytes_for(tensor.view.offset).to_u32}
    end

    # Returns a `MatMul`'s bias pointer, or a null pointer when it has none.
    private def bias_pointer(node : Node) : LibCUDA::DevicePtr
      (bias = node.srcs[2]?) ? pointer(bias) : LibCUDA::DevicePtr.new(0)
    end

    # Returns device memory of at least *bytesize* bytes for a kernel's partial
    # results, kept between launches: kernels run one after another, so the next
    # launch may reuse it.
    private def scratch(bytesize : Int) : LibCUDA::DevicePtr
      current = @scratch
      if current.nil? || current.bytesize < bytesize
        current = alloc(Math.max(bytesize, 4)).as(CUDABuffer)
        @scratch = current
      end
      current.pointer
    end

    # RMSNorm: one block per row of `CUDA.norm_threads` threads; without a
    # weight, the input stands in for it and the kernel leaves it unread.
    private def launch_rmsnorm(kernels : Kernels, node : Node, output : CUDABuffer, rows : Int32, n : Int32) : Nil
      src = node.srcs.first
      weight = node.srcs[1]? || src
      epsilon = node.epsilon || raise Error.new("rmsnorm needs an epsilon")
      weighted = node.srcs.size > 1 ? 1_u32 : 0_u32
      context.launch(kernels["rmsnorm_#{kind(node.dtype)}"], rows, CUDA.norm_threads(n), pointer(src), pointer(weight), output.pointer,
        view_args(src.view), view_args(weight.view), n.to_u32, epsilon.to_f32, weighted)
    end

    # Returns the threads RMSNorm's kernel gives a row of *n*: the smallest power
    # of two from 32 that gives each at most four elements, up to `NORM_THREADS`.
    def self.norm_threads(n : Int32) : Int32
      threads = 32
      while threads < NORM_THREADS && threads * 4 < n
        threads *= 2
      end
      threads
    end

    # Softmax, SoftmaxGrad, LogSoftmax, LogSoftmaxGrad, LayerNorm and LayerNormGrad: one block per
    # row along the last axis, with a thread per chunk of the row up to `REDUCE_THREADS`; RMSNorm:
    # one block per row of `norm_threads` threads.
    private def launch_row_op(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      n = node.shape.last
      rows = node.size // n
      return if rows == 0
      threads = Math.min((n + REDUCE_CHUNK - 1) // REDUCE_CHUNK, REDUCE_THREADS)
      src = node.srcs.first
      if node.op == Op::RMSNorm
        launch_rmsnorm(kernels, node, output, rows, n)
      elsif node.op == Op::LayerNorm
        weight, bias = node.srcs[1], node.srcs[2]
        epsilon = node.epsilon || raise Error.new("layernorm needs an epsilon")
        context.launch(kernels["layernorm_#{kind(node.dtype)}"], rows, threads, pointer(src), pointer(weight), pointer(bias), output.pointer,
          view_args(src.view), view_args(weight.view), view_args(bias.view), n.to_u32, epsilon.to_f32)
      elsif node.op == Op::LayerNormGrad
        launch_layernorm_grad(kernels, node, output, rows, threads)
      elsif node.op == Op::SoftmaxGrad || node.op == Op::LogSoftmaxGrad || node.softmax_flags != 0
        launch_softmax_with(kernels, node, output, rows, threads)
      else
        name = "#{node.op == Op::Softmax ? "softmax" : "log_softmax"}_#{kind(node.dtype)}"
        context.launch(kernels[name], rows, threads, pointer(src), output.pointer, view_args(src.view), n.to_u32)
      end
    end

    # Cross-entropy, or its scores' gradient: a block per row, with a thread
    # per chunk of the row up to `REDUCE_THREADS`, as a log-softmax runs.
    private def launch_cross_entropy(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      grad = node.op == Op::CrossEntropyGrad
      g, scores, ids = grad ? node.srcs : {node.srcs[0], node.srcs[0], node.srcs[1]}
      rows, n = scores.shape
      return if rows == 0
      threads = Math.min((n + REDUCE_CHUNK - 1) // REDUCE_CHUNK, REDUCE_THREADS)
      ignore = node.ignore
      @errors_pending = true
      if grad
        context.launch(kernels["cross_entropy_grad_f32"], rows, threads, pointer(g), pointer(scores), pointer(ids), output.pointer,
          errors, view_args(g.view), view_args(scores.view), view_args(ids.view), n.to_u32, ignore ? 1 : 0, ignore || 0)
      else
        context.launch(kernels["cross_entropy_f32"], rows, threads, pointer(scores), pointer(ids), output.pointer, errors,
          view_args(scores.view), view_args(ids.view), n.to_u32, ignore ? 1 : 0, ignore || 0)
      end
    end

    # A layer norm's gradient of its input, from g, x and the weight, or its
    # normalised input, from x alone, which stands in for g and the weight.
    private def launch_layernorm_grad(kernels : Kernels, node : Node, output : CUDABuffer, rows : Int32, threads : Int32) : Nil
      x = node.srcs.size == 1 ? node.srcs[0] : node.srcs[1]
      g = node.srcs.size == 1 ? x : node.srcs[0]
      weight = node.srcs[2]? || x
      epsilon = node.epsilon || raise Error.new("layernorm needs an epsilon")
      context.launch(kernels["layernorm_grad_f32"], rows, threads, pointer(g), pointer(x), pointer(weight), output.pointer,
        view_args(g.view), view_args(x.view), view_args(weight.view), node.shape.last.to_u32, epsilon, (node.srcs.size == 1 ? 0 : 1).to_u32)
    end

    # A softmax with a scale or mask, or a softmax's or log-softmax's gradient.
    # The second source, a mask or the forward op's output, is the first again
    # when there is none.
    private def launch_softmax_with(kernels : Kernels, node : Node, output : CUDABuffer, rows : Int32, threads : Int32) : Nil
      src = node.srcs.first
      other = node.srcs[1]? || src
      name = case node.op
             when Op::Softmax        then "softmax_scaled_#{kind(node.dtype)}"
             when Op::LogSoftmaxGrad then "log_softmax_grad_f32"
             else                         "softmax_grad_f32"
             end
      context.launch(kernels[name], rows, threads, pointer(src), pointer(other), output.pointer,
        view_args(src.view), view_args(other.view), node.shape.last.to_u32, node.scale || 1f32, node.softmax_flags)
    end

    # Dropout: one thread per element, hashing its position (see `Tensor#dropout`).
    private def launch_dropout(kernels : Kernels, node : Node, output : CUDABuffer) : Nil
      mask = node.dropout || raise Error.new("dropout without a mask")
      src = node.srcs.first
      run(kernels["dropout_f32"], node.size, pointer(src), output.pointer, elementwise_view_args(src.view), node.size.to_u32,
        mask.seed, mask.stream, mask.threshold, node.scale || 1f32)
    end

    # Kernel: one thread per element, running the kernel's generated CUDA C++,
    # compiled the first time the kernel runs on this device.
    private def launch_kernel(node : Node, output : CUDABuffer) : Nil
      kernel = node.kernel || raise Error.new("kernel node without a kernel")
      name = kernel.cuda_name(node.dtype)
      compiled = @macro_kernels[name] ||= context.load(CUDA.compile(PRELUDE + kernel.cuda(node.dtype), CUDA.target_arch(gpu), "#{name}.cu"))
      return if node.size == 0
      # Arguments by kind, each loop over one type: the inputs' pointers, the
      # output's, the inputs' views, then the count.
      srcs = node.srcs
      params = Array(Void*).new(2 * srcs.size + 2)
      srcs.each { |src| params << Pointer.malloc(1, pointer(src)).as(Void*) }
      params << Pointer.malloc(1, output.pointer).as(Void*)
      srcs.each { |src| params << Pointer.malloc(1, elementwise_view_args(src.view)).as(Void*) }
      params << Pointer.malloc(1, node.size.to_u32).as(Void*)
      context.launch_params(compiled[name], {(node.size + BLOCK - 1) // BLOCK, 1, 1}, {BLOCK, 1}, params)
    end

    # Returns the kernels' `Inverse` for *view*: the stride, size and row-major
    # stride of each dimension with a nonzero stride and more than one index,
    # largest stride first, then the size and row-major stride of the rest.
    #
    # Returns `nil` unless each of those strides exceeds the furthest the smaller
    # ones can reach together, which makes the decomposition of a position unique.
    # Every view tensomite builds satisfies it; overlapping views run on the host.
    private def inverse_args(view : View) : InverseArgs?
      dims = (0...view.ndim)
      strided = dims.select { |dim| view.strides[dim] != 0 && view.shape[dim] > 1 }.sort_by! { |dim| -view.strides[dim] }
      reach = 0
      strided.reverse_each do |dim|
        stride = view.strides[dim]
        return unless stride > reach
        reach += stride * (view.shape[dim] - 1)
      end
      repeated = dims.reject { |dim| strided.includes?(dim) }
      steps = View.row_major_strides(view.shape)
      args = InverseArgs.new(0)
      args[0] = strided.size
      strided.each_with_index do |dim, k|
        args[1 + k] = view.strides[dim]
        args[1 + MAX_DIMS + k] = view.shape[dim]
        args[1 + 2 * MAX_DIMS + k] = steps[dim]
      end
      args[1 + 3 * MAX_DIMS] = repeated.size
      repeated.each_with_index do |dim, k|
        args[2 + 3 * MAX_DIMS + k] = view.shape[dim]
        args[2 + 4 * MAX_DIMS + k] = steps[dim]
      end
      args
    end

    # Queues *function* over *threads* threads, in blocks of `BLOCK`.
    private def run(function : Void*, threads : Int32, *args) : Nil
      return if threads == 0
      context.launch(function, (threads + BLOCK - 1) // BLOCK, BLOCK, *args)
    end

    private def view_args(view : View) : ViewArgs
      args = ViewArgs.new(0)
      args[0], args[1] = view.ndim, view.offset
      view.ndim.times do |dim|
        args[2 + dim] = view.shape[dim]
        args[2 + MAX_DIMS + dim] = view.strides[dim]
      end
      args[2 + 2 * MAX_DIMS] = view.dense? ? 1 : 0
      args
    end

    # Returns *view* as `#view_args` does, for a kernel that reads it only through
    # `offset_of`: without the leading dimensions it repeats, which add nothing to
    # a position, so that a broadcast scalar needs no index arithmetic at all.
    private def elementwise_view_args(view : View) : ViewArgs
      skip = view.repeated_leading
      return view_args(view) if skip == 0
      args = ViewArgs.new(0)
      args[0], args[1] = view.ndim - skip, view.offset
      (view.ndim - skip).times do |dim|
        args[2 + dim] = view.shape[skip + dim]
        args[2 + MAX_DIMS + dim] = view.strides[skip + dim]
      end
      args
    end

    private def pointer(tensor : Tensor) : LibCUDA::DevicePtr
      cuda(tensor.node.buffer!).pointer
    end

    # The error buffer that `gather_f32` and the `ScatterAdd` kernels report into:
    # a count, then the first id out of range and the number of rows.
    private def errors : LibCUDA::DevicePtr
      @errors ||= context.alloc(12).tap { |pointer| context.upload(pointer, Bytes.new(12)) }
    end

    # Raises `ExecutionError` for the first id out of range a kernel reported
    # since the last check, and clears the report.
    private def check_errors : Nil
      return unless @errors_pending && (pointer = @errors)
      @errors_pending = false
      reports = Slice(Int32).new(3)
      context.download(pointer, reports.to_unsafe_bytes)
      return if reports[0] == 0
      context.upload(pointer, Bytes.new(12))
      raise ExecutionError.new("index #{reports[1]} out of range for #{reports[2]} rows")
    end

    # Returns whether the driver has started and found at least one GPU.
    def self.available? : Bool
      init && gpu_count > 0
    end

    # Returns the CUDA version the driver supports, such as `{13, 2}`.
    def self.driver_version : {Int32, Int32}
      check LibCUDA.cuDriverGetVersion(out version), "cuDriverGetVersion"
      {version // 1000, version % 1000 // 10}
    end

    # Returns every GPU the driver can see.
    def self.gpus : Array(GPU)
      return [] of GPU unless init
      Array.new(gpu_count) do |ordinal|
        check LibCUDA.cuDeviceGet(out device, ordinal), "cuDeviceGet"
        name = Bytes.new(256)
        check LibCUDA.cuDeviceGetName(name.to_unsafe, name.size, device), "cuDeviceGetName"
        check LibCUDA.cuDeviceTotalMem_v2(out memory, device), "cuDeviceTotalMem"
        GPU.new(ordinal, String.new(name.to_unsafe), memory.to_u64,
          {attribute(device, LibCUDA::ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR), attribute(device, LibCUDA::ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)},
          attribute(device, LibCUDA::ATTRIBUTE_MULTIPROCESSOR_COUNT), attribute(device, LibCUDA::ATTRIBUTE_INTEGRATED) != 0)
      end
    end

    # Returns NVRTC's version, such as `{13, 1}`.
    def self.nvrtc_version : {Int32, Int32}
      check_nvrtc LibNVRTC.nvrtcVersion(out major, out minor), "nvrtcVersion"
      {major, minor}
    end

    # Returns the GPU architectures NVRTC can compile for, such as `[75, 80, ...]`.
    def self.supported_archs : Array(Int32)
      check_nvrtc LibNVRTC.nvrtcGetNumSupportedArchs(out count), "nvrtcGetNumSupportedArchs"
      archs = Array(Int32).new(count, 0)
      check_nvrtc LibNVRTC.nvrtcGetSupportedArchs(archs.to_unsafe), "nvrtcGetSupportedArchs"
      archs
    end

    # Returns the architecture to compile for on *gpu*: its own, or the newest
    # older one that NVRTC knows, whose PTX the driver compiles for the GPU.
    def self.target_arch(gpu : GPU) : Int32
      supported_archs.select(&.<=(gpu.arch)).max? ||
        raise DeviceError.new("NVRTC #{nvrtc_version.join('.')} cannot compile for #{gpu.name} (compute #{gpu.compute_capability.join('.')})")
    end

    # Returns the PTX for CUDA C++ *source*, compiled for *arch* with fused
    # multiply-adds off, so `a * b + c` rounds twice, as on the host.
    #
    # Raises `CompileError` with NVRTC's log if the source does not compile.
    def self.compile(source : String, arch : Int32, name : String = "kernels.cu") : String
      check_nvrtc LibNVRTC.nvrtcCreateProgram(out program, source, name, 0, nil, nil), "nvrtcCreateProgram"
      begin
        options = ["--gpu-architecture=compute_#{arch}", "--fmad=false", "--std=c++17"]
        result = LibNVRTC.nvrtcCompileProgram(program, options.size, options.map(&.to_unsafe).to_unsafe)
        unless result == 0
          check_nvrtc LibNVRTC.nvrtcGetProgramLogSize(program, out log_size), "nvrtcGetProgramLogSize"
          log = Bytes.new(log_size)
          check_nvrtc LibNVRTC.nvrtcGetProgramLog(program, log.to_unsafe), "nvrtcGetProgramLog"
          raise CompileError.new("#{name}: #{String.new(log.to_unsafe).strip}")
        end
        check_nvrtc LibNVRTC.nvrtcGetPTXSize(program, out ptx_size), "nvrtcGetPTXSize"
        ptx = Bytes.new(ptx_size)
        check_nvrtc LibNVRTC.nvrtcGetPTX(program, ptx.to_unsafe), "nvrtcGetPTX"
        String.new(ptx.to_unsafe)
      ensure
        LibNVRTC.nvrtcDestroyProgram(pointerof(program))
      end
    end

    # Returns *args* as `cuLaunchKernel` takes them: a pointer to each value, in
    # memory of the value's own type.
    #
    # The loop is unrolled at compile time so that each value keeps its exact
    # type; a block over the tuple would see their union, and box a type tag
    # with each value.
    def self.kernel_params(*args : *T) : Array(Void*) forall T
      params = Array(Void*).new({{ T.size }})
      {% for i in 0...T.size %}
        params << Pointer.malloc(1, args[{{ i }}]).as(Void*)
      {% end %}
      params
    end

    # Raises `DeviceError` naming *call* and the driver's error, unless *result* is success.
    def self.check(result : LibCUDA::Result, call : String) : Nil
      return if result == 0
      LibCUDA.cuGetErrorName(result, out name)
      LibCUDA.cuGetErrorString(result, out text)
      raise DeviceError.new("#{call}: #{name.null? ? result : String.new(name)} (#{text.null? ? "unknown" : String.new(text)})")
    end

    private def self.check_nvrtc(result : LibNVRTC::Result, call : String) : Nil
      raise DeviceError.new("#{call}: #{String.new(LibNVRTC.nvrtcGetErrorString(result))}") unless result == 0
    end

    private def self.init : Bool
      @@initialised = LibCUDA.cuInit(0) == 0 if @@initialised.nil?
      @@initialised.as(Bool)
    end

    private def self.gpu_count : Int32
      LibCUDA.cuDeviceGetCount(out count) == 0 ? count : 0
    end

    private def self.attribute(device : Int32, attribute : Int32) : Int32
      check LibCUDA.cuDeviceGetAttribute(out value, attribute, device), "cuDeviceGetAttribute"
      value
    end

    # A GPU's primary context: device memory, loaded kernels and launches. Each
    # call first makes it current on the calling thread, if it was last used on
    # another. Everything it does is synchronous except `#launch`;
    # `#synchronize` waits for launched kernels.
    #
    # ```
    # context = CUDA::Context.new(CUDA.gpus.first)
    # kernels = context.load(CUDA.compile(source, CUDA.target_arch(context.gpu)))
    # buffer = context.alloc(4 * n)
    # context.launch(kernels["fill"], blocks: (n + 255) // 256, threads: 256, buffer, n)
    # ```
    class Context
      getter gpu : GPU
      @context : Void*
      @thread : Thread? = nil

      def initialize(@gpu : GPU)
        CUDA.check LibCUDA.cuDeviceGet(out device, gpu.ordinal), "cuDeviceGet"
        CUDA.check LibCUDA.cuDevicePrimaryCtxRetain(out context, device), "cuDevicePrimaryCtxRetain"
        @context = context
        bind
      end

      # Makes this context current on the calling thread, unless the last call
      # came from the same thread.
      def bind : Nil
        thread = Thread.current
        return if thread.same?(@thread)
        CUDA.check LibCUDA.cuCtxSetCurrent(@context), "cuCtxSetCurrent"
        @thread = thread
      end

      # Returns *bytes* of device memory, uninitialised.
      def alloc(bytes : Int) : LibCUDA::DevicePtr
        bind
        CUDA.check LibCUDA.cuMemAlloc_v2(out pointer, bytes), "cuMemAlloc"
        pointer
      end

      def free(pointer : LibCUDA::DevicePtr) : Nil
        bind
        CUDA.check LibCUDA.cuMemFree_v2(pointer), "cuMemFree"
      end

      # Frees *pointer* from any thread, such as a finalizer's, without raising.
      def free_from_any_thread(pointer : LibCUDA::DevicePtr) : Nil
        LibCUDA.cuCtxSetCurrent(@context)
        LibCUDA.cuMemFree_v2(pointer)
      end

      # Copies *bytes* from the host to device memory at *pointer*.
      def upload(pointer : LibCUDA::DevicePtr, bytes : Bytes | Memory) : Nil
        bind
        CUDA.check LibCUDA.cuMemcpyHtoD_v2(pointer, bytes.to_unsafe, bytes.size), "cuMemcpyHtoD"
      end

      # Copies device memory at *pointer* into *bytes*, after launched kernels finish.
      def download(pointer : LibCUDA::DevicePtr, bytes : Bytes | Memory) : Nil
        bind
        CUDA.check LibCUDA.cuMemcpyDtoH_v2(bytes.to_unsafe, pointer, bytes.size), "cuMemcpyDtoH"
      end

      # Loads *ptx*, which the driver compiles for this GPU, and returns its kernels.
      def load(ptx : String) : Kernels
        load?(ptx) || raise DeviceError.new("cuModuleLoadData: CUDA_ERROR_NOT_SUPPORTED")
      end

      # As `#load`, but returns `nil` when the driver does not support loading
      # modules, as the host stub (`scripts/cuda_stub`) does not.
      def load?(ptx : String) : Kernels?
        bind
        result = LibCUDA.cuModuleLoadData(out handle, ptx.to_unsafe)
        return if result == NOT_SUPPORTED
        CUDA.check result, "cuModuleLoadData"
        Kernels.new(handle, self)
      end

      private NOT_SUPPORTED = 801

      # Queues *function* on *blocks* blocks of *threads* threads, with *args*:
      # device pointers (`UInt64`) and numbers, in the kernel's parameter order.
      def launch(function : Void*, blocks : Int32, threads : Int32, *args) : Nil
        launch(function, {blocks, 1, 1}, {threads, 1}, *args)
      end

      # Returns the number of kernels launched since creation.
      getter launches = 0_i64

      # Queues *function* on a grid of *grid* blocks, each of *block* threads.
      def launch(function : Void*, grid : {Int32, Int32, Int32}, block : {Int32, Int32}, *args) : Nil
        launch_params(function, grid, block, CUDA.kernel_params(*args))
      end

      # Queues *function* as `#launch` does, with *params* as `cuLaunchKernel`
      # takes them: a pointer to each argument.
      def launch_params(function : Void*, grid : {Int32, Int32, Int32}, block : {Int32, Int32}, params : Array(Void*)) : Nil
        return if grid.any?(&.zero?)
        @launches += 1
        bind
        CUDA.check LibCUDA.cuLaunchKernel(function, grid[0].to_u32, grid[1].to_u32, grid[2].to_u32,
          block[0].to_u32, block[1].to_u32, 1, 0, Pointer(Void).null, params.to_unsafe, Pointer(Void*).null), "cuLaunchKernel"
      end

      # Waits for every launched kernel, and raises any error one of them hit.
      def synchronize : Nil
        bind
        CUDA.check LibCUDA.cuCtxSynchronize, "cuCtxSynchronize"
      end

      # Returns a new event, for timing work on the GPU.
      def event : Void*
        bind
        CUDA.check LibCUDA.cuEventCreate(out event, 0), "cuEventCreate"
        event
      end

      # Queues *event* after the work launched so far.
      def record(event : Void*) : Nil
        bind
        CUDA.check LibCUDA.cuEventRecord(event, Pointer(Void).null), "cuEventRecord"
      end

      # Waits for *stop*, and returns the GPU seconds between *start* and *stop*.
      def elapsed(start : Void*, stop : Void*) : Float64
        bind
        CUDA.check LibCUDA.cuEventSynchronize(stop), "cuEventSynchronize"
        CUDA.check LibCUDA.cuEventElapsedTime(out milliseconds, start, stop), "cuEventElapsedTime"
        milliseconds / 1000.0
      end
    end

    # The kernels of one loaded PTX module, by name.
    class Kernels
      @functions = {} of String => Void*

      def initialize(@handle : Void*, @context : Context)
      end

      # Returns the kernel *name*, declared `extern "C" __global__` in the source.
      def [](name : String) : Void*
        @functions[name] ||= begin
          @context.bind
          CUDA.check LibCUDA.cuModuleGetFunction(out function, @handle, name), "cuModuleGetFunction(#{name})"
          function
        end
      end
    end
  end
end

require "./cuda/report"
