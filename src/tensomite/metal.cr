require "./core"

{% unless flag?(:darwin) && flag?(:aarch64) %}
  {% raise "tensomite/metal needs macOS on Apple Silicon" %}
{% end %}

require "./metal/objc"

# Opt-in Metal support: `require "tensomite/metal"` links the Metal framework and
# adds the `Tensomite::Metal` device. Apple Silicon only.
module Tensomite
  @[Link(framework: "Metal")]
  lib LibMetal
    fun MTLCreateSystemDefaultDevice : Void*
  end

  # A Metal buffer in shared storage, which the CPU and GPU both address directly.
  class MetalBuffer < HostBuffer
    # The `MTLBuffer`, owned by this buffer.
    getter mtl : Void*

    def initialize(device : Device, @mtl : Void*, bytesize : Int)
      super(device, Memory.new(ObjC.send(Pointer(UInt8), @mtl, "contents"), bytesize))
    end

    # Gives the `MTLBuffer` back to its device, which pools or releases it.
    protected def give_back : Nil
      if metal = device.as?(Metal)
        metal.retire(@mtl, bytesize)
      else
        ObjC.release(@mtl)
      end
    end
  end

  # The GPU of an Apple Silicon Mac, through Metal.
  #
  # Memory is unified, so buffers are shared: `#map` returns them directly, and
  # uploads and downloads are copies in host memory. Ops with a Metal kernel are
  # encoded into one command buffer, which is committed when the host next needs
  # the results; every other op waits for the GPU and runs the host kernel on the
  # same memory. Porting an op to Metal therefore changes where it runs, never
  # whether it runs.
  #
  # Kernels are compiled from MSL source when the device is created, with fast math
  # off. Arithmetic, comparisons and reductions give the same bits as the host
  # kernels. `exp`, `log`, `tanh` and `sqrt` may differ in the last bits, and so
  # may `MatMul`, which splits `k` into chunks (`#matmul_mode`); all of them
  # repeat exactly from run to run and are shape-invariant (Decisions K and S).
  class Metal < HostDevice
    private PRELUDE = {{ read_file("#{__DIR__}/metal/prelude.metal") }}
    private SOURCE  = PRELUDE + {{ read_file("#{__DIR__}/metal/kernels.metal") }}
    # Metal 4's headers come before the prelude, whose macros they might meet.
    private UNITS_SOURCE = "#include <metal_stdlib>\n#include <metal_tensor>\n" \
                           "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" +
                           PRELUDE + {{ read_file("#{__DIR__}/metal/matrix_units.metal") }}
    private UNITS_KERNELS = {DType::Q8_0 => "block_matmul_units_q8_0", DType::Q4_0 => "block_matmul_units_q4_0",
                             DType::Q4_1 => "block_matmul_units_q4_1", DType::Q4_K => "block_matmul_units_q4_k"}
    # `MTLLanguageVersion4_0`, and the GPU families `MTLGPUFamilyMetal4` and
    # `MTLGPUFamilyApple10`, the M5's.
    private METAL_4       = 4_u64 << 16
    private METAL4_FAMILY = 5002_i64
    private M5_FAMILY     = 1010_i64
    # Threads in each threadgroup of a quantised matmul on the matrix units, the most
    # that Q4_K's have, and the rows of activations that each SIMD group of them reads.
    private UNIT_THREADS      =   128
    private MOST_UNIT_THREADS =   256
    private UNIT_ROWS         =    16
    private MAX_DIMS          =     8
    private STORAGE_SHARED    = 0_u64
    private STATUS_COMPLETED  = 4_u64

    private BINARY = {
      Op::Add => "add", Op::Sub => "sub", Op::Mul => "mul", Op::Div => "div",
      Op::Maximum => "maximum", Op::GreaterEqual => "greater_equal",
    }
    private UNARY = {
      Op::Exp => "exp", Op::Log => "log", Op::Tanh => "tanh", Op::Sqrt => "sqrt", Op::Copy => "copy",
    }
    # The kernels for float, bf16 and f16 elements, as name_f32, name_bf16 and
    # name_f16; the matmul kernels also as name_bf16_f32 and name_f16_f32, for
    # an F32 product of 16-bit operands.
    private ELEMENT_KERNELS = BINARY.values + UNARY.values +
                              %w[softmax softmax_scaled log_softmax layernorm rmsnorm rope attention attention_ragged matmul_tiled_chunks_64x64]
    private MATMUL_KERNELS = %w[matmul matmul_split matmul_chunk_sums matmul_tiled_32x32 matmul_tiled_64x64 matmul_tiled_32x64]
    private TYPED          = ELEMENT_KERNELS.flat_map { |name| %w[f32 bf16 f16].map { |kind| "#{name}_#{kind}" } } +
                             MATMUL_KERNELS.flat_map { |name| %w[f32 bf16 bf16_f32 f16 f16_f32].map { |kind| "#{name}_#{kind}" } }
    private FLOAT16  = %w[copy_into_u16 write_rows_u16 gather_u16 convert_f32_bf16 convert_f32_f16 convert_bf16_f32 convert_f16_f32 convert_bf16_f16 convert_f16_bf16]
    private OTHER    = %w[copy_into_f32 write_rows_f32 sum_f32 fold_spans_f32 max_f32 sum_short_f32 max_short_f32 gather_f32 pick_f32 place_f32 fill_zero_f32 scatter_add_f32 scatter_add_column_f32 unview_f32 unview_chunks_f32 dropout_f32 softmax_grad_f32 log_softmax_grad_f32 cross_entropy_f32 cross_entropy_grad_f32 layernorm_grad_f32 band_stats_f32 band_attention_f32 band_row_grad_f32 band_query_grad_f32 band_key_value_grad_f32 flash_attention_f32 gather_blocks_f32 quantize_rows_q8_f32 quantize_halves_q8_f32 block_matmul_f32 block_matmul_lanes_f32 block_matmul_lanes_q4_k block_matmul_tiled_f32 block_matmul_tiled_q4_k block_matmul_loads_f32 block_matmul_stream_f32 block_matmul_stream_activations_f32]
    private OPTIONAL = %w[matmul_atomic_f32 block_matmul_unordered_f32]
    private COLS     = 32
    # SIMD groups in each threadgroup of a quantised matmul on lanes.
    private BLOCK_GROUPS = 4
    # Outputs on each side of a tile of a quantised matmul, as
    # `metal/kernels.metal` defines them.
    private BLOCK_TILE = 64
    # The fewest rows and outputs of a quantised matmul that `Auto` gives tiles.
    # A tile takes as long for a few of its rows as for all 64, and a layer's
    # tiles fill the GPU, so a product of fewer rows is faster without them.
    private BLOCK_TILED_ROWS    =     24
    private BLOCK_TILED_OUTPUTS = 32_768
    # The fewest rows and outputs that `Auto` gives tiles when they run on the
    # matrix units.
    private BLOCK_UNITS_ROWS    =      4
    private BLOCK_UNITS_OUTPUTS = 12_288
    # Outputs from which an unordered quantised matmul gives each SIMD group four.
    private LANE_GROUPED_FROM = 2048
    private SLICES            =    8
    private REDUCE_THREADS    =  256
    private REDUCE_CHUNK      =   16
    private SPAN_CHUNKS       =  256
    private NORM_THREADS      =  512
    # Threads in each threadgroup of fused attention, and of ragged attention,
    # one threadgroup per query row.
    private ATTENTION_THREADS = 512
    private RAGGED_THREADS    = 128
    # Query rows a threadgroup of band attention takes, keys a tile holds, the
    # widest head, and the threads, as `metal/kernels.metal` defines them.
    private BAND_ROWS    =  16
    private BAND_KEYS    =  16
    private BAND_WIDTH   = 128
    private BAND_THREADS = 256
    private BAND_KERNELS = {Op::BandStats => "band_stats_f32", Op::BandAttention => "band_attention_f32",
                            Op::BandRowGrad => "band_row_grad_f32", Op::BandQueryGrad => "band_query_grad_f32",
                            Op::BandKeyValueGrad => "band_key_value_grad_f32", Op::FlashAttention => "flash_attention_f32"}

    # How `MatMul` divides its work.
    enum MatMulMode
      # One thread per output, adding over `k` in index order: bit-identical to the
      # host, but a matrix-vector product leaves most of the GPU idle.
      Serial
      # Several threads per output, each summing fixed chunks of `k`, combined in
      # chunk order: deterministic and shape-invariant. The default.
      Split
      # As `Split`, but each thread adds its chunks into the output atomically, in
      # whatever order threads finish. Not deterministic; for measurement only.
      # Needs Metal 3; 16-bit operands use `Split`.
      Atomic
      # Blocks of outputs per threadgroup, with tiles of both operands shared
      # through threadgroup memory (`#matmul_tile`): bit-identical to `Split`, and
      # faster when there are many rows.
      Tiled
      # Two passes: 64 x 64 blocks of outputs per threadgroup and run of chunks of
      # `k`, writing each chunk's sum, then a thread per output adding them in
      # chunk order. Bit-identical to `Split`, with many more threadgroups when
      # there are few blocks of outputs and a long `k`.
      TiledTwoPass
      # `Tiled` for products of at least `TILED_ROWS` rows, or `TiledTwoPass`
      # when they have fewer than `TWO_PASS_BLOCKS` blocks of outputs and at
      # least `TWO_PASS_CHUNKS` chunks of `k`; `Split` for fewer rows, as in
      # decoding one token. Bit-identical to all three. The default.
      Auto
    end

    # The outputs a threadgroup of the tiled matmul computes, rows by columns.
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

    # `TiledTwoPass` gives each threadgroup enough chunks of `k` for about this
    # many threadgroups in all.
    private TWO_PASS_GROUPS = 256

    # Each thread of the tiled matmul computes a patch of this many rows and columns.
    private TILE_PATCH = 4

    # Returns true when the system has a Metal GPU. Some virtual machines, such as
    # hosted CI runners, do not.
    def self.available? : Bool
      device = LibMetal.MTLCreateSystemDefaultDevice
      ObjC.release(device)
      !device.null?
    end

    # Returns the shared Metal device; raises `DeviceError` without a GPU.
    class_getter default : Metal { Metal.new }

    # Returns the GPU's name, such as "Apple M5 Pro".
    getter name : String

    # Returns how many ops have run on the GPU and on the host since creation.
    getter gpu_ops = 0
    getter host_ops = 0

    # How `MatMul` divides its work; see `MatMulMode`.
    property matmul_mode = MatMulMode::Auto

    # Split-K products read a transposed weight's contiguous columns fastest
    # when decoding one token; see `Device#prefers_transposed_weights?`.
    def prefers_transposed_weights? : Bool
      true
    end

    # How a quantised matmul divides its work; see `BlockMatMulMode`.
    property block_mode = BlockMatMulMode.from_env

    # Fused attention runs in one kernel per op (see `Tensor.attention`).
    def fuses_attention? : Bool
      true
    end

    # Band attention's kernels add in the orders of the chunked matmul and the
    # softmax, so they have the composite's bits unless `#matmul_mode` is
    # `Serial` or `Atomic`, for heads up to `BAND_WIDTH` wide.
    def fuses_band_attention?(width : Int32, value_width : Int32) : Bool
      !matmul_mode.serial? && !matmul_mode.atomic? && width <= BAND_WIDTH && value_width <= BAND_WIDTH
    end

    # Flash attention keeps no other op's bits, so every matmul mode runs it,
    # for heads up to `BAND_WIDTH` wide.
    def fuses_flash_attention?(width : Int32, value_width : Int32) : Bool
      width <= BAND_WIDTH && value_width <= BAND_WIDTH
    end

    # The block size of the tiled matmul; see `MatMulTile`.
    property matmul_tile = MatMulTile::T64x64

    # Where a `Metal` device's time goes, collected while `Metal#profile` is set.
    #
    # ```
    # metal.profile = Metal::Profile.new
    # model.forward(ids, cache)
    # metal.profile.try(&.encode) # => seconds spent encoding dispatches
    # ```
    class Profile
      # True when every op is committed and timed on the GPU on its own. That gives
      # GPU time per kernel, but adds a round trip per op to the wall time.
      getter? per_kernel : Bool

      # Count and GPU seconds per kernel; filled only when `#per_kernel?`.
      getter kernels = Hash(String, {Int32, Float64}).new({0, 0.0})

      # Count and wall seconds per op run on the host.
      getter host_ops = Hash(String, {Int32, Float64}).new({0, 0.0})

      # Seconds spent encoding dispatches, allocating buffers, and waiting for
      # command buffers to complete.
      property encode = 0.0
      property alloc = 0.0
      property wait = 0.0

      # Dispatches encoded and command buffers committed.
      property dispatches = 0
      property command_buffers = 0

      # Buffers allocated, those the pool could not serve, and buffers released
      # because the pool was full.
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

      # Prints, as Markdown tables, where *wall* seconds of *runs* runs of a
      # workload went, per *unit*: first by *normal*, a profile taken as the
      # workload ran, then the GPU time per op, by op and then by op and shape,
      # from *timed*, a profile with `per_kernel` and `shapes` of another run.
      # See `ProfileReport`.
      def self.report(io : IO, device : String, unit : String, runs : Int32, wall : Float64,
                      normal : Profile, timed : Profile, top : Int32 = 20) : Nil
        parts = [
          {"encoding dispatches", normal.encode},
          {"allocating buffers", normal.alloc},
          {"waiting for the GPU", normal.wait},
        ]
        counts = [
          "dispatches: #{normal.dispatches // runs}; command buffers: #{(normal.command_buffers / runs).round(1)}",
          "allocations: #{normal.allocations // runs}; not from the pool: #{normal.pool_misses // runs}; freed: #{normal.frees // runs}",
        ]
        io << ProfileReport.new(device, unit, runs, wall, parts, counts, normal.host_ops, timed.kernels, top)
      end
    end

    # The profile being collected, or `nil` (the default) for none.
    property profile : Profile? = nil

    @device : Void*
    @queue : Void*
    @pipelines = {} of String => Void*
    @command_buffer = Pointer(Void).null
    @encoder = Pointer(Void).null
    # Command buffers committed but not yet waited for, oldest first.
    @in_flight = [] of Void*
    # Dispatches encoded into the open command buffer.
    @encoded = 0
    # Buffers given back by finalizers, which may run on another thread; the
    # device's own thread moves them into the pool once no GPU work is pending.
    @retired = RetiredList(Void*).new
    # Partial results of `TiledTwoPass`, grown as needed; dispatches run in
    # order, so the next one may reuse it.
    @scratch : MetalBuffer? = nil

    # Freed `MTLBuffer`s kept for reuse; see `BufferPool`. Holds up to a quarter
    # of the GPU's recommended working set, and at least 1 GiB, as on CUDA, so a
    # training step's buffers fit for the next step. (`#pool`, inherited, holds
    # host memory, which `Metal` does not use.)
    getter buffer_pool : BufferPool(Void*)

    # How many dispatches go into a command buffer before it is committed, so the
    # GPU starts on them while the host is still encoding the rest.
    property commit_every = 64
    # Where kernels report an index out of range: a count, the first bad id, and
    # the number of rows it was checked against.
    private getter(errors : MetalBuffer) { new_buffer(12).tap(&.memory.fill(0)) }

    def initialize
      @device = LibMetal.MTLCreateSystemDefaultDevice
      raise DeviceError.new("no Metal device") if @device.null?
      device = @device
      @name = ObjC.autoreleasepool { String.new(ObjC.send(Pointer(UInt8), ObjC.send(Pointer(Void), device, "name"), "UTF8String")) }
      @queue = ObjC.send(Pointer(Void), @device, "newCommandQueue")
      working_set = ObjC.send(UInt64, @device, "recommendedMaxWorkingSetSize").to_i64
      @buffer_pool = BufferPool(Void*).new(Math.max(1_i64 << 30, working_set // 4))
      compile
    end

    def alloc(bytesize : Int) : Buffer
      bytesize = bytesize.to_i64
      start = Time.instant
      recycle_retired if idle?
      pooled = buffer_pool.take(bytesize)
      buffer = pooled ? MetalBuffer.new(self, pooled, bytesize) : new_buffer(bytesize)
      @profile.try do |profile|
        profile.alloc += (Time.instant - start).total_seconds
        profile.allocations += 1
        profile.pool_misses += 1 unless pooled
      end
      buffer
    end

    # Returns a new buffer of *bytesize* bytes, not from the pool.
    private def new_buffer(bytesize : Int) : MetalBuffer
      mtl = ObjC.send(Pointer(Void), @device, "newBufferWithLength:options:", Math.max(bytesize, 4).to_u64, STORAGE_SHARED)
      raise DeviceError.new("cannot allocate #{bytesize} bytes") if mtl.null?
      MetalBuffer.new(self, mtl, bytesize)
    end

    # Takes back the `MTLBuffer` of a collected buffer, from a finalizer on any
    # thread. It joins the pool later, from the device's own thread, when no GPU
    # work is pending, since the GPU may still be reading it. When the list is
    # busy or full (see `RetiredList`) it is released instead; command buffers
    # keep the buffers they use alive, so releasing is always safe.
    protected def retire(mtl : Void*, bytesize : Index) : Nil
      return if @retired.push(mtl, bytesize)
      ObjC.release(mtl)
      @profile.try { |profile| profile.frees += 1 }
    end

    private def idle? : Bool
      @command_buffer.null? && @in_flight.empty?
    end

    def upload(buffer : Buffer, data : Memory) : Nil
      flush
      super
    end

    def download(buffer : Buffer, data : Memory) : Nil
      flush
      super
    end

    def map(buffer : Buffer) : Memory?
      flush
      own(buffer).memory
    end

    # Copies *bytes* into a new Metal buffer; a file mapping cannot be handed to the GPU.
    def adopt(memory : Memory, owner : MappedFile) : Buffer
      alloc(memory.size).tap { |buffer| upload(buffer, memory) }
    end

    def sync : Nil
      flush
    end

    # Metal kernels compute each element independently of the shape around it, and
    # so do the host kernels that run the ops not yet ported.
    def shape_invariant? : Bool
      true
    end

    def execute(node : Node, output : Buffer) : Nil
      profile = @profile
      start = Time.instant if profile
      if encode(node, metal(output))
        @gpu_ops += 1
        if profile && start
          profile.encode += (Time.instant - start).total_seconds
          flush(profile_label(node, profile)) if profile.per_kernel?
        end
      else
        flush
        start = Time.instant if profile
        super
        @host_ops += 1
        profile.add_host_op("#{node.op} #{node.dtype}", (Time.instant - start).total_seconds) if profile && start
      end
    end

    # Encodes *node* as GPU work and returns true, or returns false when it has no
    # Metal kernel: an op not yet ported, a dtype other than `F32`, `BF16` or
    # `F16`, a block-format source, a view of more than 8 dimensions, or a view
    # `Unview` cannot invert.
    private def encode(node : Node, output : MetalBuffer) : Bool
      return encode_float16(node, output) if node.float16?
      return encode_blocks(node, output) if node.reads_blocks?
      return false unless node.gpu_eligible?(MAX_DIMS)
      encode_f32(node, output)
    end

    # Encodes an `F32` node, as `#encode` does.
    private def encode_f32(node : Node, output : MetalBuffer) : Bool
      case node.op
      when Op::Sum, Op::Max                                then encode_reduce(node, output)
      when Op::Cat                                         then encode_cat(node, output)
      when Op::Write, Op::WriteRows                        then encode_write(node, output)
      when Op::Gather, Op::ScatterAdd, Op::Pick, Op::Place then encode_rows(node, output)
      when Op::Unview                                      then return encode_unview(node, output)
      when Op::MatMul                                      then encode_matmul(node, output)
      when Op::Kernel, Op::Dropout, Op::Rope               then encode_pointwise(node, output)
      when Op::CrossEntropy, Op::CrossEntropyGrad          then encode_cross_entropy(node, output)
      when Op::Attention, Op::RaggedAttention, Op::BandStats, Op::BandAttention, Op::BandRowGrad, Op::BandQueryGrad,
           Op::BandKeyValueGrad, Op::FlashAttention
        encode_attention(node, output)
      when Op::Softmax, Op::SoftmaxGrad, Op::LogSoftmax, Op::LogSoftmaxGrad, Op::LayerNorm, Op::LayerNormGrad, Op::RMSNorm then encode_row_op(node, output)
      else                                                                                                                      return encode_elementwise(node, output)
      end
      true
    end

    # Encodes a node that makes or reads `BF16` or `F16` values and returns
    # true, or returns false when it has no kernels. `Convert` has its own
    # kernels, and the ops that only move elements move their bits. `MatMul`
    # and the ops `#native_float16?` accepts read and write 16-bit values in
    # their kernels, which compute in `F32` as for `F32` operands and round each
    # result once. Every other op widens its 16-bit sources to `F32` copies,
    # runs its `F32` kernels, and rounds its result once, as the host does.
    private def encode_float16(node : Node, output : MetalBuffer) : Bool
      return false unless node.srcs.all? { |src| src.ndim <= MAX_DIMS }
      return encode_f32(node, output) if native_float16?(node)
      case node.op
      when Op::Convert
        src = node.srcs.first
        dispatch("convert_#{kind(src.dtype)}_#{kind(node.dtype)}", node.size, [mtl(src), output.mtl], [view_args(src.view), u32(node.size)])
      when Op::Copy
        src = node.srcs.first
        dispatch("copy_into_u16", node.size, [mtl(src), output.mtl], [view_args(src.view), view_args(View.contiguous(node.shape)), u32(node.size)])
      when Op::Cat       then encode_cat(node, output, "copy_into_u16")
      when Op::Write     then encode_write(node, output, "copy_into_u16")
      when Op::WriteRows then encode_write_rows(node, output, "write_rows_u16")
      when Op::Gather    then encode_rows(node, output, "gather_u16")
      when Op::MatMul    then encode_matmul(node, output)
      else                    return encode_widened(node, output)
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
    private def encode_widened(node : Node, output : MetalBuffer) : Bool
      temps = [] of MetalBuffer
      srcs = node.srcs.map { |src| src.dtype.float16? ? widen(src, temps) : src }
      target = node.dtype.float16? ? temp(node.size, temps) : output
      encoded = encode(node.with(srcs, node.dtype.float16? ? DType::F32 : node.dtype), target)
      narrow(target, output, node) if encoded && node.dtype.float16?
      temps.each(&.release)
      encoded
    end

    # Returns *src* read from an `F32` copy of its node's buffer, through the
    # same view; the copy is added to *temps*.
    private def widen(src : Tensor, temps : Array(MetalBuffer)) : Tensor
      node = src.node
      wide = temp(node.size, temps)
      dispatch("convert_#{kind(node.dtype)}_f32", node.size, [mtl(src), wide.mtl], [view_args(View.contiguous(node.shape)), u32(node.size)])
      Tensor.new(Node.new(wide, node.shape, DType::F32, self), src.view)
    end

    # Rounds *wide*, *node*'s result in `F32`, into *output* in *node*'s dtype.
    private def narrow(wide : MetalBuffer, output : MetalBuffer, node : Node) : Nil
      dispatch("convert_f32_#{kind(node.dtype)}", node.size, [wide.mtl, output.mtl], [view_args(View.contiguous(node.shape)), u32(node.size)])
    end

    # Returns a buffer for *count* `F32` values, added to *temps*, which are
    # released once their kernels are encoded: a released buffer goes back to
    # the pool only when no GPU work is pending.
    private def temp(count : Int32, temps : Array(MetalBuffer)) : MetalBuffer
      alloc(DType::F32.bytes_for(Math.max(count, 1))).as(MetalBuffer).tap { |buffer| temps << buffer }
    end

    # Returns the suffix of the kernels for *dtype*'s elements.
    private def kind(dtype : DType) : String
      dtype.to_s.downcase
    end

    # The elementwise primitives: one thread per element. Returns false for an op
    # with no elementwise kernel.
    private def encode_elementwise(node : Node, output : MetalBuffer) : Bool
      srcs = node.srcs
      name = srcs.size == 2 ? BINARY[node.op]? : UNARY[node.op]?
      return false unless name
      dispatch("#{name}_#{kind(node.dtype)}", node.size, srcs.map { |src| mtl(src) } << output.mtl,
        srcs.map { |src| elementwise_view_args(src.view) } << u32(node.size))
      true
    end

    # Sum and Max, folding each output's run of the source permuted so the reduced
    # axis is last: one threadgroup per output, with a thread per chunk of the run
    # up to `REDUCE_THREADS`, or one thread per output when the run is one chunk.
    private def encode_reduce(node : Node, output : MetalBuffer) : Nil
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
      walk = u32(node.axis || view.dense? || view.constant? ? 1 : 0)
      if chunks <= 1
        dispatch("#{name}_short_f32", node.size, [mtl(src), output.mtl], [view_args(view), u32(run), u32(node.size), walk])
      elsif node.op == Op::Max
        dispatch_groups("max_f32", {node.size, 1}, {Math.min(chunks, REDUCE_THREADS), 1}, [mtl(src), output.mtl], [view_args(view), u32(run), walk])
      else
        spans = (chunks + SPAN_CHUNKS - 1) // SPAN_CHUNKS
        target = spans > 1 ? scratch(4_i64 * node.size * spans).mtl : output.mtl
        dispatch_groups("sum_f32", {node.size * spans, 1}, {Math.min(chunks, REDUCE_THREADS), 1}, [mtl(src), target],
          [view_args(view), u32(run), walk, u32(spans)])
        fold_spans(target, output, spans, node.size)
      end
    end

    # MatMul, divided as `#matmul_mode` says.
    #
    # `Split` and `Atomic` launch one threadgroup per output row and block of
    # `COLS` columns, with `SLICES` threads per column, each summing chunks of `k`.
    # `Tiled` launches one threadgroup per block of `#matmul_tile` outputs of each
    # batch matrix, with a thread per `TILE_PATCH` x `TILE_PATCH` patch.
    private def encode_matmul(node : Node, output : MetalBuffer) : Nil
      a, b, bias = node.srcs[0], node.srcs[1], node.srcs[2]?
      kind = matmul_kind(node)
      m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
      dims = Slice[m.to_u32, k.to_u32, n.to_u32, bias ? 1_u32 : 0_u32].to_unsafe_bytes
      # Without a bias, the output stands in for it, unread.
      buffers = [mtl(a), mtl(b), output.mtl, bias ? mtl(bias) : output.mtl]
      constants = [view_args(a.view), view_args(b.view), dims]
      return if node.size == 0
      mode = resolved_mode(node, m, k, n)
      mode = MatMulMode::Split if mode.atomic? && kind != "f32"
      case mode
      in .serial?
        dispatch("matmul_#{kind}", node.size, buffers, constants << u32(node.size))
      in .tiled_two_pass?
        encode_tiled_two_pass(node, output, m, k, n)
      in .tiled?
        rows, cols = matmul_tile.block
        groups = {(n + cols - 1) // cols, (m + rows - 1) // rows, node.size // (m * n)}
        dispatch_groups(matmul_tile.kernel(kind), groups, {cols // TILE_PATCH, rows // TILE_PATCH}, buffers, constants)
      in .split?, .auto?
        dispatch_groups("matmul_split_#{kind}", {(n + COLS - 1) // COLS, node.size // n}, {COLS, SLICES}, buffers, constants)
      in .atomic?
        raise DeviceError.new("atomic matmul needs Metal 3") unless @pipelines.has_key?("matmul_atomic_f32")
        # The atomic adds start from the bias, or from zero.
        if bias
          dispatch("copy_into_f32", node.size, [mtl(bias), output.mtl], [view_args(bias.view.expand(node.shape)), view_args(View.contiguous(node.shape)), u32(node.size)])
        else
          dispatch("fill_zero_f32", node.size, [output.mtl], [u32(node.size)])
        end
        dispatch_groups("matmul_atomic_f32", {(n + COLS - 1) // COLS, node.size // n}, {COLS, SLICES}, buffers.first(3), constants)
      end
    end

    # Returns `#matmul_mode`, or for `Auto` the mode it picks for a product.
    private def resolved_mode(node : Node, m : Int32, k : Int32, n : Int32) : MatMulMode
      return matmul_mode unless matmul_mode.auto?
      return MatMulMode::Split if m < TILED_ROWS
      two_pass?(node, m, k, n) ? MatMulMode::TiledTwoPass : MatMulMode::Tiled
    end

    # Returns true when a product has fewer than `TWO_PASS_BLOCKS` blocks of
    # 64 x 64 outputs and at least `TWO_PASS_CHUNKS` chunks of `k`.
    private def two_pass?(node : Node, m : Int32, k : Int32, n : Int32) : Bool
      blocks = (n + 63) // 64 * ((m + 63) // 64) * (node.size // (m * n))
      blocks < TWO_PASS_BLOCKS && (k + 63) // 64 >= TWO_PASS_CHUNKS
    end

    # TiledTwoPass: one threadgroup per 64 x 64 outputs of each batch matrix and
    # run of chunks of `k`, then one thread per output.
    # Returns the suffix of a product's kernels: its operands' kind, then
    # `_f32` when 16-bit operands make an `F32` result.
    private def matmul_kind(node : Node) : String
      operands = node.srcs.first.dtype
      node.dtype == operands ? kind(operands) : "#{kind(operands)}_f32"
    end

    private def encode_tiled_two_pass(node : Node, output : MetalBuffer, m : Int32, k : Int32, n : Int32) : Nil
      a, b, bias = node.srcs[0], node.srcs[1], node.srcs[2]?
      chunks = (k + 63) // 64
      blocks = {(n + 63) // 64, (m + 63) // 64, node.size // (m * n)}
      wanted = (TWO_PASS_GROUPS // blocks.product).clamp(1, Math.max(chunks, 1))
      run = Math.max((chunks + wanted - 1) // wanted, 1)
      runs = (chunks + run - 1) // run
      scratch = scratch(node.size * chunks * 4)
      dims = Slice[m.to_u32, k.to_u32, n.to_u32, run.to_u32].to_unsafe_bytes
      if runs > 0
        dispatch_groups("matmul_tiled_chunks_64x64_#{kind(a.dtype)}", {blocks[0], blocks[1], blocks[2] * runs}, {64 // TILE_PATCH, 64 // TILE_PATCH},
          [mtl(a), mtl(b), scratch.mtl], [view_args(a.view), view_args(b.view), dims])
      end
      sums = Slice[m.to_u32, k.to_u32, n.to_u32, bias ? 1_u32 : 0_u32].to_unsafe_bytes
      dispatch("matmul_chunk_sums_#{matmul_kind(node)}", node.size, [scratch.mtl, output.mtl, bias ? mtl(bias) : output.mtl], [sums, u32(node.size)])
    end

    # Encodes an op that reads a block-format tensor and returns true, or false
    # for one with no kernel: `BlockMatMul`, as a pass that quantises each block
    # of the activations and then, as `#block_mode` says, one threadgroup per
    # `BLOCK_TILE` x `BLOCK_TILE` outputs, one SIMD group per output,
    # `BLOCK_GROUPS` to a threadgroup, or one thread per output; and `Gather`,
    # one thread per output element.
    private def encode_blocks(node : Node, output : MetalBuffer) : Bool
      return false unless node.dtype.f32? && node.srcs.all? { |src| src.ndim <= MAX_DIMS }
      case node.op
      when Op::BlockMatMul
        encode_block_matmul(node, output)
      when Op::Gather
        table, ids = node.srcs
        rows, width = table.shape
        buffers = [mtl(table), mtl(ids), output.mtl, errors.mtl]
        dispatch("gather_blocks_f32", node.size, buffers, [blocks_args(table), view_args(ids.view), u32(width), i32(rows), u32(node.size)])
      else
        return false
      end
      true
    end

    # BlockMatMul: a pass that quantises the activations, then the product as
    # `#block_mode` says. `Unordered`, for measurement, gives each SIMD group 4
    # outputs from `LANE_GROUPED_FROM` outputs and 1 below, unless
    # `TENSOMITE_LANE_OUTPUTS` says otherwise. The lanes kernel reads a byte at a
    # time: wider reads and grouped outputs in block order were slower on the
    # M5 Pro (Decision CX).
    private def encode_block_matmul(node : Node, output : MetalBuffer) : Nil
      return if node.size == 0
      x, w, bias = node.srcs[0], node.srcs[1], node.srcs[2]?
      n, k = w.shape
      rows = node.size // n
      blocks = x.size // DType.block_size
      scratch = encode_quantize(x, rows, blocks, halves: w.dtype.q4_k?)
      dims = Slice[n.to_u32, k.to_u32, bias ? 1_u32 : 0_u32].to_unsafe_bytes
      buffers = [metal(w.node.buffer!), scratch, scratch, scratch, output, bias ? metal(bias.node.buffer!) : output]
      offsets, constants = [0, 0, blocks * 4, blocks * 8, 0, 0], [blocks_args(w), dims, u32(node.size)]
      if block_mode.unordered? && !w.dtype.q4_k? && w.dtype.bytes_for(w.view.offset).even?
        per = BlockMatMulMode.lane_outputs(node.size >= LANE_GROUPED_FROM ? 4 : 1)
        groups = (node.size + BLOCK_GROUPS * per - 1) // (BLOCK_GROUPS * per)
        dispatch_groups_at("block_matmul_unordered_f32", groups, 32 * BLOCK_GROUPS, buffers, offsets, constants + [u32(per)])
      elsif block_mode.tiles?(rows, node.size, *least_tiled(rows, node.size)) && tiles_fit? && w.dtype.bytes_for(w.view.offset).even?
        kernel, threads, tall = tile_kernel(w.dtype, rows)
        dispatch_groups_at(kernel, {tiles(n), (rows + tall - 1) // tall}, threads, buffers, offsets, constants)
      elsif block_mode.lanes?(rows, node.size)
        groups = (node.size + BLOCK_GROUPS - 1) // BLOCK_GROUPS
        dispatch_groups_at(lanes_kernel(w, k), groups, 32 * BLOCK_GROUPS, buffers, offsets, constants)
      else
        dispatch_at("block_matmul_f32", node.size, buffers, offsets, constants)
      end
    end

    # Encodes the pass that quantises *x*, of *rows* rows and *blocks* blocks, and
    # returns the scratch buffer it fills: each block's scale, then its d·Σq, then
    # the quantised activations. With *halves*, for `Q4_K` weights, the scales are
    # of each 128 values, and the sums whole numbers of 16 bits, then the same
    # split into bytes, in the room of 32-bit ones. The matrix units
    # read `UNIT_ROWS` rows at a time, so there is room for whole ones at the end.
    private def encode_quantize(x : Tensor, rows : Int32, blocks : Int32, halves : Bool) : MetalBuffer
      row_bytes = (x.size // rows).to_i64
      scratch = scratch(blocks * 8_i64 + (rows + UNIT_ROWS - 1) // UNIT_ROWS * UNIT_ROWS * row_bytes)
      name, threads = halves ? {"quantize_halves_q8_f32", blocks * 8} : {"quantize_rows_q8_f32", x.size}
      dispatch_at(name, threads, [metal(x.node.buffer!), scratch, scratch, scratch],
        [0, 0, blocks * 4, blocks * 8], [view_args(x.view), u32(blocks)])
      @profile.try { |profile| flush(quantize_label(x, profile)) if profile.per_kernel? }
      scratch
    end

    # Returns the fewest rows and outputs that `Auto` gives tiles, for a product
    # of *rows* rows and *outputs* outputs in all. A product too small for the
    # matrix units does not build their kernels.
    private def least_tiled(rows : Int32, outputs : Int32) : {Int32, Int32}
      units = rows >= BLOCK_UNITS_ROWS && outputs >= BLOCK_UNITS_OUTPUTS && matrix_units?
      units ? {BLOCK_UNITS_ROWS, BLOCK_UNITS_OUTPUTS} : {BLOCK_TILED_ROWS, BLOCK_TILED_OUTPUTS}
    end

    # Returns the kernel that multiplies *rows* rows of tiles by weights of
    # *format*, the threads of each of its threadgroups, and a tile's rows.
    private def tile_kernel(format : DType, rows : Int32) : {String, {Int32, Int32}, Int32}
      side = BLOCK_TILE // TILE_PATCH
      return {format.q4_k? ? "block_matmul_tiled_q4_k" : "block_matmul_tiled_f32", {side, side}, BLOCK_TILE} if block_mode.tiled? || !matrix_units?
      threads = format.q4_k? && rows > BLOCK_TILE ? MOST_UNIT_THREADS : UNIT_THREADS
      {UNITS_KERNELS[format], {threads, 1}, threads // 32 * UNIT_ROWS}
    end

    # Returns the tiles that cover *outputs* outputs.
    private def tiles(outputs : Int32) : Int32
      (outputs + BLOCK_TILE - 1) // BLOCK_TILE
    end

    # Returns true when the GPU can run a tile's threads in one threadgroup.
    private def tiles_fit? : Bool
      limit = ObjC.send(UInt64, @pipelines["block_matmul_tiled_f32"], "maxTotalThreadsPerThreadgroup")
      limit >= (BLOCK_TILE // TILE_PATCH) ** 2
    end

    # Returns the lanes kernel `#block_mode` names for a product by *w*, whose
    # rows hold *k* values: `Stream` and `StreamActivations` fall back to
    # `Loads` unless each row and its offset are whole 16-byte words. `Q4_K` has
    # a lanes kernel of its own, and none for `Loads`.
    private def lanes_kernel(w : Tensor, k : Int32) : String
      mode = block_mode
      lanes = w.dtype.q4_k? ? "block_matmul_lanes_q4_k" : "block_matmul_lanes_f32"
      return lanes unless mode.loads? || mode.stream? || mode.stream_activations?
      words = (w.dtype.bytes_for(k) % 16).zero? && (w.dtype.bytes_for(w.view.offset) % 16).zero?
      return w.dtype.q4_k? ? lanes : "block_matmul_loads_f32" if mode.loads? || !words
      mode.stream? ? "block_matmul_stream_f32" : "block_matmul_stream_activations_f32"
    end

    # Returns the kernels' `Blocks` for a block-format tensor: its kind, the
    # bytes of a block, and the byte offset of the first row it views.
    private def blocks_args(tensor : Tensor) : Bytes
      kind = case tensor.dtype
             when .q8_0? then 0_u32
             when .q4_0? then 1_u32
             when .q4_1? then 2_u32
             else             3_u32
             end
      Slice[kind, tensor.dtype.block_bytes.to_u32, tensor.dtype.bytes_for(tensor.view.offset).to_u32].to_unsafe_bytes
    end

    # Returns a buffer of at least *bytesize* bytes for partial results.
    private def scratch(bytesize : Int) : MetalBuffer
      current = @scratch
      return current if current && current.bytesize >= bytesize
      @scratch = new_buffer(Math.max(bytesize, 4))
    end

    # Cat: one dispatch per source, copying it into its slice of the output.
    private def encode_cat(node : Node, output : MetalBuffer, name : String = "copy_into_f32") : Nil
      axis = node.axis || raise Error.new("cat needs an axis")
      out_view = View.contiguous(node.shape)
      start = 0
      node.srcs.each do |src|
        stop = start + src.shape[axis]
        region = out_view.slice(axis, start, stop)
        dispatch(name, src.size, [mtl(src), output.mtl], [view_args(src.view), view_args(region), u32(src.size)])
        start = stop
      end
    end

    # Write: one thread per element written, into the target's own buffer.
    private def encode_write(node : Node, output : MetalBuffer, name : String = "copy_into_f32") : Nil
      return encode_write_rows(node, output) if node.op.try(&.write_rows?)
      value = node.srcs.last
      region = node.source_view || raise Error.new("write needs a region")
      dispatch(name, value.size, [mtl(value), output.mtl], [view_args(value.view), view_args(region), u32(value.size)])
    end

    # WriteRows: one thread per element written.
    private def encode_write_rows(node : Node, output : MetalBuffer, name : String = "write_rows_f32") : Nil
      value, slots = node.srcs[1], node.srcs[2]
      dispatch(name, value.size, [mtl(value), mtl(slots), output.mtl],
        [view_args(value.view), view_args(slots.view), u32(node.shape[1]), u32(node.shape[2]), u32(node.shape[3]), u32(value.size)])
    end

    # Gather, one thread per output element, and ScatterAdd, one thread per output
    # element to zero it and then one per column, or for one column one per id.
    # Both report an id out of range through the error buffer (see `#flush`).
    # Pick and Place go to `#encode_pick`.
    private def encode_rows(node : Node, output : MetalBuffer, gather : String = "gather_f32") : Nil
      return encode_pick(node, output) if node.op.in?(Op::Pick, Op::Place)
      rows_src, ids = node.srcs
      rows, width = node.op == Op::Gather ? rows_src.shape : node.shape
      buffers = [mtl(rows_src), mtl(ids), output.mtl, errors.mtl]
      constants = [view_args(rows_src.view), view_args(ids.view), u32(width), i32(rows)]
      if node.op == Op::Gather
        dispatch(gather, node.size, buffers, constants << u32(node.size))
      else
        dispatch("fill_zero_f32", node.size, [output.mtl], [u32(node.size)])
        name, threads = width == 1 ? {"scatter_add_column_f32", ids.size} : {"scatter_add_f32", width}
        dispatch(name, threads, buffers, constants << u32(ids.size))
      end
    end

    # Pick, one thread per row, and Place, one thread per output element. Both
    # report an id out of range through the error buffer (see `#flush`).
    private def encode_pick(node : Node, output : MetalBuffer) : Nil
      src, ids = node.srcs
      columns = node.op == Op::Pick ? src.shape[1] : node.shape[1]
      ignore = node.ignore
      name = node.op == Op::Pick ? "pick_f32" : "place_f32"
      dispatch(name, node.size, [mtl(src), mtl(ids), output.mtl, errors.mtl],
        [view_args(src.view), view_args(ids.view), i32(columns), i32(ignore ? 1 : 0), i32(ignore || 0), u32(node.size)])
    end

    # With more than one span, folds *partial*'s span results into *output*, a
    # thread per row (see `fold_spans_f32`).
    private def fold_spans(partial : Void*, output : MetalBuffer, spans : Int32, rows : Int32) : Nil
      return unless spans > 1
      dispatch("fold_spans_f32", rows, [partial, output.mtl], [u32(spans), u32(rows)])
    end

    # Unview: one thread per output position, summing what the view reads from it,
    # or, when each position gathers more than `REDUCE_CHUNK` elements, threadgroups
    # of adjacent positions by threads folding their chunks as `Sum` does (see
    # `Tensomite.unview_block`).
    # Returns false for a view whose positions are not each read by a regular grid
    # of indices; see `#inverse_args`.
    private def encode_unview(node : Node, output : MetalBuffer) : Bool
      view = node.source_view || raise Error.new("unview needs a source view")
      return false unless view.ndim <= MAX_DIMS && (inverse = inverse_args(view))
      src = node.srcs.first
      count = View.repeats(view)
      if count > REDUCE_CHUNK
        across, down = Tensomite.unview_block(node.size, count, REDUCE_CHUNK, SPAN_CHUNKS, REDUCE_THREADS)
        spans = ((count + REDUCE_CHUNK - 1) // REDUCE_CHUNK + SPAN_CHUNKS - 1) // SPAN_CHUNKS
        target = spans > 1 ? scratch(4_i64 * node.size * spans).mtl : output.mtl
        dispatch_groups("unview_chunks_f32", {(node.size + across - 1) // across * spans, 1}, {across, down}, [mtl(src), target],
          [view_args(src.view), view_args(view), inverse, u32(count), u32(node.size), u32(spans)])
        fold_spans(target, output, spans, node.size)
      else
        dispatch("unview_f32", node.size, [mtl(src), output.mtl], [view_args(src.view), view_args(view), inverse, u32(node.size)])
      end
      true
    end

    # Returns the kernels' `Inverse` for *view*: the stride, size and row-major
    # stride of each dimension with a nonzero stride and more than one index,
    # largest stride first, then the size and row-major stride of the rest.
    #
    # Returns `nil` unless each of those strides exceeds the furthest the smaller
    # ones can reach together, which makes the decomposition of a position unique.
    # Every view tensomite builds satisfies it; overlapping views run on the host.
    private def inverse_args(view : View) : Bytes?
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
      args = Slice(Int32).new(2 + 5 * MAX_DIMS)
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
      args.to_unsafe_bytes
    end

    # Compiles the hand-written kernels and builds a compute pipeline for each.
    private def compile : Nil
      build(SOURCE, TYPED + OTHER + FLOAT16, OPTIONAL)
    end

    # Returns true when quantised products can run on the GPU's matrix units: it
    # has them (`#has_matrix_units?`) and their kernels build, which the first
    # call tries.
    getter?(matrix_units : Bool) { has_matrix_units? && build_matrix_units }

    # Returns true when the GPU has matrix units, as the M5 and later do.
    def has_matrix_units? : Bool
      {METAL4_FAMILY, M5_FAMILY}.all? { |family| ObjC.send(UInt8, @device, "supportsFamily:", family) != 0 }
    end

    # Why the matrix units' kernels did not build, once `#matrix_units?` has
    # tried, or `nil`. Products then run without them.
    getter matrix_units_error : String? = nil

    # Builds the matrix units' kernels; returns false when Metal cannot, or when
    # they would not run as `metal/matrix_units.metal` expects.
    private def build_matrix_units : Bool
      build(UNITS_SOURCE, UNITS_KERNELS.values, language: METAL_4)
      UNITS_KERNELS.each_value do |name|
        lanes = ObjC.send(UInt64, @pipelines[name], "threadExecutionWidth")
        most = ObjC.send(UInt64, @pipelines[name], "maxTotalThreadsPerThreadgroup")
        raise DeviceError.new("#{name} runs #{lanes} lanes and #{most} threads") if lanes != 32 || most < MOST_UNIT_THREADS
      end
      true
    rescue error : DeviceError
      @matrix_units_error = error.message
      false
    end

    # Compiles *source*, with fast math off, and adds a pipeline to the cache for
    # each function named in *names*, and in *optional* when the source has it.
    # Raises `DeviceError` with the compiler's message when the source does not
    # compile. *language* is a `MTLLanguageVersion`, or `nil` for the default.
    private def build(source : String, names : Array(String), optional = [] of String, language : UInt64? = nil) : Nil
      ObjC.autoreleasepool do
        options = ObjC.send(Pointer(Void), ObjC.send(Pointer(Void), ObjC.cls("MTLCompileOptions"), "alloc"), "init")
        ObjC.send(Nil, options, "setFastMathEnabled:", 0_u32)
        ObjC.send(Nil, options, "setLanguageVersion:", language) if language
        error = Pointer(Void*).malloc(1)
        library = ObjC.send(Pointer(Void), @device, "newLibraryWithSource:options:error:", ObjC.string(source), options, error)
        ObjC.release(options)
        raise DeviceError.new("cannot compile Metal kernels: #{ObjC.describe(error.value)}") if library.null?
        (names + optional).each do |name|
          function = ObjC.send(Pointer(Void), library, "newFunctionWithName:", ObjC.string(name))
          next if function.null? && optional.includes?(name)
          raise DeviceError.new("no Metal kernel #{name}") if function.null?
          pipeline = ObjC.send(Pointer(Void), @device, "newComputePipelineStateWithFunction:error:", function, error)
          ObjC.release(function)
          raise DeviceError.new("cannot build #{name}: #{ObjC.describe(error.value)}") if pipeline.null?
          @pipelines[name] = pipeline
        end
        ObjC.release(library)
      end
    end

    # Kernels from `Tensomite.kernel`, dropout and rotary embeddings, each one
    # thread per element.
    private def encode_pointwise(node : Node, output : MetalBuffer) : Nil
      case node.op
      when Op::Kernel  then encode_kernel(node, output)
      when Op::Dropout then encode_dropout(node, output)
      else
        x, cos, sin = node.srcs
        dispatch("rope_#{kind(node.dtype)}", node.size, [mtl(x), mtl(cos), mtl(sin), output.mtl],
          [view_args(x.view), view_args(cos.view), view_args(sin.view), u32(node.shape.last), u32(node.size)])
      end
    end

    # Fused attention: one threadgroup of `ATTENTION_THREADS`, or as many as its
    # kernel can run, per query row of a head.
    private def encode_attention(node : Node, output : MetalBuffer) : Nil
      return encode_ragged_attention(node, output) if node.op.try(&.ragged_attention?)
      return encode_band(node, output) if node.band
      q, k, v = node.srcs
      mask = node.srcs[3]?
      width = q.shape[-1]
      scale = node.scale || raise Error.new("attention needs a scale")
      name = "attention_#{kind(node.dtype)}"
      dispatch_groups(name, {q.size // width, 1}, {threads_within(name, ATTENTION_THREADS), 1},
        [mtl(q), mtl(k), mtl(v), mtl(mask || q), output.mtl],
        [view_args(q.view), view_args(k.view), view_args(v.view), view_args((mask || q).view), u32(q.shape[-2]),
         u32(k.shape[-2]), u32(width), u32(v.shape[-1]), Slice[scale].to_unsafe_bytes, u32(mask ? 1 : 0)])
    end

    # Returns *threads*, or half of them and so on until kernel *name* can run
    # that many in a threadgroup.
    private def threads_within(name : String, threads : Int32) : Int32
      most = ObjC.send(UInt64, @pipelines[name], "maxTotalThreadsPerThreadgroup")
      while threads > most
        threads //= 2
      end
      threads
    end

    # Band attention: a threadgroup of `BAND_THREADS` per `BAND_ROWS` query rows
    # of a batch matrix, or per `BAND_KEYS` keys for the keys' and values'
    # gradients. Every kernel takes q, k, v, the stats, g and the rows' sums,
    # as many as the op has, the rest standing in as q.
    private def encode_band(node : Node, output : MetalBuffer) : Nil
      op = node.op || raise Error.new("band attention needs an op")
      band = node.band || raise Error.new("band attention needs a band")
      scale = node.scale || raise Error.new("band attention needs a scale")
      srcs = Array.new(6) { |i| node.srcs[i]? || node.srcs[0] }
      q, k, v = srcs
      rows, positions = q.shape[-2], k.shape[-2]
      batches = q.shape[0...-2].product(1)
      groups = batches * (op.band_key_value_grad? ? (positions + BAND_KEYS - 1) // BAND_KEYS : (rows + BAND_ROWS - 1) // BAND_ROWS)
      window = band.window || -1
      dispatch_groups(BAND_KERNELS[op], {groups, 1}, {BAND_THREADS, 1}, srcs.map { |src| mtl(src) } + [output.mtl],
        srcs.map { |src| view_args(src.view) } + [u32(rows), u32(positions), u32(q.shape[-1]), u32(v.shape[-1]),
                                                  u32(band.length), Slice[window].to_unsafe_bytes,
                                                  Slice[scale].to_unsafe_bytes])
    end

    # Ragged attention: one threadgroup of `RAGGED_THREADS` per query of a head.
    private def encode_ragged_attention(node : Node, output : MetalBuffer) : Nil
      q, k, v, table = node.srcs
      scale = node.scale || raise Error.new("attention needs a scale")
      dispatch_groups("attention_ragged_#{kind(node.dtype)}", {q.shape[0] * q.shape[1], 1}, {RAGGED_THREADS, 1},
        [mtl(q), mtl(k), mtl(v), mtl(table), output.mtl],
        [view_args(q.view), view_args(k.view), view_args(v.view), view_args(table.view), u32(q.shape[1]), u32(k.shape[1]),
         u32(k.shape[2]), u32(q.shape[2]), u32(v.shape[3]), Slice[scale].to_unsafe_bytes])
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

    # Softmax, SoftmaxGrad, LogSoftmax, LogSoftmaxGrad, LayerNorm and LayerNormGrad: one threadgroup
    # per row, with a thread per chunk of the row up to `REDUCE_THREADS`; RMSNorm: one threadgroup
    # per row of `norm_threads` threads.
    private def encode_row_op(node : Node, output : MetalBuffer) : Nil
      n = node.shape.last
      rows = node.size // n
      threads = Math.min((n + REDUCE_CHUNK - 1) // REDUCE_CHUNK, REDUCE_THREADS)
      src = node.srcs.first
      case node.op
      when Op::RMSNorm
        weight = node.srcs[1]? || src
        epsilon = node.epsilon || raise Error.new("rmsnorm needs an epsilon")
        dispatch_groups("rmsnorm_#{kind(node.dtype)}", {rows, 1}, {Metal.norm_threads(n), 1}, [mtl(src), mtl(weight), output.mtl],
          [view_args(src.view), view_args(weight.view), u32(n), Slice[epsilon].to_unsafe_bytes, u32(node.srcs.size > 1 ? 1 : 0)])
      when Op::LayerNorm
        weight, bias = node.srcs[1], node.srcs[2]
        epsilon = node.epsilon || raise Error.new("layernorm needs an epsilon")
        dispatch_groups("layernorm_#{kind(node.dtype)}", {rows, 1}, {threads, 1}, [mtl(src), mtl(weight), mtl(bias), output.mtl],
          [view_args(src.view), view_args(weight.view), view_args(bias.view), u32(n), Slice[epsilon].to_unsafe_bytes])
      when Op::SoftmaxGrad, Op::LogSoftmaxGrad then encode_softmax_with(node, output, rows, threads)
      when Op::LayerNormGrad                   then encode_layernorm_grad(node, output, rows, threads)
      else
        if node.softmax_flags != 0
          encode_softmax_with(node, output, rows, threads)
        else
          name = "#{node.op == Op::Softmax ? "softmax" : "log_softmax"}_#{kind(node.dtype)}"
          dispatch_groups(name, {rows, 1}, {threads, 1}, [mtl(src), output.mtl], [view_args(src.view), u32(n)])
        end
      end
    end

    # Cross-entropy, or its scores' gradient: a threadgroup per row, with a
    # thread per chunk of the row up to `REDUCE_THREADS`, as a log-softmax runs.
    private def encode_cross_entropy(node : Node, output : MetalBuffer) : Nil
      grad = node.op == Op::CrossEntropyGrad
      g, scores, ids = grad ? node.srcs : {node.srcs[0], node.srcs[0], node.srcs[1]}
      rows, n = scores.shape
      return if rows == 0
      threads = Math.min((n + REDUCE_CHUNK - 1) // REDUCE_CHUNK, REDUCE_THREADS)
      ignore = node.ignore
      flags = [u32(n), i32(ignore ? 1 : 0), i32(ignore || 0)]
      if grad
        dispatch_groups("cross_entropy_grad_f32", {rows, 1}, {threads, 1}, [mtl(g), mtl(scores), mtl(ids), output.mtl, errors.mtl],
          [view_args(g.view), view_args(scores.view), view_args(ids.view)] + flags)
      else
        dispatch_groups("cross_entropy_f32", {rows, 1}, {threads, 1}, [mtl(scores), mtl(ids), output.mtl, errors.mtl],
          [view_args(scores.view), view_args(ids.view)] + flags)
      end
    end

    # A layer norm's gradient of its input, from g, x and the weight, or its
    # normalised input, from x alone, which stands in for g and the weight.
    private def encode_layernorm_grad(node : Node, output : MetalBuffer, rows : Int32, threads : Int32) : Nil
      x = node.srcs.size == 1 ? node.srcs[0] : node.srcs[1]
      g = node.srcs.size == 1 ? x : node.srcs[0]
      weight = node.srcs[2]? || x
      epsilon = node.epsilon || raise Error.new("layernorm needs an epsilon")
      dispatch_groups("layernorm_grad_f32", {rows, 1}, {threads, 1}, [mtl(g), mtl(x), mtl(weight), output.mtl],
        [view_args(g.view), view_args(x.view), view_args(weight.view), u32(node.shape.last), Slice[epsilon].to_unsafe_bytes,
         u32(node.srcs.size == 1 ? 0 : 1)])
    end

    # A softmax with a scale or mask, or a softmax's or log-softmax's gradient.
    # The second source, a mask or the forward op's output, is the first again
    # when there is none.
    private def encode_softmax_with(node : Node, output : MetalBuffer, rows : Int32, threads : Int32) : Nil
      src = node.srcs.first
      other = node.srcs[1]? || src
      name = case node.op
             when Op::Softmax        then "softmax_scaled_#{kind(node.dtype)}"
             when Op::LogSoftmaxGrad then "log_softmax_grad_f32"
             else                         "softmax_grad_f32"
             end
      dispatch_groups(name, {rows, 1}, {threads, 1}, [mtl(src), mtl(other), output.mtl],
        [view_args(src.view), view_args(other.view), u32(node.shape.last), Slice[node.scale || 1f32].to_unsafe_bytes,
         Slice[node.softmax_flags].to_unsafe_bytes])
    end

    # Dropout: one thread per element, hashing its position (see `Tensor#dropout`).
    private def encode_dropout(node : Node, output : MetalBuffer) : Nil
      mask = node.dropout || raise Error.new("dropout without a mask")
      src = node.srcs.first
      dispatch("dropout_f32", node.size, [mtl(src), output.mtl],
        [elementwise_view_args(src.view), u32(node.size), Slice[mask.seed, mask.stream, mask.threshold].to_unsafe_bytes,
         Slice[node.scale || 1f32].to_unsafe_bytes])
    end

    # Kernel: one thread per element, running the kernel's generated MSL, which is
    # compiled the first time the kernel runs on this device.
    private def encode_kernel(node : Node, output : MetalBuffer) : Nil
      kernel = node.kernel || raise Error.new("kernel node without a kernel")
      name = kernel.msl_name(node.dtype)
      build(PRELUDE + kernel.msl(node.dtype), [name]) unless @pipelines.has_key?(name)
      srcs = node.srcs
      dispatch(name, node.size, srcs.map { |src| mtl(src) } << output.mtl,
        srcs.map { |src| elementwise_view_args(src.view) } << u32(node.size))
    end

    # Encodes one dispatch of kernel *name* over *threads* threads, binding
    # *buffers* from index 0 and then *constants*, each copied into the command.
    private def dispatch(name : String, threads : Int32, buffers : Array(Void*), constants : Array(Bytes)) : Nil
      return if threads == 0
      pipeline = bind(name, buffers, constants)
      width = Math.min(ObjC.send(UInt64, pipeline, "maxTotalThreadsPerThreadgroup"), 256_u64)
      grid = StaticArray[threads.to_u64, 1_u64, 1_u64]
      group = StaticArray[width, 1_u64, 1_u64]
      ObjC.send(Nil, open_encoder, "dispatchThreads:threadsPerThreadgroup:", grid.to_unsafe, group.to_unsafe)
      dispatched
    end

    # Encodes one dispatch as `#dispatch` does, binding each of *buffers* from
    # its byte offset in *offsets*, so that parts of one buffer can be bound as
    # separate arguments.
    private def dispatch_at(name : String, threads : Int32, buffers : Array(MetalBuffer), offsets : Array(Int32), constants : Array(Bytes)) : Nil
      return if threads == 0
      pipeline = bind(name, buffers.map(&.mtl), constants, offsets)
      width = Math.min(ObjC.send(UInt64, pipeline, "maxTotalThreadsPerThreadgroup"), 256_u64)
      grid = StaticArray[threads.to_u64, 1_u64, 1_u64]
      group = StaticArray[width, 1_u64, 1_u64]
      ObjC.send(Nil, open_encoder, "dispatchThreads:threadsPerThreadgroup:", grid.to_unsafe, group.to_unsafe)
      dispatched
    end

    # Encodes one dispatch of *groups* threadgroups of *threads* threads, binding
    # each of *buffers* from its byte offset in *offsets*, as `#dispatch_at` does.
    private def dispatch_groups_at(name : String, groups : Int32, threads : Int32, buffers : Array(MetalBuffer),
                                   offsets : Array(Int32), constants : Array(Bytes)) : Nil
      dispatch_groups_at(name, {groups, 1}, {threads, 1}, buffers, offsets, constants)
    end

    # Encodes one dispatch over a 2-D grid of *groups* threadgroups, each of
    # *threads* threads, binding buffers from their offsets as `#dispatch_at` does.
    private def dispatch_groups_at(name : String, groups : {Int32, Int32}, threads : {Int32, Int32}, buffers : Array(MetalBuffer),
                                   offsets : Array(Int32), constants : Array(Bytes)) : Nil
      return if groups.any?(&.zero?)
      bind(name, buffers.map(&.mtl), constants, offsets)
      grid = StaticArray[groups[0].to_u64, groups[1].to_u64, 1_u64]
      group = StaticArray[threads[0].to_u64, threads[1].to_u64, 1_u64]
      ObjC.send(Nil, open_encoder, "dispatchThreadgroups:threadsPerThreadgroup:", grid.to_unsafe, group.to_unsafe)
      dispatched
    end

    # Encodes one dispatch of kernel *name* over a 2-D or 3-D grid of *groups*
    # threadgroups, each of *threads* threads, binding arguments as `#dispatch` does.
    private def dispatch_groups(name : String, groups : {Int32, Int32}, threads : {Int32, Int32},
                                buffers : Array(Void*), constants : Array(Bytes)) : Nil
      dispatch_groups(name, {groups[0], groups[1], 1}, threads, buffers, constants)
    end

    # :ditto:
    private def dispatch_groups(name : String, groups : {Int32, Int32, Int32}, threads : {Int32, Int32},
                                buffers : Array(Void*), constants : Array(Bytes)) : Nil
      return if groups.any?(&.zero?)
      bind(name, buffers, constants)
      grid = StaticArray[groups[0].to_u64, groups[1].to_u64, groups[2].to_u64]
      group = StaticArray[threads[0].to_u64, threads[1].to_u64, 1_u64]
      ObjC.send(Nil, open_encoder, "dispatchThreadgroups:threadsPerThreadgroup:", grid.to_unsafe, group.to_unsafe)
      dispatched
    end

    # Commits the open command buffer once it holds `#commit_every` dispatches.
    private def dispatched : Nil
      @encoded += 1
      commit if @encoded >= commit_every
    end

    # Ends and commits the open command buffer, if any, without waiting for it.
    private def commit : Nil
      return if @command_buffer.null?
      ObjC.send(Nil, @encoder, "endEncoding")
      ObjC.release(@encoder)
      ObjC.send(Nil, @command_buffer, "commit")
      @in_flight << @command_buffer
      @encoder = @command_buffer = Pointer(Void).null
      @encoded = 0
    end

    # Sets kernel *name*'s pipeline on the open encoder and binds its arguments;
    # returns the pipeline.
    private def bind(name : String, buffers : Array(Void*), constants : Array(Bytes), offsets : Array(Int32)? = nil) : Void*
      @profile.try { |profile| profile.dispatches += 1 }
      pipeline = @pipelines[name]
      encoder = open_encoder
      ObjC.send(Nil, encoder, "setComputePipelineState:", pipeline)
      buffers.each_with_index do |buffer, index|
        offset = offsets.try(&.[index].to_u64) || 0_u64
        ObjC.send(Nil, encoder, "setBuffer:offset:atIndex:", buffer, offset, index.to_u64)
      end
      constants.each_with_index(buffers.size) do |bytes, index|
        ObjC.send(Nil, encoder, "setBytes:length:atIndex:", bytes.to_unsafe.as(Void*), bytes.size.to_u64, index.to_u64)
      end
      pipeline
    end

    # Returns *view* laid out as the kernels' `View` struct.
    private def view_args(view : View) : Bytes
      args = Slice(Int32).new(3 + 2 * MAX_DIMS)
      args[0], args[1] = view.ndim, view.offset
      view.ndim.times do |dim|
        args[2 + dim] = view.shape[dim]
        args[2 + MAX_DIMS + dim] = view.strides[dim]
      end
      args[2 + 2 * MAX_DIMS] = view.dense? ? 1 : 0
      args.to_unsafe_bytes
    end

    # Returns *view* as `#view_args` does, for a kernel that reads it only through
    # `offset_of`: without the leading dimensions it repeats, which add nothing to
    # a position, so that a broadcast scalar needs no index arithmetic at all.
    private def elementwise_view_args(view : View) : Bytes
      skip = view.repeated_leading
      return view_args(view) if skip == 0
      args = Slice(Int32).new(3 + 2 * MAX_DIMS)
      args[0], args[1] = view.ndim - skip, view.offset
      (view.ndim - skip).times do |dim|
        args[2 + dim] = view.shape[skip + dim]
        args[2 + MAX_DIMS + dim] = view.strides[skip + dim]
      end
      args.to_unsafe_bytes
    end

    private def u32(value : Int32) : Bytes
      Slice[value.to_u32].to_unsafe_bytes
    end

    private def i32(value : Int32) : Bytes
      Slice[value].to_unsafe_bytes
    end

    private def mtl(tensor : Tensor) : Void*
      metal(tensor.node.buffer!).mtl
    end

    # Returns the open compute encoder, starting a command buffer when there is none.
    private def open_encoder : Void*
      if @encoder.null?
        ObjC.autoreleasepool do
          @command_buffer = ObjC.retain(ObjC.send(Pointer(Void), @queue, "commandBuffer"))
          @encoder = ObjC.retain(ObjC.send(Pointer(Void), @command_buffer, "computeCommandEncoder"))
        end
      end
      @encoder
    end

    # With a per-kernel profile, the label of *node*'s GPU time.
    private def profile_label(node : Node, profile : Profile) : String
      ProfileReport.label(node, profile.shapes?)
    end

    # With a per-kernel profile, the label of quantising *x*'s activations for a
    # quantised product, so that the product's own time and rate stand apart.
    private def quantize_label(x : Tensor, profile : Profile) : String
      profile.shapes? ? "Quantize Q8_0 [#{x.shape.join(',')}]" : "Quantize"
    end

    # Commits the open command buffer, if any, and waits for every command buffer
    # in flight, in order. Then it moves retired buffers into the pool, and raises
    # `ExecutionError` if the GPU reported a failure or a kernel reported an index
    # out of range.
    #
    # With a per-kernel profile, *label* names the op whose work the command
    # buffers hold, and their GPU time is recorded under it.
    private def flush(label : String? = nil) : Nil
      commit
      return if @in_flight.empty?
      in_flight, @in_flight = @in_flight, [] of Void*
      profile = @profile
      start = Time.instant
      in_flight.each { |command_buffer| ObjC.send(Nil, command_buffer, "waitUntilCompleted") }
      if profile
        profile.wait += (Time.instant - start).total_seconds
        profile.command_buffers += in_flight.size
        if label
          gpu = in_flight.sum { |done| ObjC.send(Float64, done, "GPUEndTime") - ObjC.send(Float64, done, "GPUStartTime") }
          profile.add_kernel(label, gpu)
        end
      end
      message = ObjC.autoreleasepool do
        in_flight.compact_map do |command_buffer|
          status = ObjC.send(UInt64, command_buffer, "status")
          ObjC.describe(ObjC.send(Pointer(Void), command_buffer, "error")) unless status == STATUS_COMPLETED
        end.first?
      end
      in_flight.each { |command_buffer| ObjC.release(command_buffer) }
      recycle_retired
      raise ExecutionError.new("Metal command buffer failed: #{message}") if message
      if (reports = @errors.try(&.memory.unsafe_slice_of(Int32))) && reports[0] != 0
        id, rows = reports[1], reports[2]
        reports.fill(0)
        raise ExecutionError.new("index #{id} out of range for #{rows} rows")
      end
    end

    # Moves the buffers retired while GPU work was pending into the pool.
    private def recycle_retired : Nil
      @retired.drain do |mtl, bytesize|
        release(mtl) unless buffer_pool.give(mtl, bytesize) { |dropped, _| release(dropped) }
      end
    end

    private def release(mtl : Void*) : Nil
      ObjC.release(mtl)
      @profile.try { |profile| profile.frees += 1 }
    end

    private def metal(buffer : Buffer) : MetalBuffer
      own(buffer).as?(MetalBuffer) || raise DeviceError.new("buffer is not a Metal buffer")
    end
  end
end
