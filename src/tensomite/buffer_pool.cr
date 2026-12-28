module Tensomite
  # Freed device memory kept for reuse, keyed by size in bytes.
  #
  # Devices give memory back when the collector finalizes a buffer, and take it
  # before allocating anew, so a loop that builds the same graph every step, such
  # as training or decoding, stops allocating once it is warm.
  #
  # A full pool makes room by dropping the sizes no longer asked for: those not
  # requested in the last `STALE` calls of `#take`. So memory left by one kind of
  # work, such as reading a long prompt, does not keep out that of the next.
  #
  # Finalizers can run on any thread, and in the middle of an allocation,
  # including one made by the pool itself. So the pool never waits: while one
  # caller is changing it, `#take` returns `nil` and `#give` returns false, and
  # the caller allocates, or frees the memory, instead.
  class BufferPool(T)
    # How many requests a size goes without before a full pool drops it: more
    # than a training step makes, so that a step needing more than the pool holds
    # keeps what it has.
    STALE = 16_384_i64

    # Free memory of one size, and when it was last requested, as a count of the
    # requests before it.
    private class Shelf(T)
      getter items = [] of T
      property requested : Int64

      def initialize(@requested : Int64)
      end
    end

    # The most bytes the pool holds; memory beyond it is left to be freed.
    getter limit : Int64

    # Bytes held now.
    getter held = 0_i64

    @free = {} of Index => Shelf(T)
    @requests = 0_i64
    # The number of requests before which no size can be stale.
    @next_sweep = 0_i64
    @lock = Atomic(Bool).new(false)
    @hits = Atomic(Int64).new(0)
    @misses = Atomic(Int64).new(0)

    def initialize(@limit : Int64)
    end

    # Allocations served from the pool.
    def hits : Int64
      @hits.get
    end

    # Allocations the pool could not serve.
    def misses : Int64
      @misses.get
    end

    # Returns memory of exactly *bytesize* bytes, or `nil` when none is free.
    def take(bytesize : Index) : T?
      memory = nil
      if lock
        begin
          @requests += 1
          shelf = @free[bytesize] ||= Shelf(T).new(@requests)
          shelf.requested = @requests
          if memory = shelf.items.pop?
            @held -= bytesize
          end
        ensure
          unlock
        end
      end
      (memory ? @hits : @misses).add(1)
      memory
    end

    # Keeps *memory* of *bytesize* bytes and returns true, or returns false when
    # the pool is busy or would exceed its limit. Yields memory it drops to make
    # room, with its size, for the caller to free.
    def give(memory : T, bytesize : Index, & : T, Index ->) : Bool
      return false if bytesize == 0 || !lock
      begin
        if @held + bytesize > limit
          sweep { |dropped, size| yield dropped, size }
          return false if @held + bytesize > limit
        end
        (@free[bytesize] ||= Shelf(T).new(@requests)).items << memory
        @held += bytesize
      ensure
        unlock
      end
      true
    end

    # :ditto:
    #
    # Memory it drops is left to the collector.
    def give(memory : T, bytesize : Index) : Bool
      give(memory, bytesize) { }
    end

    # Drops every size not requested in the last `STALE` requests, yielding its
    # memory. Does nothing until the size requested longest ago can be stale.
    private def sweep(& : T, Index ->) : Nil
      return if @requests < @next_sweep
      oldest = @requests
      @free.reject! do |bytesize, shelf|
        if @requests - shelf.requested < STALE
          oldest = Math.min(oldest, shelf.requested)
          next false
        end
        shelf.items.each { |memory| yield memory, bytesize }
        @held -= bytesize * shelf.items.size
        true
      end
      @next_sweep = oldest + STALE
    end

    private def lock : Bool
      @lock.compare_and_set(false, true)[1]
    end

    private def unlock : Nil
      @lock.set(false)
    end
  end
end

module Tensomite
  # Memory given back by finalizers, waiting for its device to move it into a
  # `BufferPool`.
  #
  # Finalizers run on any thread, and even in the middle of another finalizer:
  # an allocation can collect garbage and run them, on the same thread. So
  # `#push` never allocates and never waits. It stores into one of two fixed
  # buffers, and returns false when the list is busy or full; the caller then
  # frees the memory itself. `#drain` swaps the buffers and yields what the full
  # one holds.
  class RetiredList(T)
    @filling : Slice({T, Index})
    @draining : Slice({T, Index})

    def initialize(capacity : Int32 = 16384)
      @filling = Slice.new(Pointer({T, Index}).malloc(capacity), capacity)
      @draining = Slice.new(Pointer({T, Index}).malloc(capacity), capacity)
    end

    @count = 0
    @lock = Atomic(Bool).new(false)

    # Keeps *memory* of *bytesize* bytes and returns true, or returns false when
    # the list is busy or full.
    def push(memory : T, bytesize : Index) : Bool
      return false unless @lock.compare_and_set(false, true)[1]
      begin
        return false if @count == @filling.size
        @filling[@count] = {memory, bytesize}
        @count += 1
        true
      ensure
        @lock.set(false)
      end
    end

    # Yields the memory pushed since the last drain, with its size. Called from
    # the device's own thread only, and never from a finalizer.
    def drain(& : T, Index ->) : Nil
      return if @count == 0
      until @lock.compare_and_set(false, true)[1]
        Thread.yield
      end
      full, count = @filling, @count
      @filling, @draining = @draining, @filling
      @count = 0
      @lock.set(false)
      count.times do |i|
        memory, bytesize = full[i]
        yield memory, bytesize
      end
    end
  end
end
