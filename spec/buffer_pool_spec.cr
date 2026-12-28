require "./spec_helper"

describe BufferPool do
  it "returns memory of exactly the size given back" do
    pool = BufferPool(Bytes).new(1 << 20)
    memory = Bytes.new(16)
    pool.give(memory, 16).should be_true
    pool.take(8).should be_nil
    pool.take(16).should eq memory
    pool.take(16).should be_nil
    {pool.hits, pool.misses, pool.held}.should eq({1, 2, 0})
  end

  it "declines memory beyond its limit, and empty memory" do
    pool = BufferPool(Bytes).new(24)
    pool.give(Bytes.new(16), 16).should be_true
    pool.give(Bytes.new(16), 16).should be_false
    pool.give(Bytes.new(0), 0).should be_false
    pool.held.should eq 16
  end

  it "makes room by dropping sizes no longer requested" do
    pool = BufferPool(Bytes).new(48)
    old = Array.new(2) { Bytes.new(16) }
    pool.take(16)
    old.each { |memory| pool.give(memory, 16).should be_true }
    dropped = [] of {Bytes, Index}
    give = -> { pool.give(Bytes.new(24), 24) { |memory, size| dropped << {memory, size} } }

    (BufferPool::STALE - 1).times { pool.take(24) }
    give.call.should be_false
    pool.take(24)
    give.call.should be_true
    dropped.should eq old.map { |memory| {memory, 16_i64} }
    pool.held.should eq 24
    pool.take(16).should be_nil
    pool.take(24).should_not be_nil
    pool.held.should eq 0
  end

  it "keeps what a loop needing more than it holds asks for every time" do
    pool = BufferPool(Int32).new(100)
    pool.take(60)
    pool.take(80)
    pool.give(1, 60).should be_true
    (BufferPool::STALE).times do
      pool.take(60).should eq 1
      pool.take(80).should be_nil
      pool.give(1, 60).should be_true
      pool.give(2, 80).should be_false
    end
  end
end

describe RetiredList do
  it "yields what was pushed, in order, and refuses more than it holds" do
    list = RetiredList(Int32).new(2)
    list.push(7, 4).should be_true
    list.push(8, 8).should be_true
    list.push(9, 12).should be_false
    drained = [] of {Int32, Index}
    list.drain { |memory, bytesize| drained << {memory, bytesize} }
    drained.should eq [{7, 4}, {8, 8}]
  end

  it "keeps what is pushed while it drains for the next drain" do
    list = RetiredList(Int32).new(4)
    list.push(1, 4)
    first = [] of Int32
    list.drain do |memory, _|
      first << memory
      list.push(2, 4).should be_true
    end
    second = [] of Int32
    list.drain { |memory, _| second << memory }
    {first, second}.should eq({[1], [2]})
  end
end

describe HostDevice do
  it "reuses the memory of collected buffers" do
    device = CPU.new
    20.times { (Tensor.from(f32(1, 2, 3, 4), [4], device) * 2).realize }
    5.times { GC.collect }
    hits = device.pool.hits
    20.times { (Tensor.from(f32(1, 2, 3, 4), [4], device) * 2).to_a(Float32).should eq f32(2, 4, 6, 8) }
    device.pool.hits.should be > hits
  end
end
