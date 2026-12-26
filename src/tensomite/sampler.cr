module Tensomite
  # Chooses a token from a row of logits.
  #
  # Greedy sampling takes the highest logit, the first on ties. Otherwise logits are
  # divided by the temperature, and one token is drawn from their softmax, cut in
  # this order, each cut keeping at least the likeliest token:
  #
  # 1. *top_k*, when positive, keeps that many of the likeliest tokens.
  # 2. *top_p*, below 1, keeps the fewest of the likeliest that hold at least that
  #    much of the probability left.
  # 3. *min_p*, above 0, keeps those at least that many times as likely as the
  #    likeliest.
  #
  # The generator is seeded, so a seed repeats a run.
  #
  # ```
  # Sampler.greedy.pick(logits)
  # Sampler.new(temperature: 0.8, top_k: 40, seed: 42).pick(logits)
  # Sampler.new(temperature: 0.7, top_p: 0.9, min_p: 0.05).pick(logits)
  # ```
  class Sampler
    getter temperature : Float64
    getter top_k : Int32
    getter top_p : Float64
    getter min_p : Float64

    # Returns a sampler that always picks the highest logit.
    def self.greedy : Sampler
      new(temperature: 0.0)
    end

    def initialize(@temperature : Float64 = 1.0, @top_k : Int32 = 0, seed : Int32 = 0,
                   @top_p : Float64 = 1.0, @min_p : Float64 = 0.0)
      raise ArgumentError.new("temperature must not be negative") if @temperature < 0
      raise ArgumentError.new("top_p must be from 0 to 1") unless 0 <= @top_p <= 1
      raise ArgumentError.new("min_p must be from 0 to 1") unless 0 <= @min_p <= 1
      @random = Random::PCG32.new(seed.to_u64)
    end

    # Returns the index of the chosen token.
    #
    # 1. Greedy: the first highest logit.
    # 2. Otherwise each of the `#candidates` weighs `exp((logit - highest) /
    #    temperature)`, summed in their order, and one draw from the generator
    #    walks them in that order. When nothing is cut, that is every token.
    def pick(logits : Array(Float32)) : Int32
      return logits.index!(logits.max) if temperature == 0
      return pick_among(candidates(logits), logits) if cuts?(logits)
      total = weigh(logits)
      draw = @random.rand * total
      @weights.each_with_index do |weight, token|
        draw -= weight
        return token if draw < 0
      end
      logits.size - 1
    end

    # Returns the tokens `#pick` draws from, the likeliest first and equal
    # logits by lower index: the first highest alone when greedy, and every
    # token when nothing is cut.
    def candidates(logits : Array(Float32)) : Array(Int32)
      return [logits.index!(logits.max)] if temperature == 0
      kept = top_p < 1 ? nucleus(logits) : top(logits, top_k > 0 ? Math.min(top_k, logits.size) : likely(logits))
      return kept if min_p == 0
      floor = floor(logits[kept.first])
      kept.truncate(0, kept.index { |token| logits[token] < floor } || kept.size)
    end

    # Returns true when `#pick` leaves out any kind of token.
    private def cuts?(logits : Array(Float32)) : Bool
      0 < top_k < logits.size || top_p < 1 || min_p > 0
    end

    private def weight(logit : Float32, highest : Float32) : Float64
      Math.exp((logit.to_f64 - highest) / temperature)
    end

    # Fills `@weights` with every token's weight and returns their sum.
    private def weigh(logits : Array(Float32)) : Float64
      highest = logits.max
      @weights.clear
      total = 0.0
      logits.each do |logit|
        weight = weight(logit, highest)
        @weights << weight
        total += weight
      end
      total
    end

    # Returns how many tokens *min_p* keeps.
    private def likely(logits : Array(Float32)) : Int32
      return logits.size if min_p == 0
      floor = floor(logits.max)
      logits.count { |logit| logit >= floor }
    end

    # Returns the logit of a token *min_p* times as likely as one of *highest*.
    private def floor(highest : Float32) : Float64
      highest.to_f64 + temperature * Math.log(min_p)
    end

    # Returns the fewest of the likeliest tokens, after *top_k*'s cut, that hold
    # *top_p* of the probability. Without *top_k*, it sorts only the likeliest
    # 64, then four times as many until they hold enough.
    private def nucleus(logits : Array(Float32)) : Array(Int32)
      limited = 0 < top_k < logits.size
      count = limited ? top_k : Math.min(64, logits.size)
      sorted = top(logits, count)
      highest = logits[sorted.first]
      total = limited ? sorted.sum { |token| weight(logits[token], highest) } : weigh(logits)
      loop do
        held = 0.0
        sorted.each_with_index do |token, rank|
          held += weight(logits[token], highest)
          return sorted.first(rank + 1) if held >= top_p * total
        end
        return sorted if limited || sorted.size == logits.size
        sorted = top(logits, Math.min(sorted.size * 4, logits.size))
      end
    end

    @weights = [] of Float64
    @heap = [] of Int32

    private def pick_among(candidates : Array(Int32), logits : Array(Float32)) : Int32
      highest = logits[candidates.first].to_f64
      @weights.clear
      total = 0.0
      candidates.each do |token|
        weight = Math.exp((logits[token] - highest) / temperature)
        @weights << weight
        total += weight
      end
      draw = @random.rand * total
      candidates.each_with_index do |token, rank|
        draw -= @weights[rank]
        return token if draw < 0
      end
      candidates.last
    end

    # Returns the indices of the *count* highest logits, highest first, equal
    # logits by lower index: a min-heap of the best so far, whose root is the
    # one a better logit replaces.
    private def top(logits : Array(Float32), count : Int32) : Array(Int32)
      heap = @heap
      heap.clear
      logits.each_index do |token|
        if heap.size < count
          heap << token
          sift_up(heap, heap.size - 1, logits)
        elsif better?(token, heap[0], logits)
          heap[0] = token
          sift_down(heap, 0, logits)
        end
      end
      heap.sort { |a, b| better?(a, b, logits) ? -1 : (better?(b, a, logits) ? 1 : 0) }
    end

    private def better?(a : Int32, b : Int32, logits : Array(Float32)) : Bool
      logits[a] > logits[b] || (logits[a] == logits[b] && a < b)
    end

    private def sift_up(heap : Array(Int32), at : Int32, logits : Array(Float32)) : Nil
      while at > 0
        parent = (at - 1) // 2
        break unless better?(heap[parent], heap[at], logits)
        heap.swap(parent, at)
        at = parent
      end
    end

    private def sift_down(heap : Array(Int32), at : Int32, logits : Array(Float32)) : Nil
      loop do
        worst = at
        {2 * at + 1, 2 * at + 2}.each do |child|
          worst = child if child < heap.size && better?(heap[worst], heap[child], logits)
        end
        break if worst == at
        heap.swap(worst, at)
        at = worst
      end
    end
  end
end
