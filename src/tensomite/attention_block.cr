module Tensomite
  # How a GPU divides fused attention (`Op::Attention`): each block of
  # *threads* threads answers *queries* query rows of one head together, reading
  # the head's keys and values once for them all. Every choice gives the same
  # bits.
  record AttentionBlock, queries : Int32, threads : Int32 do
    # The queries a block can take, and the most scores it holds.
    QUERIES = [4, 2, 1]
    SCORES  = Tensor::ATTENTION_POSITIONS

    # Returns the block for heads of *rows* queries over *positions* positions,
    # with values *value_width* wide.
    def self.for(rows : Int32, positions : Int32, value_width : Int32) : AttentionBlock
      return new(1, 128) if value_width <= 128
      new(QUERIES.find(1) { |queries| fits?(queries, rows, positions) }, 256)
    end

    # Returns true when blocks of *queries* divide *rows* evenly and hold their
    # scores over *positions*.
    def self.fits?(queries : Int32, rows : Int32, positions : Int32) : Bool
      rows % queries == 0 && queries * positions <= SCORES
    end

    # Returns the name of the kernel for these queries, without its dtype.
    def kernel : String
      queries == 1 ? "attention" : "attention_by_#{queries}"
    end
  end
end
