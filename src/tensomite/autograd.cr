module Tensomite
  # Returns the gradient of *loss*, a one-element tensor, with respect to each of
  # *params*, as lazy tensors of the params' shapes.
  #
  # The gradients are a graph built from the unrealised graph of *loss*, so
  # realising them runs the forward ops they need too. Realise *loss* and the
  # gradients together, or *loss* after calling `grad`: once a node is realised its
  # sources are gone, and `grad` raises `Error` when it meets one. Use
  # `Tensor#detach` to make an intermediate result a constant.
  #
  # A param the loss does not depend on gets a gradient of zeros.
  #
  # ```
  # w = Tensor.from([1.0_f32, 2.0_f32], [2])
  # loss = (w * w).sum
  # Tensomite.grad(loss, [w]).first.to_a(Float32) # => [2.0, 4.0]
  # ```
  def self.grad(loss : Tensor, params : Array(Tensor)) : Array(Tensor)
    Tensor.grad(loss, params)
  end

  struct Tensor
    # See `Tensomite.grad`.
    #
    # 1. Lists the nodes of the graph in topological order, stopping at leaves.
    # 2. Marks the nodes that lead to a param; only these receive gradients.
    # 3. Seeds the loss node with ones, then walks the order backwards. Each node's
    #    accumulated gradient, in the node's shape, is turned into one gradient per
    #    marked source by the op's chain rule, and added to that source's node. The
    #    nodes a chain rule builds are in the scope of the node it differentiates.
    # 4. Reads each param's gradient through the param's view of its node.
    def self.grad(loss : Tensor, params : Array(Tensor)) : Array(Tensor)
      raise ShapeError.new("grad needs a one-element loss, not #{loss.shape}") unless loss.size == 1
      raise DTypeError.new("grad needs a float loss, not #{loss.dtype}") unless loss.dtype.float?
      order = graph_order(loss.node)
      wanted = params.map(&.node).to_set
      needed = Set(Node).new
      order.each do |node|
        needed << node if wanted.includes?(node) || node.srcs.any? { |src| needed.includes?(src.node) }
      end
      grads = {} of Node => Tensor
      if needed.includes?(loss.node)
        accumulate(grads, loss, full(loss.shape, 1, loss.dtype, loss.device))
      end
      order.reverse_each do |node|
        next unless (g = grads[node]?) && node.op
        Scope.within(node.scope) do
          backward(node, g).each_with_index do |src_grad, i|
            src = node.srcs[i]
            accumulate(grads, src, src_grad) if src_grad && needed.includes?(src.node)
          end
        end
      end
      params.map do |param|
        g = grads[param.node]? || zeros(param.node.shape, param.dtype, param.device)
        through(g, param.view)
      end
    end

    # Returns the nodes *root* depends on, sources before the nodes that use them.
    private def self.graph_order(root : Node) : Array(Node)
      order = [] of Node
      seen = Set(Node).new
      stack = [{root, false}]
      while entry = stack.pop?
        node, expanded = entry
        if expanded
          order << node
        elsif seen.add?(node)
          if node.realized? && node.op
            raise Error.new("grad met a realised #{node.op} node, whose sources are gone; " \
                            "call grad before realising, or detach constants")
          end
          stack << {node, true}
          node.srcs.reverse_each { |src| stack << {src.node, false} }
        end
      end
      order
    end

    # Adds *g*, the gradient of *src* in src's shape, to the gradient of src's node.
    private def self.accumulate(grads : Hash(Node, Tensor), src : Tensor, g : Tensor) : Nil
      node = src.node
      g = src.view.contiguous? && src.size == node.size ? g.reshape(node.shape) : src.unview(g)
      grads[node] = (existing = grads[node]?) ? existing + g : g
    end

    # Returns *g*, in the shape of the node it was computed for, read through *view*.
    private def self.through(g : Tensor, view : View) : Tensor
      g = g.contiguous
      unless g.size == g.node.size
        g = Tensor.lazy(Node.new(Op::Copy, [g], g.shape, g.dtype, g.device))
      end
      Tensor.new(g.node, view)
    end

    # Returns, for each source of *node*, its gradient in the source's shape given
    # *g*, the gradient of *node*'s output; `nil` for sources without one. `a` is the
    # first source and `b` the last, the second operand of two-source ops.
    private def self.backward(node : Node, g : Tensor) : Array(Tensor?)
      srcs = node.srcs
      a = srcs.first
      b = srcs.last
      result = Tensor.lazy(node)
      case node.op
      in Op::Add then [g, g] of Tensor?
      in Op::Sub then [g, -g] of Tensor?
      in Op::Mul then [g * b, g * a] of Tensor?
      in Op::Div then [g / b, -(g * result) / b] of Tensor?
      in Op::Maximum
        mask = a.greater_equal(b)
        [g * mask, g * (-mask + 1)] of Tensor?
      in Op::Exp  then [g * result] of Tensor?
      in Op::Log  then [g / a] of Tensor?
      in Op::Tanh then [g * (-(result * result) + 1)] of Tensor?
      in Op::Sqrt then [g / (result * 2)] of Tensor?
      in Op::Sum  then [spread(g, a.shape, node.axis)] of Tensor?
      in Op::Max
        mask = a.greater_equal(spread(result, a.shape, node.axis))
        [spread(g, a.shape, node.axis) * mask / spread(mask.sum(node.axis), a.shape, node.axis)] of Tensor?
      in Op::Copy    then [g] of Tensor?
      in Op::Convert then [g.to(a.dtype)] of Tensor?
      in Op::Cat
        axis = node.axis || raise Error.new("cat needs an axis")
        start = 0
        srcs.map do |src|
          stop = start + src.shape[axis]
          g.slice(axis, start, stop).tap { start = stop }.as(Tensor?)
        end
      in Op::Gather
        rows, width = a.shape
        [g.reshape([b.size, width]).scatter_add_rows(b.reshape([b.size]), rows), nil] of Tensor?
      in Op::Pick  then [g.place(b, a.shape[1], node.ignore), nil] of Tensor?
      in Op::Place then [g.pick(b, node.ignore), nil] of Tensor?
      in Op::MatMul
        g = g.to(a.dtype)
        grads = [g.matmul(srcs[1].transpose), a.transpose.matmul(g)] of Tensor?
        # The bias's gradient sums g over every row, as an `Add` of the bias
        # expanded to the output would.
        (bias = srcs[2]?) ? grads << bias.expand(g.shape).unview(g) : grads
      in Op::BlockMatMul
        raise Error.new("grad cannot pass through quantised weights; train in F32 and quantise after")
      in Op::ScatterAdd then [g.gather(b), nil] of Tensor?
      in Op::Unview
        [through(g, node.source_view || raise Error.new("unview needs a source view"))] of Tensor?
      in Op::Softmax
        # dx = y · (g - Σ g·y) · scale, per row; the mask's gradient lacks the scale.
        grads = [softmax_grad(g, result, node.scale)] of Tensor?
        srcs.size > 1 ? grads << (node.scale ? softmax_grad(g, result, nil) : grads.first) : grads
      in Op::Dropout
        # The same mask and scale, on the gradient.
        [Tensor.lazy(Node.new(Op::Dropout, [g], g.shape, g.dtype, g.device, scale: node.scale, dropout: node.dropout))] of Tensor?
      in Op::SoftmaxGrad, Op::LogSoftmaxGrad, Op::LayerNormGrad, Op::CrossEntropyGrad
        raise Error.new("#{node.op} has no gradient")
      in Op::CrossEntropy
        # The scores' gradient, per row, as one `CrossEntropyGrad`.
        [Tensor.lazy(Node.new(Op::CrossEntropyGrad, [g, a, b], a.shape, a.dtype, a.device, ignore: node.ignore)), nil] of Tensor?
      in Op::LogSoftmax
        # dx = g - exp(y) · Σ g, per row, as one `LogSoftmaxGrad`.
        [Tensor.lazy(Node.new(Op::LogSoftmaxGrad, [g, result], result.shape, result.dtype, result.device))] of Tensor?
      in Op::LayerNorm
        layernorm_backward(node, g)
      in Op::RMSNorm
        rmsnorm_backward(node, g)
      in Op::Attention
        attention_backward(node, g)
      in Op::RaggedAttention
        raise Error.new("ragged attention has no gradient")
      in Op::BandAttention
        band_backward(node, g)
      in Op::BandStats
        # The stats only normalise; `BandAttention`'s gradients account for them.
        [nil, nil] of Tensor?
      in Op::FlashAttention
        flash_backward(node, g, result)
      in Op::BandRowGrad, Op::BandQueryGrad, Op::BandKeyValueGrad
        raise Error.new("#{node.op} has no gradient")
      in Op::Rope
        _, cos, sin = srcs
        [g * cos + (g * sin).rotate_half_transposed, nil, nil] of Tensor?
      in Op::Kernel
        kernel = node.kernel || raise Error.new("kernel node without a kernel")
        srcs.map_with_index do |_, i|
          gradient = kernel.gradient(i) || raise Error.new("kernel #{kernel.name} has no gradient of its own")
          Tensor.kernel(gradient, [g] + srcs).as(Tensor?)
        end
      in Op::GreaterEqual
        [nil, nil] of Tensor?
      in Op::Write, Op::WriteRows
        raise Error.new("in-place writes have no gradient")
      in Nil
        raise Error.new("leaf nodes have no sources")
      end
    end

    # Returns the gradients of a fused attention's queries, keys, values and
    # mask, from its softmax weights recomputed as the composite computes them:
    # `dv = wᵀ · g`, the weights' gradient `g · vᵀ` through the softmax, then
    # `dq = ds · k` and `dk = dsᵀ · q`; the mask's lacks the scale.
    private def self.attention_backward(node : Node, g : Tensor) : Array(Tensor?)
      q, k, v = node.srcs
      mask = node.srcs[3]?
      scale = node.scale || raise Error.new("attention needs a scale")
      weights = q.matmul(k.transpose).softmax(scale: scale, mask: mask)
      dw = g.matmul(v.transpose)
      ds = softmax_grad(dw, weights, scale)
      grads = [ds.matmul(k), ds.transpose.matmul(q), weights.transpose.matmul(g)] of Tensor?
      grads << softmax_grad(dw, weights, nil) if mask
      grads
    end

    # Returns the gradients of a band attention's queries, keys and values, as
    # band ops that recompute its weights over each row's band, with the bits
    # of the composite's gradients: the rows' `Σ (g · v) · w`, then `dq`, and
    # `dk` and `dv` from one sweep, side by side. The stats get none.
    private def self.band_backward(node : Node, g : Tensor) : Array(Tensor?)
      q, k, v, stats = node.srcs
      band_grad = ->(op : Op, srcs : Array(Tensor), shape : Array(Int32)) do
        Tensor.lazy(Node.new(op, srcs, shape, q.dtype, q.device, scale: node.scale, band: node.band))
      end
      rows = band_grad.call(Op::BandRowGrad, [q, k, v, stats, g], q.shape[0...-1])
      sources = [q, k, v, stats, g, rows]
      width = k.shape[-1]
      keys_values = band_grad.call(Op::BandKeyValueGrad, sources, k.shape[0...-1] + [width + v.shape[-1]])
      [band_grad.call(Op::BandQueryGrad, sources, q.shape), keys_values.slice(-1, 0, width),
       keys_values.slice(-1, width, width + v.shape[-1]), nil] of Tensor?
    end

    # Returns the gradients of a flash attention's queries, keys and values
    # through the band's gradient ops, from the stats *result* holds beside
    # its output and the rows' `Σ g · o` over the value width. The stats'
    # gradient columns of *g* are ignored.
    private def self.flash_backward(node : Node, g : Tensor, result : Tensor) : Array(Tensor?)
      q, k, v = node.srcs
      width, out_width = k.shape[-1], v.shape[-1]
      grad = g.slice(-1, 0, out_width)
      stats = result.slice(-1, out_width, out_width + 2)
      rows = (grad * result.slice(-1, 0, out_width)).sum(-1)
      band_grad = ->(op : Op, shape : Array(Int32)) do
        Tensor.lazy(Node.new(op, [q, k, v, stats, grad, rows], shape, q.dtype, q.device, scale: node.scale, band: node.band))
      end
      keys_values = band_grad.call(Op::BandKeyValueGrad, k.shape[0...-1] + [width + out_width])
      [band_grad.call(Op::BandQueryGrad, q.shape), keys_values.slice(-1, 0, width),
       keys_values.slice(-1, width, width + out_width)] of Tensor?
    end

    # Returns the gradients of a fused layer norm's input, weight and bias, each
    # with the bits of the composite of primitives that computes it:
    #
    # - input: `(ĝ - mean(ĝ) - x̂ · mean(ĝ · x̂)) / σ`, where `ĝ = g · weight` and
    #   `x̂ = (x - mean) / σ`, as one `LayerNormGrad`;
    # - weight: `g · x̂`, with `x̂` from another, and bias: `g`, each in the
    #   expanded shape, so that accumulating them sums over the rows.
    private def self.layernorm_backward(node : Node, g : Tensor) : Array(Tensor?)
      x, weight, _ = node.srcs
      epsilon = node.epsilon || raise Error.new("layernorm needs an epsilon")
      dx = Tensor.lazy(Node.new(Op::LayerNormGrad, [g, x, weight], x.shape, x.dtype, x.device, epsilon: epsilon))
      normalised = Tensor.lazy(Node.new(Op::LayerNormGrad, [x], x.shape, x.dtype, x.device, epsilon: epsilon))
      [dx, g * normalised, g] of Tensor?
    end

    # Returns the gradients of a fused RMS norm's input and weight, as composites
    # of primitives: with `r = √(mean(x²) + ε)` and `ĝ = g · w`, the input's
    # is `ĝ / r - x · mean(ĝ · x) / r³`, and the weight's `g · x / r`, in the
    # expanded shape, so that accumulating it sums over the rows.
    private def self.rmsnorm_backward(node : Node, g : Tensor) : Array(Tensor?)
      x, weight = node.srcs[0], node.srcs[1]?
      epsilon = node.epsilon || raise Error.new("rmsnorm needs an epsilon")
      root = ((x * x).mean(-1, keepdims: true) + epsilon).sqrt
      scaled = weight ? g * weight : g
      dx = scaled / root - x * ((scaled * x).mean(-1, keepdims: true) / (root * root * root))
      weight ? [dx, g * (x / root)] of Tensor? : [dx] of Tensor?
    end

    # Returns the gradient of a softmax's input from *g* and its output *y*:
    # `y · (g - Σ g·y)` per row, times *scale* when given, as one fused op.
    private def self.softmax_grad(g : Tensor, y : Tensor, scale : Float32?) : Tensor
      Tensor.lazy(Node.new(Op::SoftmaxGrad, [g, y], y.shape, y.dtype, y.device, scale: scale))
    end

    # Returns *g*, the result of reducing over *axis* (all axes when `nil`), broadcast
    # back to the unreduced *shape*.
    private def self.spread(g : Tensor, shape : Array(Int32), axis : Int32?) : Tensor
      kept = axis ? shape.dup.tap { |dims| dims[axis] = 1 } : Array.new(shape.size, 1)
      g.reshape(kept).expand(shape)
    end
  end
end
