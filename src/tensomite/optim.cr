module Tensomite
  # Updates parameters from their gradients.
  #
  # Given a model's `Parameter`s when created, `#step(loss)` differentiates the
  # loss and replaces each parameter's value:
  #
  # ```
  # optimizer = AdamW.new(model.params, lr: 1e-3)
  # loss_value = optimizer.step(loss)
  # ```
  #
  # Created without them, `#step(params, grads)` takes tensors and returns new,
  # realised ones to pass to the next forward pass, since tensors are immutable.
  # Either way the optimizer keeps its own state, such as momentum, per param in
  # the order given.
  #
  # A `BF16` or `F16` param trains with an `F32` master copy, as in mixed
  # precision: its gradient is widened, the update applies to the copy in `F32`,
  # and the param's new value is the copy rounded to the param's dtype. Small
  # updates thus accumulate in the copy rather than rounding away, and settings
  # such as `eps` or `1 - lr * weight_decay` keep `F32` precision. The copy is
  # part of `#state`, as `"master.0"` and so on, and is taken afresh from a param
  # whose value was replaced since the last step.
  #
  # ```
  # model.to(DType::BF16) # weights, activations and gradients in 16 bits
  # optimizer = AdamW.new(model.params, lr: 1e-4)
  # optimizer.step(model.call(inputs).cross_entropy(targets))
  # ```
  abstract class Optimizer
    # The number of steps taken.
    getter steps = 0

    # The parameters `#step(loss)` updates, when given.
    getter slots : Array(Parameter)? = nil

    # Differentiates *loss* with respect to the parameters given at creation,
    # replaces each one's value with its update, and returns the loss's value.
    # Raises `Error` for an optimizer created without parameters.
    #
    # The step's intermediate tensors, from the forward pass that made *loss* to
    # the gradients, give their memory back as soon as the step no longer needs
    # them, and cannot be read afterwards; *loss* can.
    #
    # With an `F16` param, the step scales the loss before differentiating and
    # divides the gradients by the scale in `F32`, so that small gradients do
    # not round to zero in `F16`. If any gradient is then infinite or `NaN`,
    # the step changes nothing, not even `#steps`, and halves the scale; after
    # `GROWTH_INTERVAL` steps in a row without, it doubles the scale.
    def step(loss : Tensor) : Float32
      slots = @slots || raise Error.new("step(loss) needs an optimizer created with parameters")
      values = slots.map(&.value)
      if values.any?(&.dtype.f16?)
        @scaling = true
        scale = @loss_scale
        grads = Tensomite.grad((loss.dtype.f32? ? loss : loss.to(DType::F32)) * scale, values)
      else
        grads = Tensomite.grad(loss, values)
      end
      slots.zip(apply(values, grads, [loss], release: true, scale: scale)) { |slot, updated| slot.value = updated }
      case loss.dtype
      when .bf16? then loss.to_a(BF16).first.to_f32
      when .f16?  then loss.to_a(F16).first.to_f32
      else             loss.to_a(Float32).first
      end
    end

    # The scale the next step multiplies the loss by when the optimizer updates
    # an `F16` param.
    getter loss_scale : Float64 = LOSS_SCALE

    # The number of steps skipped for infinite or `NaN` gradients.
    getter skipped_steps = 0

    # The loss scale a new optimizer starts with.
    LOSS_SCALE = 32768.0

    # The number of steps in a row with finite gradients after which the loss
    # scale doubles.
    GROWTH_INTERVAL = 2000

    @finite_steps = 0

    # Whether a step has scaled the loss, so that `#state` holds the scale.
    @scaling = false

    # Returns *params* moved against *grads*, one gradient per param, realised and
    # detached from the graphs that made them. The gradients are used as given,
    # without loss scaling.
    def step(params : Array(Tensor), grads : Array(Tensor)) : Array(Tensor)
      apply(params, grads)
    end

    # Computes every update, the optimizer's new state and *also* in one
    # realisation, so that the device is waited for once per step; with
    # *release*, giving back intermediates' memory as it goes (see
    # `Tensor.realize`). With *scale*, the gradients are divided by it, and if
    # any is not finite the step is undone and *params* returned as they were.
    private def apply(params : Array(Tensor), grads : Array(Tensor), also = [] of Tensor, release : Bool = false,
                      scale : Float64? = nil) : Array(Tensor)
      raise ShapeError.new("#{grads.size} gradients for #{params.size} params") unless grads.size == params.size
      params.zip(grads).each do |(param, grad)|
        raise ShapeError.new("gradient #{grad.shape} for param #{param.shape}") unless param.shape == grad.shape
      end
      @steps += 1
      wide = params.map_with_index { |param, i| master(i, param) }
      grads = grads.map_with_index { |grad, i| params[i].dtype.float16? ? grad.to(DType::F32) : grad }
      if scale
        grads = grads.map { |grad| (grad * (1.0 / scale)).as(Tensor) }
        sums = grads.map(&.sum)
        check = Tensor.stack(sums).sum
        also += [check]
      end
      updated = updates(wide, grads).map_with_index do |value, i|
        next value unless params[i].dtype.float16?
        keep(@master, i, value).to(params[i].dtype)
      end
      # Each gradient's sum is realised beside its update, so that the gradient
      # is released after both rather than kept for the check at the end.
      first = sums ? updated.zip(sums).flat_map { |(value, sum)| [sum, value] } : updated
      Tensor.realize(first + @kept.map { |(state, i, _)| state[i] } + also, release: release)
      if check && !check.to_a(Float32).first.finite?
        @kept.reverse_each { |(state, i, previous)| previous ? (state[i] = previous) : state.delete(i) }
        @kept.clear
        @steps -= 1
        @skipped_steps += 1
        @finite_steps = 0
        @loss_scale /= 2
        return params
      end
      if scale && (@finite_steps += 1) >= GROWTH_INTERVAL
        @loss_scale *= 2
        @finite_steps = 0
      end
      @kept.each { |(state, i, _)| state[i] = state[i].detach }
      @kept.clear
      updated.map(&.detach).tap { |values| values.each_with_index { |value, i| @issued[i] = value } }
    end

    # The `F32` copy of each 16-bit param, by index, that the updates apply to.
    @master = {} of Int32 => Tensor

    # The value of each param that the last step returned, by index.
    @issued = {} of Int32 => Tensor

    # Returns the tensor param *index*'s update applies to: *param* itself, or
    # for a 16-bit *param*, its `F32` master copy. The copy is taken from *param*
    # when there is none, or when *param* is no longer the value the last step
    # returned, as when the weights were replaced between steps.
    private def master(index : Int32, param : Tensor) : Tensor
      unless param.dtype.float16?
        @master.delete(index)
        return param
      end
      kept = @master[index]?
      issued = @issued[index]?
      return kept if kept && (issued.nil? || (issued.node.same?(param.node) && issued.view == param.view))
      @master[index] = param.to(DType::F32).realize.detach
    end

    # State computed this step, as {table, index, previous entry}: realised with
    # the updates, then detached, or put back if the step is undone.
    @kept = [] of {Hash(Int32, Tensor), Int32, Tensor?}

    # Stores *value*, lazy, as *state*'s entry for param *index*, and returns it.
    # It is realised and detached with the step's updates.
    protected def keep(state : Hash(Int32, Tensor), index : Int32, value : Tensor) : Tensor
      @kept << {state, index, state[index]?}
      state[index] = value
    end

    # Returns the new values of *params*, lazily, one per param, from their
    # *grads*: by default `#update` of each in turn. An optimizer that updates
    # params together, such as one that stacks matrices of one shape and
    # transforms them at once, overrides this; it still keeps state through
    # `#keep` and `#tables`, so `#step` realises everything once and `#state`
    # and `#restore` work as for any other.
    protected def updates(params : Array(Tensor), grads : Array(Tensor)) : Array(Tensor)
      params.map_with_index { |param, i| update(i, param, grads[i]) }
    end

    # Returns the new value of param *index*, lazily. State it carries to the
    # next step goes through `#keep`.
    protected abstract def update(index : Int32, param : Tensor, grad : Tensor) : Tensor

    # Returns the state the optimizer carries from step to step, such as AdamW's
    # `m` and `v` and the master copies of 16-bit params, as realised tensors
    # named `"m.0"`, `"v.0"`, `"master.0"` and so on by param index, and once it
    # has scaled a loss, `"loss_scale"`: the scale, the steps in a row with
    # finite gradients and the steps skipped. This is the form
    # `SafeTensors.write` saves and `#restore` takes back. Its step count is
    # `#steps`, saved separately.
    #
    # ```
    # SafeTensors.write("optimizer.safetensors", optimizer.state)
    # # later, with an optimizer made with the same settings and params:
    # optimizer.restore(SafeTensors.open("optimizer.safetensors"), steps: saved_steps)
    # ```
    def state : Hash(String, Tensor)
      result = {} of String => Tensor
      all_tables.each { |name, table| table.each { |index, tensor| result["#{name}.#{index}"] = tensor } }
      result["loss_scale"] = Tensor.from([@loss_scale.to_f32, @finite_steps.to_f32, @skipped_steps.to_f32], [3]) if @scaling
      result
    end

    # Replaces the optimizer's state with *file*'s, as `#state` named it, and its
    # step count with *steps*, so that its next step is the one an uninterrupted
    # run would take. Each tensor goes to its param's device when the optimizer
    # has params, and to *device* otherwise. Raises `Error` for a name it does
    # not keep.
    def restore(file : SafeTensors, steps : Int32, device : Device = CPU.default) : self
      all_tables.each_value(&.clear)
      @issued.clear
      @loss_scale, @finite_steps, @skipped_steps, @scaling = LOSS_SCALE, 0, 0, false
      file.names.each do |name|
        if name == "loss_scale"
          scale, finite, skipped = file[name, CPU.default].to_a(Float32)
          @loss_scale, @finite_steps, @skipped_steps, @scaling = scale.to_f64, finite.to_i, skipped.to_i, true
          next
        end
        table_name, _, index = name.rpartition('.')
        table = all_tables[table_name]? || raise Error.new("#{self.class} keeps no state named #{name}")
        at = (slots = @slots) ? slots[index.to_i].value.device : device
        table[index.to_i] = file[name, at]
      end
      @steps = steps
      self
    end

    # The tables of state the optimizer keeps per param index, by name, with
    # the master copies of 16-bit params as `"master"`.
    private def all_tables : Hash(String, Hash(Int32, Tensor))
      tables.merge({"master" => @master})
    end

    # The tables of state the optimizer keeps per param index, by name.
    protected abstract def tables : Hash(String, Hash(Int32, Tensor))

    # Returns whether weight decay applies to param *index*: its `Parameter`'s
    # flag when the optimizer has parameters, and always otherwise.
    protected def decays?(index : Int32) : Bool
      (slots = @slots) ? slots[index].decay? : true
    end
  end

  # Stochastic gradient descent, with optional momentum:
  # `v = momentum * v + g`, then `p -= lr * v`.
  class SGD < Optimizer
    getter lr : Float64
    getter momentum : Float64

    @velocity = {} of Int32 => Tensor

    def initialize(@lr : Float64, @momentum : Float64 = 0.0)
    end

    # Creates an optimizer for *params*, for `#step(loss)`.
    def initialize(params : Array(Parameter), @lr : Float64, @momentum : Float64 = 0.0)
      @slots = params
    end

    protected def tables : Hash(String, Hash(Int32, Tensor))
      {"velocity" => @velocity}
    end

    protected def update(index : Int32, param : Tensor, grad : Tensor) : Tensor
      if momentum != 0
        prev = @velocity[index]?
        grad = keep(@velocity, index, prev ? prev * momentum + grad : grad)
      end
      param - grad * lr
    end
  end

  # Adam with decoupled weight decay (Loshchilov and Hutter, 2019):
  #
  # 1. `p -= lr * weight_decay * p`, for parameters that decay
  # 2. `m = β₁m + (1 - β₁)g` and `v = β₂v + (1 - β₂)g²`
  # 3. `p -= lr * m̂ / (√v̂ + eps)`, where `m̂` and `v̂` divide out the bias of
  #    starting from zero: `m̂ = m / (1 - β₁ᵗ)` and `v̂ = v / (1 - β₂ᵗ)`.
  #
  # Parameters can be split into groups, each with its own settings:
  #
  # ```
  # head = AdamW::Group.new(model.head_params, lr: 4e-3)
  # lambdas = AdamW::Group.new(model.scalar_params, lr: 0.5, beta1: 0.96, beta2: 0.95)
  # optimizer = AdamW.new([head, lambdas], weight_decay: 0.0) # the rest of each group's settings
  # optimizer.groups.each { |group| group.lr = group.initial_lr * multiplier }
  # ```
  class AdamW < Optimizer
    # Parameters that share settings within an `AdamW`. A setting left out
    # takes the optimizer's when the group is given to it.
    class Group
      getter params : Array(Parameter)

      # Returns the learning rate the group started with, for schedules that
      # scale it.
      getter initial_lr : Float64 { lr }

      @lr : Float64?
      @beta1 : Float64?
      @beta2 : Float64?
      @eps : Float64?
      @weight_decay : Float64?

      def initialize(@params : Array(Parameter), @lr : Float64? = nil, @beta1 : Float64? = nil,
                     @beta2 : Float64? = nil, @eps : Float64? = nil, @weight_decay : Float64? = nil)
      end

      def lr : Float64
        @lr || raise Error.new("this group's settings come from the AdamW it is given to")
      end

      def lr=(@lr : Float64)
      end

      def beta1 : Float64
        @beta1 || raise Error.new("this group's settings come from the AdamW it is given to")
      end

      def beta2 : Float64
        @beta2 || raise Error.new("this group's settings come from the AdamW it is given to")
      end

      def eps : Float64
        @eps || raise Error.new("this group's settings come from the AdamW it is given to")
      end

      def weight_decay : Float64
        @weight_decay || raise Error.new("this group's settings come from the AdamW it is given to")
      end

      # Fills each setting the group left out from the optimizer's.
      protected def settle(lr : Float64, beta1 : Float64, beta2 : Float64, eps : Float64, weight_decay : Float64) : Nil
        @lr ||= lr
        @beta1 ||= beta1
        @beta2 ||= beta2
        @eps ||= eps
        @weight_decay ||= weight_decay
        initial_lr
      end
    end

    # Returns the groups, in order: one for an optimizer made from one list of
    # params, or without params.
    getter groups : Array(Group)

    @m = {} of Int32 => Tensor
    @v = {} of Int32 => Tensor

    # Returns which group each param index belongs to.
    @group_of : Array(Int32)

    def initialize(lr : Float64 = 1e-3, beta1 : Float64 = 0.9, beta2 : Float64 = 0.999,
                   eps : Float64 = 1e-8, weight_decay : Float64 = 0.01)
      @groups = [Group.new([] of Parameter).tap(&.settle(lr, beta1, beta2, eps, weight_decay))]
      @group_of = [] of Int32
    end

    # Creates an optimizer for *params*, for `#step(loss)`. Weight decay applies
    # only to the parameters whose `Parameter#decay?` is true.
    def initialize(params : Array(Parameter), lr : Float64 = 1e-3, beta1 : Float64 = 0.9, beta2 : Float64 = 0.999,
                   eps : Float64 = 1e-8, weight_decay : Float64 = 0.01)
      initialize([Group.new(params)], lr, beta1, beta2, eps, weight_decay)
    end

    # Creates an optimizer for *groups*' params, in order, for `#step(loss)`:
    # each group's settings, and for those it leaves out these. Its state is
    # numbered across the groups, so one group saves what `.new(params)` does.
    def initialize(groups : Array(Group), lr : Float64 = 1e-3, beta1 : Float64 = 0.9, beta2 : Float64 = 0.999,
                   eps : Float64 = 1e-8, weight_decay : Float64 = 0.01)
      groups.each(&.settle(lr, beta1, beta2, eps, weight_decay))
      @groups = groups
      @group_of = groups.each_with_index.flat_map { |(group, i)| Array.new(group.params.size, i) }.to_a
      @slots = groups.flat_map(&.params)
    end

    # Returns the first group's learning rate.
    def lr : Float64
      groups.first.lr
    end

    # Sets every group's learning rate to *rate*.
    def lr=(rate : Float64)
      groups.each(&.lr=(rate))
    end

    # Returns the first group's settings.
    def beta1 : Float64
      groups.first.beta1
    end

    def beta2 : Float64
      groups.first.beta2
    end

    def eps : Float64
      groups.first.eps
    end

    def weight_decay : Float64
      groups.first.weight_decay
    end

    protected def tables : Hash(String, Hash(Int32, Tensor))
      {"m" => @m, "v" => @v}
    end

    # Each step after the first runs three fused kernels per parameter, for `m`,
    # `v` and the update, with the composite's bits.
    protected def update(index : Int32, param : Tensor, grad : Tensor) : Tensor
      group = groups[@group_of[index]? || 0]
      beta1, beta2 = group.beta1, group.beta2
      if prev = @m[index]?
        m = Kernels::ADAMW_MOMENT.call(prev, grad, constant(param, beta1), constant(param, 1 - beta1))
        v = Kernels::ADAMW_SECOND_MOMENT.call(@v[index], grad, constant(param, beta2), constant(param, 1 - beta2))
      else
        m = grad * (1 - beta1)
        v = grad * grad * (1 - beta2)
      end
      m = keep(@m, index, m)
      v = keep(@v, index, v)
      decay = group.weight_decay == 0 || !decays?(index) ? 1.0 : 1 - group.lr * group.weight_decay
      Kernels::ADAMW_UPDATE.call(param, m, v, constant(param, decay), constant(param, 1 - group.beta1 ** steps),
        constant(param, 1 - group.beta2 ** steps), constant(param, group.eps), constant(param, group.lr))
    end

    @constants = {} of {UInt64, Float64} => Tensor

    # Returns *value* as a scalar on *param*'s device, shared by every use of
    # it. A learning-rate schedule makes new values each step, so the table is
    # cleared when it reaches 256 entries.
    private def constant(param : Tensor, value : Float64) : Tensor
      key = {param.device.object_id, value}
      @constants[key]? || begin
        @constants.clear if @constants.size >= 256
        @constants[key] = Tensor.scalar(value, param.dtype, param.device)
      end
    end
  end
end
