module Tensomite
  @@rng = Random.new(0)

  # The generator modules draw their initial weights from when given none.
  # Seeded, so a program builds the same weights on every run.
  def self.rng : Random
    @@rng
  end

  def self.rng=(@@rng : Random)
  end

  # A model's learnable value: a slot holding a tensor, which an optimizer replaces
  # at each step. The tensor itself never changes.
  class Parameter
    getter value : Tensor
    # The parameter's path in its model, such as `"hidden1.weight"`; set when the
    # model lists its parameters.
    getter name : String = ""
    # Whether weight decay applies: true for weight matrices, false for biases
    # and normalisation parameters.
    getter? decay : Bool

    def initialize(@value : Tensor, @decay : Bool = true)
    end

    # Replaces the value, carrying the parameter's name over to the new tensor.
    def value=(value : Tensor) : Tensor
      @value = name.empty? ? value : value.named(name)
    end

    # :nodoc:
    def name=(@name : String) : String
      @value = @value.named(name)
      name
    end

    def shape : Array(Int32)
      value.shape
    end
  end

  # How a module fills a new parameter.
  struct Init
    enum Kind
      Uniform
      Normal
      Constant
      Placeholder
    end

    getter kind : Kind
    getter scale : Float64

    def initialize(@kind : Kind, @scale : Float64)
    end

    # Values drawn uniformly from `[-bound, bound]`.
    def self.uniform(bound : Number) : Init
      new(Kind::Uniform, bound.to_f64)
    end

    # Values drawn from a normal distribution with mean 0 and standard deviation *std*.
    def self.normal(std : Number) : Init
      new(Kind::Normal, std.to_f64)
    end

    # Every value *value*.
    def self.constant(value : Number) : Init
      new(Kind::Constant, value.to_f64)
    end

    # No values: zeros that take no memory, for parameters that `Module#load`
    # will replace, so building a model to load it allocates nothing.
    def self.placeholder : Init
      new(Kind::Placeholder, 0.0)
    end

    # Returns a tensor of *shape* filled as this says, drawing from *rng* in
    # row-major order. Normal values use the Box–Muller transform, two draws each.
    def tensor(shape : Array(Int32), rng : Random, device : Device) : Tensor
      size = shape.product(1)
      data = case kind
             in .uniform?
               Array(Float32).new(size) { (rng.rand(-1.0..1.0) * scale).to_f32 }
             in .normal?
               Array(Float32).new(size) { (scale * Math.sqrt(-2 * Math.log(1 - rng.rand)) * Math.cos(2 * Math::PI * rng.rand)).to_f32 }
             in .constant?
               Array(Float32).new(size, scale.to_f32)
             in .placeholder?
               return Tensor.zeros(Array.new(shape.size, 1), device: device).expand(shape)
             end
      Tensor.from(data, shape, device)
    end
  end

  # A part of a model: parameters, and modules within it, combined by `forward`.
  #
  # A subclass declares its parts as instance variables of type `Parameter`,
  # `Module`, `Array(Parameter)`, `Array(Module)` or nilable versions of them;
  # they are found at compile time and named after the variables, so nothing is
  # registered by hand. It defines `forward` with whatever arguments it needs, and
  # is used through `#call`, which runs `forward` inside a scope named after the
  # module's place in its parent (see `Tensomite.scope`).
  #
  # ```
  # class Multiplier < Tensomite::Module
  #   def initialize
  #     @hidden = Linear.new(2, 64)
  #     @output = Linear.new(64, 1)
  #   end
  #
  #   def forward(x : Tensor) : Tensor
  #     @output.call(@hidden.call(x).gelu)
  #   end
  # end
  #
  # Multiplier.new.named_params.keys # => ["hidden.weight", "hidden.bias", "output.weight", "output.bias"]
  # ```
  abstract class Module
    @scope_name : String? = nil

    # Runs `forward` with *args*, inside this module's scope when it has a parent.
    def call(*args, **options)
      each_child do |name, child|
        child.scope_name = child_scope_name(name, child) if child.is_a?(Module)
      end
      if name = @scope_name
        Tensomite.scope(name) { forward(*args, **options) }
      else
        forward(*args, **options)
      end
    end

    # Returns every parameter, depth first in declaration order, each once.
    def params : Array(Parameter)
      named_params.values
    end

    # Returns every parameter by its path, such as `"blocks.0.attention.weight"`.
    # A parameter reached twice, as tied weights are, keeps its first path.
    def named_params : Hash(String, Parameter)
      result = {} of String => Parameter
      collect("", result)
      result
    end

    # Writes every parameter to the file at *path*, by name, with optional
    # string *metadata*: a GGUF file when *path* ends in `.gguf` (see
    # `GGUF.write`), which holds quantised weights as they are, and otherwise a
    # safetensors file (see `SafeTensors.write`), which holds only `F32` and
    # `I32`.
    #
    # ```
    # model.quantize(DType::Q8_0).save("model.gguf") # about a quarter of the F32 file
    # ```
    def save(path : String, metadata : Hash(String, String)? = nil) : Nil
      tensors = named_params.transform_values(&.value)
      if path.ends_with?(".gguf")
        GGUF.write(path, tensors, metadata.try &.transform_values { |value| JSON::Any.new(value) })
      else
        SafeTensors.write(path, tensors, metadata)
      end
    end

    # Replaces each parameter's value with the tensor of the same name in the
    # safetensors file at *path*, on the device the parameter is on, and returns
    # `self`.
    #
    # The file's names are the model's with *prefix* in front, such as
    # `"transformer."`; tensors whose names match *ignore*, such as stored masks,
    # are skipped. Raises `ShapeError` or `DTypeError` for a tensor whose shape
    # or dtype differs from its parameter's. When *strict*, also raises `Error`
    # for a parameter the file lacks or a tensor the model lacks; otherwise those
    # are skipped, so a model can load part of a larger file.
    #
    # Tensors whose names match *transposed* hold their parameter's transpose, as
    # PyTorch stores a `Linear`'s weight, `[outputs, inputs]`; each loads as a
    # transposed view of the stored layout on a device that
    # `Device#prefers_transposed_weights?`, such as a GPU, and as a contiguous
    # copy in the parameter's layout on others, such as `CPU` and `BLAS`.
    #
    # A float tensor, `F32`, `BF16` or `F16`, loads into a float parameter of
    # any of the three: it is converted, on the device, to *dtype*, or by
    # default to the parameter's dtype.
    #
    # A *path* ending in `.gguf` loads a GGUF file, as `#save` writes one (see
    # `#load(file : GGUF)`).
    def load(path : String, strict : Bool = true, prefix : String = "", ignore : Regex? = nil, transposed : Regex? = nil,
             dtype : DType? = nil) : self
      if path.ends_with?(".gguf")
        raise ArgumentError.new("transposed applies to safetensors files, not GGUF") if transposed
        return load(GGUF.open(path), strict, prefix, ignore, dtype)
      end
      load(SafeTensors.open(path), strict, prefix, ignore, transposed, dtype)
    end

    # Replaces each parameter's value with the tensor of the same name in
    # *file*, as the safetensors `#load` does, on the parameter's device, and
    # returns `self`.
    #
    # A `Linear`'s weight or an `Embedding`'s table may be in a block format in
    # the file while `F32` in the model: it loads quantised, in the layout
    # their `quantize` gives (a `Linear`'s `[outputs, inputs]`), so a model
    # built in `F32` loads a quantised file as it was saved. Every other
    # tensor must match its parameter's shape, and is converted as the
    # safetensors `#load` converts it.
    def load(file : GGUF, strict : Bool = true, prefix : String = "", ignore : Regex? = nil, dtype : DType? = nil) : self
      params = named_params
      check_names(file.path, file.names, params, prefix, ignore) if strict
      blocks = quantisable_layouts
      params.each do |name, param|
        next unless entry = file.entries[prefix + name]?
        expected = entry.kind.quantised? ? blocks[name]?.try(&.call(param)) : param.shape
        unless expected && entry.shape == expected && (entry.kind.quantised? || param.value.dtype.float?)
          raise ShapeError.new("#{name}: #{file.path} holds #{entry.kind} #{entry.shape}, the model #{param.value.dtype} #{param.shape}")
        end
        param.value = Module.converted(file[prefix + name, param.value.device], dtype || param.value.dtype)
      end
      self
    end

    # Returns *value* converted to *dtype* and realised when both are float
    # dtypes that differ, and *value* itself otherwise.
    protected def self.converted(value : Tensor, dtype : DType) : Tensor
      return value unless value.dtype != dtype && value.dtype.float? && dtype.float?
      value.to(dtype).realize.detach
    end

    # Returns, for each parameter that may hold a block format (a `Linear`'s
    # weight, an `Embedding`'s table), the shape its quantised value has.
    private def quantisable_layouts : Hash(String, Proc(Parameter, Array(Int32)))
      result = {} of String => Proc(Parameter, Array(Int32))
      modules.each do |path, part|
        case part
        when Linear
          result["#{path}.weight"] = ->(param : Parameter) { param.value.dtype.block? ? param.shape : param.shape.reverse }
        when Embedding
          result["#{path}.weight"] = ->(param : Parameter) { param.shape }
        end
      end
      result
    end

    # :ditto:
    def load(file : SafeTensors, strict : Bool = true, prefix : String = "", ignore : Regex? = nil, transposed : Regex? = nil,
             dtype : DType? = nil) : self
      params = named_params
      check_names(file.path, file.names, params, prefix, ignore) if strict
      params.each do |name, param|
        next unless entry = file.entries[prefix + name]?
        flip = transposed.try(&.matches?(prefix + name)) && entry.shape.size == 2
        unless (flip ? entry.shape.reverse : entry.shape) == param.shape
          raise ShapeError.new("#{name}: #{file.path} holds #{entry.shape}#{" transposed" if flip}, the model #{param.shape}")
        end
        unless entry.dtype == param.value.dtype || (entry.dtype.float? && param.value.dtype.float?)
          raise DTypeError.new("#{name}: #{file.path} holds #{entry.dtype}, the model #{param.value.dtype}")
        end
        value = Module.converted(file[prefix + name, param.value.device], dtype || param.value.dtype)
        param.value = flip ? Module.transposed(value) : value
      end
      self
    end

    # Returns the transpose of *value*, a weight stored `[outputs, inputs]`: a
    # view on a device that `Device#prefers_transposed_weights?`, else a
    # contiguous copy.
    def self.transposed(value : Tensor) : Tensor
      flipped = value.transpose
      (value.device.prefers_transposed_weights? ? flipped : flipped.contiguous).detach
    end

    # Raises unless the file at *path*, holding *names*, holds exactly
    # *params*, apart from names matching *ignore*.
    private def check_names(path : String, names : Array(String), params : Hash(String, Parameter), prefix : String, ignore : Regex?) : Nil
      held = names.to_set
      missing = params.keys.reject { |name| held.includes?(prefix + name) }
      raise Error.new("#{path} lacks #{missing.map { |name| prefix + name }.join(", ")}") unless missing.empty?
      extra = names.reject do |name|
        (ignore && ignore.matches?(name)) || (name.starts_with?(prefix) && params.has_key?(name[prefix.size..]))
      end
      raise Error.new("#{path} has #{extra.join(", ")}, which the model lacks") unless extra.empty?
    end

    # Quantises the weights of every `Linear` in this module to *dtype*, a block
    # format, and, with *embeddings*, every `Embedding`'s table, and returns
    # `self`. Parts whose name in the module matches *except* stay as they are.
    #
    # ```
    # GPT2.load("models/gpt2/model.safetensors").quantize(DType::Q8_0, embeddings: true)
    # ```
    def quantize(dtype : DType, embeddings : Bool = false, except : Regex? = nil) : self
      modules.each do |name, part|
        next if except.try(&.matches?(name))
        case part
        when Linear    then part.quantize(dtype)
        when Embedding then part.quantize(dtype) if embeddings
        end
      end
      self
    end

    # Returns this module's descendant modules, each with its name in this
    # module, parents before their children.
    def modules(prefix : String = "", result : Array({String, Module}) = [] of {String, Module}) : Array({String, Module})
      each_child do |name, child|
        next unless child.is_a?(Module)
        path = prefix.empty? ? name : "#{prefix}.#{name}"
        result << {path, child}
        child.modules(path, result)
      end
      result
    end

    # Moves every parameter to *device*, and returns `self`.
    def to(device : Device) : self
      params.each { |param| param.value = param.value.to(device) }
      self
    end

    # Converts every floating-point parameter, `F32`, `BF16` or `F16`, to
    # *dtype*, one of those three, and returns `self`; integers stay as they
    # are. A module with quantised weights computes in `F32`, so it converts
    # only to `F32`.
    #
    # ```
    # GPT2.load("models/gpt2/model.safetensors").to(DType::BF16) # half the memory
    # ```
    def to(dtype : DType) : self
      raise DTypeError.new("modules convert to F32, BF16 or F16, not #{dtype}") unless dtype.float?
      if params.any?(&.value.dtype.block?)
        raise DTypeError.new("a module with quantised weights computes in F32; convert it before quantising") unless dtype.f32?
      end
      params.each do |param|
        value = param.value
        param.value = value.to(dtype).realize.detach if value.dtype.float? && value.dtype != dtype
      end
      self
    end

    # Returns a short name for this kind of module, the class name in lower case;
    # `Sequential` names its steps this way.
    def kind : String
      self.class.name.split("::").last.downcase
    end

    # :nodoc:
    def scope_name=(@scope_name : String?) : String?
    end

    # :nodoc:
    def collect(prefix : String, result : Hash(String, Parameter)) : Nil
      each_child do |name, child|
        path = prefix.empty? ? name : "#{prefix}.#{name}"
        case child
        in Parameter
          next if result.each_value.any?(&.same?(child))
          child.name = path
          result[path] = child
        in Module
          child.scope_name = child_scope_name(name, child)
          child.collect(path, result)
        end
      end
    end

    # Returns the scope a child at *name* runs in: the name without an array index,
    # so that the members of an array share one scope name and fold in diagrams.
    protected def child_scope_name(name : String, child : Module) : String
      name.split('.').first
    end

    # Yields each parameter and child module with its name in this module: the
    # instance variable's name, `name.i` for the members of an `Array`, and
    # `name.key` for those of a `Hash`, in insertion order. `nil` members are
    # skipped.
    #
    # An instance variable that holds parameters or modules in any other way,
    # such as an `Array` of `Array`s or a `Tuple`, fails to compile, so that no
    # part is silently left out of `params`. A `Hash` key whose string holds a
    # `.` raises `Error`, since it would make names ambiguous.
    def each_child(& : String, Parameter | Module ->) : Nil
      {% for ivar in @type.instance_vars %}
        {% types = ivar.type.union? ? ivar.type.union_types.reject { |type| type == Nil } : [ivar.type] %}
        {% generic = types.size == 1 && !types[0].type_vars.empty? ? types[0] : nil %}
        {% kind = generic ? generic.name(generic_args: false) : nil %}
        {% last = generic ? generic.type_vars.last : nil %}
        {% elements = last.is_a?(TypeNode) ? (last.union? ? last.union_types.reject { |type| type == Nil } : [last]) : [] of TypeNode %}
        {% if types.all? { |type| type <= ::Tensomite::Parameter || type <= ::Tensomite::Module } %}
          if part = @{{ ivar.id }}
            yield {{ ivar.name.stringify }}, part
          end
        {% elsif (kind == "Array" || kind == "Hash") && !elements.empty? && elements.all? { |type| type <= ::Tensomite::Parameter || type <= ::Tensomite::Module } %}
          if parts = @{{ ivar.id }}
            {% if kind == "Array" %}
              parts.each_with_index do |part, i|
                yield "{{ ivar.name }}.#{i}", part if part
              end
            {% else %}
              parts.each do |key, part|
                name = key.to_s
                raise Error.new("{{ @type }}: key #{name.inspect} of @{{ ivar.name }} holds a '.', which names cannot") if name.includes?('.')
                yield "{{ ivar.name }}.#{name}", part if part
              end
            {% end %}
          end
        {% else %}
          {% nested = [] of TypeNode %}
          {% for type in types %}
            {% for arg in type.type_vars %}
              {% if arg.is_a?(TypeNode) %}
                {% nested = nested + (arg.union? ? arg.union_types : [arg]) %}
                {% for inner in arg.type_vars %}
                  {% if inner.is_a?(TypeNode) %}
                    {% nested = nested + (inner.union? ? inner.union_types : [inner]) %}
                  {% end %}
                {% end %}
              {% end %}
            {% end %}
          {% end %}
          {% if (types + nested).any? { |type| type <= ::Tensomite::Parameter || type <= ::Tensomite::Module } %}
            {% raise "#{@type}: @#{ivar.name} (#{ivar.type}) holds parameters or modules that Tensomite::Module cannot find; hold them as a Parameter or Module, or an Array or Hash of them" %}
          {% end %}
        {% end %}
      {% end %}
    end
  end

  # A module that takes one tensor and returns one, so that `Sequential` can chain it.
  abstract class Layer < Module
    abstract def forward(x : Tensor) : Tensor
  end

  struct Tensor
    # Returns the flowchart `#to_mermaid` draws with *depth*, counting *model*'s parameters.
    def to_mermaid(model : Module, depth : Int32 = 1, max_nodes : Int32 = 200) : String
      to_mermaid(max_nodes: max_nodes, depth: depth, params: model.params.map(&.value))
    end
  end
end
