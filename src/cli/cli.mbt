///|
/// Builds the `mooninfer`/`minfer`/`mif` command specification with `run` and
/// `inspect` subcommands.
pub fn cli_spec(bin_name~ : String = "mooninfer") -> @mooncli.Spec {
  let run_cmd = @mooncli.Spec::of(
    "run",
    about="Run text generation on a GGUF model.",
    options=[
      @mooncli.OptSpec::of(
        "model",
        short='m',
        long="model",
        about="Path or identifier of the GGUF model",
        default_val="synthetic",
      ),
      @mooncli.OptSpec::of(
        "prompt",
        short='p',
        long="prompt",
        about="Prompt text",
        default_val="Hello",
      ),
      @mooncli.OptSpec::of(
        "backend",
        short='b',
        long="backend",
        about="Execution backend: cpu | wgpu | wnpu",
        default_val="cpu",
      ),
      @mooncli.OptSpec::of(
        "max-tokens",
        short='n',
        long="max-tokens",
        about="Maximum generated tokens",
        default_val="16",
      ),
      @mooncli.OptSpec::of(
        "temp",
        short='t',
        long="temp",
        about="Sampling temperature (0 for greedy)",
        default_val="0.0",
      ),
      @mooncli.OptSpec::of(
        "seed",
        long="seed",
        about="PRNG seed",
        default_val="42",
      ),
    ],
  )
  let inspect_cmd = @mooncli.Spec::of(
    "inspect",
    about="Print model architecture and tensor metadata.",
  )
  @mooncli.Spec::of(
    bin_name,
    version="0.2.2",
    about="Zero-training-dependency inference engine for MoonBit.",
    subcommands=[run_cmd, inspect_cmd],
  )
}

///|
fn parse_backend(raw : String) -> @spec.BackendKind {
  match raw {
    "wnpu" | "npu" => @spec.Wnpu
    "wgpu" | "webgpu" | "gpu" => @spec.Wgpu
    "auto" => @spec.Auto
    _ => @spec.Cpu
  }
}

///|
fn synthetic_gguf() -> (Bytes, @mooninfer.ModelConfig) raise {
  let cfg = @mooninfer.ModelConfig::new(
    arch=@spec.Llama,
    vocab_size=16,
    hidden_size=8,
    intermediate_size=16,
    num_layers=1,
    num_heads=2,
    num_kv_heads=2,
    head_dim=4,
  )
  let vocab : Array[String] = []
  for i = 0; i < 16; i = i + 1 {
    vocab.push("t\{i}")
  }
  (@weights.build_synthetic_gguf(cfg, vocab~), cfg)
}

///|
/// Parses `argv` against `cli_spec(bin_name~)` and returns the formatted output
/// for `run`, `inspect`, `--help`, `--version`, or an error message.
pub fn run_cli(
  argv : ArrayView[String],
  bin_name~ : String = "mooninfer",
) -> String {
  let spec = cli_spec(bin_name~)
  try {
    match spec.parse(argv) {
      Run(resolved) =>
        match resolved.subcommand() {
          Some(("run", sub)) => {
            let backend_name = sub.get_string("backend").unwrap_or("cpu")
            let prompt = sub.get_string("prompt").unwrap_or("Hello")
            let max_tokens = sub.get_int("max-tokens").unwrap_or(8)
            let (gguf, _) = synthetic_gguf()
            let engine = @mooninfer.Engine::from_gguf(
              gguf[:],
              backend=parse_backend(backend_name),
            )
            let res = engine.generate(
              @mooninfer.GenerateRequest::new(prompt~, max_tokens~),
            )
            "\{bin_name}[\{backend_name}]: \{res.generated_tokens} tokens -> \{res.text}"
          }
          Some(("inspect", _)) => {
            let (_, cfg) = synthetic_gguf()
            "\{bin_name} inspect: arch=Llama vocab=\{cfg.vocab_size} hidden=\{cfg.hidden_size} layers=\{cfg.num_layers} heads=\{cfg.num_heads} kv_heads=\{cfg.num_kv_heads} head_dim=\{cfg.head_dim}"
          }
          _ => spec.help()
        }
      Help(txt) => txt
      Version(ver) => ver
      Complete(cands) => {
        let buf = StringBuilder()
        for c in cands {
          buf.write_string(c.value)
          buf.write_string("\n")
        }
        buf.to_string()
      }
    }
  } catch {
    err => "error: \{err}"
  }
}
