///|
/// Build the mooninfer command specification with `run` and `inspect` subcommands.
pub fn cli_spec() -> @mooncli.Spec {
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
    "mooninfer",
    version="0.0.1",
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
fn main {
  let spec = cli_spec()
  try {
    match spec.parse(["run"][:]) {
      Run(resolved) =>
        match resolved.subcommand() {
          Some(("run", sub)) => {
            let backend_name = sub.get_string("backend").unwrap_or("cpu")
            let prompt = sub.get_string("prompt").unwrap_or("Hello")
            let max_tokens = sub.get_int("max-tokens").unwrap_or(8)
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
            let gguf = @mooninfer.build_synthetic_gguf(cfg, vocab~)
            let engine = @mooninfer.Engine::from_gguf(
              gguf[:],
              backend=parse_backend(backend_name),
            )
            let res = engine.generate(
              @mooninfer.GenerateRequest::new(prompt~, max_tokens~),
            )
            println(
              "mooninfer[\{backend_name}]: \{res.generated_tokens} tokens -> \{res.text}",
            )
          }
          _ => println(spec.help())
        }
      Help(txt) => println(txt)
      Version(ver) => println(ver)
    }
  } catch {
    err => println("error: \{err}")
  }
}
