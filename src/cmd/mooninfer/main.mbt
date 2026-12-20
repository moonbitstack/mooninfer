///|
fn main {
  let args = @env.args()
  let slice : ArrayView[String] = if args.length() > 1 { args[1:] } else { [] }
  println(@cli.run_cli(slice, bin_name="mooninfer"))
}
