///|
test "cli_spec exposes run and inspect with configurable binary name" {
  let help = @cli.cli_spec(bin_name="mif").help()
  assert_true(help.contains("mif"))
  assert_true(help.contains("run"))
  assert_true(help.contains("inspect"))
}

///|
test "run_cli handles help, version, empty args, inspect and run" {
  assert_true(
    @cli.run_cli(["--help"], bin_name="mooninfer").contains("mooninfer"),
  )
  assert_eq(@cli.run_cli(["--version"], bin_name="minfer"), "0.2.1")
  assert_true(@cli.run_cli([], bin_name="mif").contains("mif"))
  let insp = @cli.run_cli(["inspect"], bin_name="minfer")
  assert_true(insp.contains("minfer inspect:"))
  assert_true(insp.contains("vocab=16"))
  let out = @cli.run_cli(
    ["run", "--backend", "cpu", "--prompt", "hi", "--max-tokens", "2"],
    bin_name="mif",
  )
  assert_true(out.contains("mif[cpu]: 2 tokens ->"))
}
