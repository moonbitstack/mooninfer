"""Independent NumPy 8-step autoregressive token verifier for 02-tri-backend-e2e."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify_llama_ref as ref


def decode_8_ref(arch: str, prompt: list[int], **kwargs) -> tuple[list[int], float]:
    seq = list(prompt)
    tokens: list[int] = []
    top0 = 0.0
    for step in range(8):
        logits = ref.run_ref(arch, seq, **kwargs)
        tok = int(np.argmax(logits))
        val = float(logits[tok])
        if step == 0:
            top0 = val
        tokens.append(tok)
        seq.append(tok)
    return tokens, top0


def main() -> int:
    expected = {
        "llama": decode_8_ref("llama", [1, 9, 10]),
        "qwen2": decode_8_ref("qwen2", [1, 3, 5], qkv_bias=True, neox=True),
        "qwen3": decode_8_ref("qwen3", [1, 4, 7], qk_norm=True, neox=True),
    }
    proc = subprocess.run(
        ["moon", "run", "--target", "native", "src/examples/02-tri-backend-e2e"],
        capture_output=True,
        text=True,
        check=True,
    )
    seen: dict[tuple[str, str], tuple[list[int], float]] = {}
    pat = re.compile(r"^ARCH=(\w+)\s+BACKEND=(\w+)\s+TOKENS=([0-9,]+)\s+TOP0=([-0-9.eE+]+)$")
    for line in proc.stdout.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        arch, backend, toks_s, top0_s = m.groups()
        toks = [int(x) for x in toks_s.split(",")]
        seen[(arch, backend)] = (toks, float(top0_s))

    for arch, (want_toks, want_top0) in expected.items():
        for backend in ("cpu", "wgpu", "wnpu"):
            key = (arch, backend)
            assert key in seen, f"missing output for {key}"
            got_toks, got_top0 = seen[key]
            assert got_toks == want_toks, f"{key} tokens mismatch: {got_toks} != {want_toks}"
            diff = abs(got_top0 - want_top0)
            assert diff < 1e-4, f"{key} top0 mismatch: {got_top0} vs {want_top0} (diff={diff})"
            print(f"OK {arch}/{backend}: tokens={got_toks} top0={got_top0:.6f} (diff={diff:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
