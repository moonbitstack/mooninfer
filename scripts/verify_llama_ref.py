"""Independent NumPy reference forward pass for Llama, Qwen2 and Qwen3."""

import numpy as np


def lcg_next(state: list[int]) -> np.float32:
    state[0] = (state[0] * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    bits = (state[0] >> 33) & 0x7FFFFF
    unit = np.float32(bits) / np.float32(0x7FFFFF)
    return np.float32((unit - np.float32(0.5)) * np.float32(0.25))


def rand_arr(shape: tuple[int, ...], state: list[int]) -> np.ndarray:
    n = int(np.prod(shape))
    vals = np.array([lcg_next(state) for _ in range(n)], dtype=np.float32)
    return vals.reshape(shape)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    # x: [T, D]
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    y = x.astype(np.float64) / np.sqrt(ms + eps)
    return (y * w.astype(np.float64)).astype(np.float32)


def rope(x: np.ndarray, start_pos: int, freq_base: float = 10000.0, neox: bool = False) -> np.ndarray:
    # x: [T, H, D]
    t_len, n_heads, hd = x.shape
    half = hd // 2
    out = x.copy()
    for t in range(t_len):
        pos = float(start_pos + t)
        for h in range(n_heads):
            for k in range(half):
                theta = pos * (freq_base ** (-2.0 * k / hd))
                c, s = np.cos(theta), np.sin(theta)
                i0, i1 = (k, k + half) if neox else (2 * k, 2 * k + 1)
                x0, x1 = out[t, h, i0], out[t, h, i1]
                out[t, h, i0] = np.float32(x0 * c - x1 * s)
                out[t, h, i1] = np.float32(x0 * s + x1 * c)
    return out


def silu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    m = np.max(x64, axis=-1, keepdims=True)
    e = np.exp(x64 - m)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def run_ref(
    arch: str,
    tokens: list[int],
    vocab: int = 16,
    hidden: int = 8,
    ff: int = 16,
    layers: int = 1,
    heads: int = 2,
    kv_heads: int = 1,
    head_dim: int = 4,
    qkv_bias: bool = False,
    qk_norm: bool = False,
    neox: bool = False,
    seed: int = 42,
) -> np.ndarray:
    st = [seed]
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim

    emb = rand_arr((vocab, hidden), st)
    layer_w = []
    for _ in range(layers):
        lw = {
            "attn_norm": np.ones(hidden, dtype=np.float32),
            "wq": rand_arr((q_dim, hidden), st),
            "wk": rand_arr((kv_dim, hidden), st),
            "wv": rand_arr((kv_dim, hidden), st),
            "wo": rand_arr((hidden, q_dim), st),
        }
        if qkv_bias:
            lw["bq"] = rand_arr((q_dim,), st)
            lw["bk"] = rand_arr((kv_dim,), st)
            lw["bv"] = rand_arr((kv_dim,), st)
        if qk_norm:
            lw["q_norm"] = np.ones(head_dim, dtype=np.float32)
            lw["k_norm"] = np.ones(head_dim, dtype=np.float32)
        lw["ffn_norm"] = np.ones(hidden, dtype=np.float32)
        lw["wgate"] = rand_arr((ff, hidden), st)
        lw["wup"] = rand_arr((ff, hidden), st)
        lw["wdown"] = rand_arr((hidden, ff), st)
        layer_w.append(lw)
    out_norm = np.ones(hidden, dtype=np.float32)
    lm_head = rand_arr((vocab, hidden), st)

    x = emb[tokens]  # [T, H]
    t_len = len(tokens)
    gs = heads // kv_heads
    scale = 1.0 / np.sqrt(float(head_dim))

    for lw in layer_w:
        xn = rms_norm(x, lw["attn_norm"])
        q = xn @ lw["wq"].T
        k = xn @ lw["wk"].T
        v = xn @ lw["wv"].T
        if qkv_bias:
            q = q + lw["bq"]
            k = k + lw["bk"]
            v = v + lw["bv"]
        q = q.reshape(t_len, heads, head_dim)
        k = k.reshape(t_len, kv_heads, head_dim)
        v = v.reshape(t_len, kv_heads, head_dim)
        if qk_norm:
            q = rms_norm(q.reshape(-1, head_dim), lw["q_norm"]).reshape(t_len, heads, head_dim)
            k = rms_norm(k.reshape(-1, head_dim), lw["k_norm"]).reshape(t_len, kv_heads, head_dim)
        q = rope(q, 0, neox=neox)
        k = rope(k, 0, neox=neox)

        attn_out = np.zeros((t_len, heads, head_dim), dtype=np.float32)
        mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
        for h in range(heads):
            kvh = h // gs
            scores = (q[:, h, :] @ k[:, kvh, :].T) * scale + mask
            probs = softmax(scores)
            attn_out[:, h, :] = probs @ v[:, kvh, :]
        x = x + attn_out.reshape(t_len, q_dim) @ lw["wo"].T

        fn = rms_norm(x, lw["ffn_norm"])
        act = silu(fn @ lw["wgate"].T) * (fn @ lw["wup"].T)
        x = x + act @ lw["wdown"].T

    final = rms_norm(x, out_norm)
    logits = final[-1] @ lm_head.T
    return logits


if __name__ == "__main__":
    for name, kw in [
        ("llama", dict(tokens=[1, 9, 10], qkv_bias=False, qk_norm=False, neox=False)),
        ("qwen2", dict(tokens=[1, 3, 5], qkv_bias=True, qk_norm=False, neox=True)),
        ("qwen3", dict(tokens=[1, 4, 7], qkv_bias=False, qk_norm=True, neox=True)),
    ]:
        lg = run_ref(name, **kw)
        print(name, "argmax=", int(np.argmax(lg)), "logits[:6]=", [round(float(v), 7) for v in lg[:6]])
