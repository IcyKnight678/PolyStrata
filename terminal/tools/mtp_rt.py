"""tools/mtp_rt.py - plan v0.3 P6: the MTP draft layer's runtime files, from the packed MTP GGUF.

    python tools/mtp_rt.py --gguf <PolyStrata>/mtp-bf16/mtp-q2_0.gguf --out <PolyStrata>/mtp-bf16/rt
    python tools/mtp_rt.py --gguf <PolyStrata>/mtp-bf16/mtp-q4_0.gguf --out <PolyStrata>/mtp-bf16/rt-q4

Writes
  experts.bin   512 routed experts:
                  * Q2_0 GGUF: the engine's S2 blob layout (`include/strata/kernels/cpu/expert.hpp`), gate/up rows
                    interleaved (2r = gate r, 2r+1 = up r), then down rows; codes plane then fp16 scales plane.
                    Backward-compatible with existing `rt/` packs (no `experts.txt` written).
                  * Native GGUF (Q4_0, IQ4_NL, Q8_0, etc.): raw GGUF blocks in `NativeExpertLayout` order
                    ([gate rows | up rows | down rows] per expert), paired with `experts.txt` so `MtpDrafter`
                    dispatches `native_expert_grouped`.
  experts.txt   written for native expert packs: format, gu_type, d_type, n_expert, n_embd, n_ff, blob_bytes.
  dense.bin     every other tensor: the large projections quantized to Q8_0 (ggml's reference rounding) so the
                engine's multi-column MMVQ can run them; the hyper-connection and router weights kept BF16; the
                RMSNorm weights as F32 with the Gemma "+1" applied (vLLM GemmaRMSNorm scales by 1 + w).
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()

H, FF, NE = 2560, 640, 512
BLOB = 3 * (H * FF * 18 // 64)
Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
      "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def blob_of(gu: np.ndarray, dn: np.ndarray) -> bytes:
    """gu: (1280, 720) Q2_0 rows (gate rows 0..639, up rows 640..1279); dn: (2560, 180)."""
    gub = gu.reshape(2 * FF, H // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:FF]
    inter[1::2] = gub[FF:]
    dnb = dn.reshape(H, FF // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    assert len(out) == BLOB, len(out)
    return out


def _to_f32(raw: np.ndarray, ttype: str) -> np.ndarray:
    if ttype == "F32":
        return np.ascontiguousarray(raw).view(np.float32)
    if ttype == "F16":
        return np.ascontiguousarray(raw).view(np.float16).astype(np.float32)
    if ttype == "BF16":
        return (np.ascontiguousarray(raw).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return gguf.quants.dequantize(raw, gguf.GGMLQuantizationType[ttype]).astype(np.float32).reshape(-1)


def _to_bf16(f32: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(f32, dtype=np.float32), gguf.GGMLQuantizationType.BF16).tobytes()


def extract_from_model_gguf(gguf_path: Path, out: Path) -> int:
    """Extract an in-file qwen4exp MTP block (blk.<n_trunk>.*) directly from a model GGUF shard into mtp/rt."""
    import gguf_reader as G
    g = G.GGUFFile(gguf_path)
    md = g.metadata
    arch = md.get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"{gguf_path.name}: expected general.architecture == 'qwen4exp', got {arch!r}")
    bc = int(md["qwen4exp.block_count"])
    n_mtp = int(md.get("qwen4exp.nextn_predict_layers", 0))
    if n_mtp < 1:
        raise ValueError(f"{gguf_path.name}: qwen4exp.nextn_predict_layers is {n_mtp}, no in-file MTP block")
    il = bc - n_mtp
    n_embd = int(md["qwen4exp.embedding_length"])
    n_ff = int(md["qwen4exp.expert_feed_forward_length"])
    n_expert = int(md["qwen4exp.expert_count"])
    hc = int(md.get("qwen4exp.hyper_connection.count", 4))
    hc_lr = int(md.get("qwen4exp.hyper_connection.low_rank", 256))
    hc_dim = hc * n_embd

    tens = {t.name: t for t in g.tensors}
    mm = np.memmap(gguf_path, dtype=np.uint8, mode="r")

    def tbytes(name: str) -> np.ndarray:
        t = tens[name]
        n = t.expected_bytes()
        return mm[g.data_start + t.offset: g.data_start + t.offset + n]

    prefix = f"blk.{il}."
    # ---- 1. Routed experts -> native experts.bin + experts.txt
    tg = tens[prefix + "ffn_gate_exps.weight"]
    tu = tens[prefix + "ffn_up_exps.weight"]
    td = tens[prefix + "ffn_down_exps.weight"]
    if tg.type_id != tu.type_id:
        raise ValueError(f"MTP layer {il}: gate ({tg.type_name}) and up ({tu.type_name}) types differ")
    gu_type, d_type = tg.type_id, td.type_id
    g_raw = tbytes(tg.name).reshape(n_expert, -1)
    u_raw = tbytes(tu.name).reshape(n_expert, -1)
    d_raw = tbytes(td.name).reshape(n_expert, -1)
    blob_bytes = g_raw.shape[1] + u_raw.shape[1] + d_raw.shape[1]
    with open(out / "experts.bin", "wb") as f:
        for e in range(n_expert):
            f.write(g_raw[e].tobytes())
            f.write(u_raw[e].tobytes())
            f.write(d_raw[e].tobytes())
    (out / "experts.txt").write_text(
        f"format native\n"
        f"gu_type {gu_type}\n"
        f"d_type {d_type}\n"
        f"n_expert {n_expert}\n"
        f"n_embd {n_embd}\n"
        f"n_ff {n_ff}\n"
        f"blob_bytes {blob_bytes}\n",
        encoding="utf-8",
    )
    exp_bytes = n_expert * blob_bytes

    # ---- 2. Dense tensors -> dense.bin + dense.txt
    # Note: llama.cpp's GGUF converter already folded GemmaRMSNorm (1 + w) into every F32 norm tensor!
    items: list[tuple[str, str, int, int, bytes]] = []

    def add_f32(dst_name: str, src_name: str):
        t = tens[src_name]
        arr = _to_f32(tbytes(src_name), t.type_name).astype("<f4")
        items.append((dst_name, "f32", 1, arr.size, arr.tobytes()))

    def add_mat(dst_name: str, f32_2d: np.ndarray, kind: str):
        rows, cols = f32_2d.shape
        raw = q8_0(f32_2d) if kind == "q8_0" else _to_bf16(f32_2d)
        items.append((dst_name, kind, rows, cols, raw))

    def load_2d(src_name: str) -> np.ndarray:
        t = tens[src_name]
        ne0, ne1 = int(t.shape[0]), int(t.shape[1])
        return _to_f32(tbytes(src_name), t.type_name).reshape(ne1, ne0)

    # Norms (already 1+w folded in GGUF)
    add_f32("pre_fc_norm_embedding.weight", prefix + "nextn.enorm.weight")
    add_f32("pre_fc_norm_hidden.weight", prefix + "nextn.hnorm.weight")
    add_f32("attn_hyper_connection.hc_norm.weight", prefix + "hc_attn_norm.weight")
    add_f32("mlp_hyper_connection.hc_norm.weight", prefix + "hc_ffn_norm.weight")
    add_f32("hyper_connection_mixer.hc_norm.weight", prefix + "nextn.hc_head_norm.weight")
    add_f32("self_attn.q_norm.weight", prefix + "attn_q_norm.weight")
    add_f32("self_attn.k_norm.weight", prefix + "attn_k_norm.weight")

    # eh_proj [2*n_embd, n_embd] in GGUF -> (n_embd, 2*n_embd): cols [:n_embd] = fc_embedding, cols [n_embd:] = fc_hidden
    eh = load_2d(prefix + "nextn.eh_proj.weight")
    assert eh.shape == (n_embd, 2 * n_embd), eh.shape
    add_mat("fc_embedding.weight", eh[:, :n_embd], "q8_0")
    add_mat("fc_hidden.weight", eh[:, n_embd:], "q8_0")

    # Attention & shared expert projections (Q8_0)
    for dst_name, src_suf in (
        ("self_attn.q_proj.weight", "attn_q.weight"),
        ("self_attn.k_proj.weight", "attn_k.weight"),
        ("self_attn.v_proj.weight", "attn_v.weight"),
        ("self_attn.o_proj.weight", "attn_output.weight"),
        ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight"),
        ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"),
        ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight"),
    ):
        add_mat(dst_name, load_2d(prefix + src_suf), "q8_0")

    # Hyper-connection projections (BF16; handle both fused *_down_inject and separate *_down / *_inject)
    for hc_dst, hc_src in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        fused_name = prefix + f"{hc_src}_down_inject.weight"
        if fused_name in tens:
            di = load_2d(fused_name)
            assert di.shape == (hc_lr + hc, hc_dim), di.shape
            add_mat(f"{hc_dst}.input_mix_weight_down.weight", di[:hc_lr], "bf16")
            add_mat(f"{hc_dst}.block_inject_weight.weight", di[hc_lr:], "bf16")
        else:
            add_mat(f"{hc_dst}.input_mix_weight_down.weight", load_2d(prefix + f"{hc_src}_down.weight"), "bf16")
            add_mat(f"{hc_dst}.block_inject_weight.weight", load_2d(prefix + f"{hc_src}_inject.weight"), "bf16")
        add_mat(f"{hc_dst}.input_mix_weight_up.weight", load_2d(prefix + f"{hc_src}_up.weight"), "bf16")

    # Final HC mixer (BF16)
    add_mat("hyper_connection_mixer.input_mix_weight_down.weight", load_2d(prefix + "nextn.hc_head_down.weight"), "bf16")
    add_mat("hyper_connection_mixer.input_mix_weight_up.weight", load_2d(prefix + "nextn.hc_head_up.weight"), "bf16")

    # Routers (BF16)
    add_mat("mlp.gate.weight", load_2d(prefix + "ffn_gate_inp.weight"), "bf16")
    sh_gate = _to_f32(tbytes(prefix + "ffn_gate_inp_shexp.weight"), tens[prefix + "ffn_gate_inp_shexp.weight"].type_name)
    add_mat("mlp.shared_expert_gate.weight", sh_gate.reshape(1, n_embd), "bf16")

    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, rows, cols, raw in items:
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"extracted blk.{il} MTP: experts.bin {exp_bytes} B [native {tg.type_name}/{td.type_name}], "
          f"dense.bin {off} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-model-gguf", action="store_true",
                    help="extract in-file blk.<n_trunk>.* MTP tensors directly from a qwen4exp model GGUF")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.from_model_gguf:
        return extract_from_model_gguf(Path(a.gguf), out)
    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}
    gu_t = tens["mtp.layers.0.mlp.experts.gate_up_proj"]
    dn_t = tens["mtp.layers.0.mlp.experts.down_proj"]
    gu_type = int(gu_t.tensor_type)
    d_type = int(dn_t.tensor_type)
    gu = np.asarray(gu_t.data)
    dn = np.asarray(dn_t.data)
    exp_meta = out / "experts.txt"
    q2_0_id = int(gguf.GGMLQuantizationType.Q2_0)
    if gu_type == q2_0_id and d_type == q2_0_id:
        assert gu.shape == (NE, 2 * FF, 720) and dn.shape == (NE, H, 180), (gu.shape, dn.shape)
        with open(out / "experts.bin", "wb") as f:
            for e in range(NE):
                f.write(blob_of(gu[e], dn[e]))
        if exp_meta.exists():
            exp_meta.unlink()
        exp_bytes = NE * BLOB
        exp_desc = "q2_0 (s2)"
    else:
        gu_enum = gguf.GGMLQuantizationType(gu_type)
        d_enum = gguf.GGMLQuantizationType(d_type)
        gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
        d_blk, d_bsz = gguf.GGML_QUANT_SIZES[d_enum]
        if H % gu_blk != 0 or FF % d_blk != 0:
            raise ValueError(f"expert dims ({H}, {FF}) incompatible with {gu_enum.name}/{d_enum.name} blocks ({gu_blk}, {d_blk})")
        gu_row = (H // gu_blk) * gu_bsz
        d_row = (FF // d_blk) * d_bsz
        assert gu.shape == (NE, 2 * FF, gu_row) and dn.shape == (NE, H, d_row), (
            f"unexpected shapes {gu.shape}, {dn.shape}; expected ({NE}, {2 * FF}, {gu_row}), ({NE}, {H}, {d_row})"
        )
        # NativeExpertLayout: [gate rows (FF, gu_row) | up rows (FF, gu_row) | down rows (H, d_row)] in raw GGUF blocks.
        blob_bytes = 2 * FF * gu_row + H * d_row
        with open(out / "experts.bin", "wb") as f:
            for e in range(NE):
                part = np.ascontiguousarray(gu[e]).tobytes() + np.ascontiguousarray(dn[e]).tobytes()
                assert len(part) == blob_bytes, len(part)
                f.write(part)
        exp_meta.write_text(
            f"format native\n"
            f"gu_type {gu_type}\n"
            f"d_type {d_type}\n"
            f"n_expert {NE}\n"
            f"n_embd {H}\n"
            f"n_ff {FF}\n"
            f"blob_bytes {blob_bytes}\n",
            encoding="utf-8",
        )
        exp_bytes = NE * blob_bytes
        exp_desc = f"native {gu_enum.name}/{d_enum.name}"
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, t in tens.items():
            if "experts." in name:
                continue
            short = name[len("mtp."):]
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            data = np.asarray(t.data)
            if int(t.tensor_type) == 0:        # F32 norm weights: raw GemmaRMSNorm w -> 1 + w
                arr = (data.astype(np.float32) + 1.0)
                raw, kind, rows, cols = arr.tobytes(), "f32", 1, arr.size
            else:                              # BF16
                u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
                u16 = u16.reshape(data.shape[0], -1)
                rows, cols = u16.shape
                if short in Q8:
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                    raw, kind = q8_0(f32), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {exp_bytes} B [{exp_desc}], dense.bin {off} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
