#!/usr/bin/env python3
"""Create Qwen4-35B-A3B-S8-Turbo-00001-of-00002.gguf optimized for ARMv8.0-A Galaxy S8 (Exynos 8895).

Re-quantizes resident dense 2D weights for faster ARMv8.0-A NEON execution and lower RAM:
  - F32 MoE routers (ffn_gate_inp.weight, 84 MB) -> Q8_0 (22 MB, 3.75x smaller, near-lossless routing)
  - BF16 2D dense weights (ple_key/ple_value/indexer, 71 MB) -> Q8_0 (38 MB, eliminates SW BF16 emulation)
  - Q8_0 dense weights (hc_*_down_inject, 185 MB) -> Q4_0 (98 MB, halves #1 slowest op bandwidth)
  - Q5_K & Q4_K dense weights (attn_ssm, shexp, hyper_conn, output.weight) -> Q4_0 (fastest ARMv8.0 NEON dot)

All 7.85 GB (7.31 GiB) of routed experts (*_exps.weight), token_embd.weight, 1D norms/biases, nextn.*
tensors, and GGUF split metadata are copied bit-for-bit untouched so the output pairs directly with
the existing 00002-of-00002.gguf engram file (11.52 GB / 10.73 GiB).

Note on MTP block blk.40: the 14 standard 2D attention/router/shared-expert matrices in blk.40 match
the same dense rules and are converted along with blk.0..39 (489 converted tensors total, reducing
shard 1 file size by 235,388,928 bytes / 224.48 MiB). Standard inference runs blk.0..39 only.
"""
import argparse
import os
import struct
import time
import numpy as np
import gguf
from gguf import GGMLQuantizationType as QType


def choose_target_type(t):
    name = t.name
    tt = t.tensor_type
    # Never touch routed experts, token_embd, nextn.* MTP projections, or 1D/tiny tensors.
    # (Standard 2D dense/router weights in blk.40 are converted with blk.0..39; total = 489 tensors.)
    if "_exps." in name or name == "token_embd.weight" or "nextn." in name:
        return None
    if len(t.shape) != 2 or t.n_bytes < 65536:
        return None
    ne0 = int(t.shape[0])
    if ne0 % 32 != 0:
        return None

    # Routers: F32 -> Q8_0 (preserves top-k routing fidelity while cutting 3.75x bandwidth)
    if tt == QType.F32 and "ffn_gate_inp" in name:
        return QType.Q8_0
    # BF16 dense matrices -> Q8_0 (kills slow ARMv8.0 software BF16 conversion)
    if tt == QType.BF16:
        return QType.Q8_0
    # Heavy Q8_0 / Q5_K / Q4_K dense matrices -> fast ARMv8.0 NEON Q4_0
    if tt in (QType.Q8_0, QType.Q5_K, QType.Q4_K):
        return QType.Q4_0
    return None


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_root = os.environ.get("BMOE_MODELS_DIR", os.path.join(repo_root, "models"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(models_root, "UD-IQ1_S", "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"))
    ap.add_argument("--dst", default=os.path.join(models_root, "S8-Turbo", "Qwen4-35B-A3B-S8-Turbo-00001-of-00002.gguf"))
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(args.dst), exist_ok=True)
    reader = gguf.GGUFReader(args.src)

    # Read exact original header KV bytes up to tensor infos by reconstructing with GGUFWriter
    arch_field = reader.get_field("general.architecture")
    arch = str(bytes(arch_field.parts[-1]), "utf-8") if arch_field else "qwen4exp"

    # Build raw GGUF v3 binary preserving exact KV section from source file!
    # Locate exact byte boundary between KV section and tensor-info section in src
    with open(args.src, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF"
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def skip_str():
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, os.SEEK_CUR)

        fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip_val(vt):
            if vt in fixed:
                f.seek(fixed[vt], os.SEEK_CUR)
            elif vt == 8:
                skip_str()
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in fixed:
                    f.seek(fixed[et] * cnt, os.SEEK_CUR)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                raise ValueError(f"Unknown GGUF value type {vt}")

        for _ in range(n_kv):
            skip_str()
            vt = struct.unpack("<I", f.read(4))[0]
            skip_val(vt)
        kv_end_pos = f.tell()
        f.seek(0)
        header_and_kv = f.read(kv_end_pos)

    alignment = 32
    af = reader.get_field("general.alignment")
    if af is not None:
        alignment = int(af.parts[-1][0])

    # Plan every tensor: either passthrough from src or re-quantized
    plans = []
    converted_bytes_before = 0
    converted_bytes_after = 0
    converted_count = 0
    cur_offset = 0

    for t in reader.tensors:
        target = choose_target_type(t)
        if target is not None:
            ne_total = int(np.prod(t.shape))
            if target == QType.Q4_0:
                new_nbytes = (ne_total // 32) * 18
            elif target == QType.Q8_0:
                new_nbytes = (ne_total // 32) * 34
            else:
                raise ValueError(target)
            converted_bytes_before += t.n_bytes
            converted_bytes_after += new_nbytes
            converted_count += 1
            out_type = int(target)
            out_nbytes = new_nbytes
        else:
            out_type = int(t.tensor_type)
            out_nbytes = t.n_bytes

        # Align tensor offset
        rem = cur_offset % alignment
        if rem:
            cur_offset += alignment - rem
        plans.append((t, target, out_type, out_nbytes, cur_offset))
        cur_offset += out_nbytes

    print(
        f"Planned {len(plans)} tensors ({converted_count} dense tensors re-quantized): "
        f"{converted_bytes_before/1e6:.1f} MB -> {converted_bytes_after/1e6:.1f} MB "
        f"(saved {(converted_bytes_before - converted_bytes_after)/1e6:.1f} MB RAM)"
    )

    # Serialize tensor info table
    ti_buf = bytearray()
    for t, _target, out_type, _out_nbytes, off in plans:
        nb = t.name.encode("utf-8")
        ti_buf += struct.pack("<Q", len(nb)) + nb
        ti_buf += struct.pack("<I", len(t.shape))
        for d in t.shape:
            ti_buf += struct.pack("<Q", int(d))
        ti_buf += struct.pack("<IQ", out_type, off)

    data_start = len(header_and_kv) + len(ti_buf)
    rem = data_start % alignment
    pad0 = (alignment - rem) if rem else 0

    # Write output GGUF streaming from src
    with open(args.src, "rb") as fsrc, open(args.dst, "wb") as fdst:
        fdst.write(header_and_kv)
        fdst.write(ti_buf)
        if pad0:
            fdst.write(b"\x00" * pad0)
        base_pos = fdst.tell()

        done_conv = 0
        for idx, (t, target, _out_type, out_nbytes, off) in enumerate(plans):
            want_pos = base_pos + off
            cur_pos = fdst.tell()
            if want_pos > cur_pos:
                fdst.write(b"\x00" * (want_pos - cur_pos))
            assert fdst.tell() == want_pos

            if target is not None:
                dq = gguf.quants.dequantize(t.data, t.tensor_type)
                q = gguf.quants.quantize(dq, target)
                raw = q.tobytes()
                assert len(raw) == out_nbytes, f"{t.name}: {len(raw)} != {out_nbytes}"
                fdst.write(raw)
                done_conv += 1
                if done_conv % 50 == 0 or done_conv == converted_count:
                    print(f"  re-quantized {done_conv}/{converted_count} dense tensors ({time.time()-t0:.1f}s)")
            else:
                fsrc.seek(t.data_offset)
                left = t.n_bytes
                while left > 0:
                    chunk = fsrc.read(min(16 * 1024 * 1024, left))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF copying {t.name}")
                    fdst.write(chunk)
                    left -= len(chunk)

    dt = time.time() - t0
    sz_gb = os.path.getsize(args.dst) / 1e9
    print(f"DONE in {dt:.1f}s -> {args.dst} ({sz_gb:.2f} GB)")


if __name__ == "__main__":
    main()
