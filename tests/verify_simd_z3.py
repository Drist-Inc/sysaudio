#!/usr/bin/env python3
"""
Formal Z3 SMT verification for sysaudio SIMD RTCD and integer arithmetic tricks.

Proves:
  1. RTCD #UD-freedom: select_x86_backend() never dispatches Avx2 or Avx512 without
     all required CPUID + XCR0 bits set (and mandatory SAT mutant refutations).
  2. pmaddwd(x, x) unsigned 32-bit exactness: for all int16_t (a, b),
     ZeroExt32->64(BitVec32(a^2 + b^2)) == int64(a)^2 + int64(b)^2 (including (-32768, -32768)).
  3. Half-step shift rounding exactness: for all int32_t t in [-65536, 65534],
     ((t - (t > -1 ? -1 : 0)) >> 1) equals round-half-away-from-zero of t/2.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import z3

K_FMA = 1 << 12
K_OSXSAVE = 1 << 27
K_AVX = 1 << 28
K_AVX2 = 1 << 5
K_AVX512F = 1 << 16
K_AVX512VL = 1 << 31
K_XCR0_AVX = 0x6
K_XCR0_AVX512 = 0xE6

SCALAR, BASELINE, AVX2, AVX512 = 0, 1, 2, 3


def model_select(
    max_leaf,
    ecx1,
    ebx7,
    xcr0,
    compiled_baseline,
    compiled_avx2,
    compiled_avx512,
    *,
    drop_osxsave=False,
    drop_xcr0_avx=False,
    drop_xcr0_avx512=False,
    drop_fma=False,
    drop_avx2=False,
    drop_avx512f=False,
    drop_avx512vl=False,
):
    has_leaf7 = z3.UGE(max_leaf, z3.BitVecVal(7, 32))
    ecx_mask = K_AVX | (0 if drop_osxsave else K_OSXSAVE) | (0 if drop_fma else K_FMA)
    has_avx_fma_os = (ecx1 & ecx_mask) == ecx_mask
    xcr0_avx_ok = z3.BoolVal(True) if drop_xcr0_avx else ((xcr0 & K_XCR0_AVX) == K_XCR0_AVX)
    avx2_bit_ok = z3.BoolVal(True) if drop_avx2 else ((ebx7 & K_AVX2) == K_AVX2)
    has_avx2 = z3.And(has_leaf7, has_avx_fma_os, xcr0_avx_ok, avx2_bit_ok)

    xcr0_512_ok = z3.BoolVal(True) if drop_xcr0_avx512 else ((xcr0 & K_XCR0_AVX512) == K_XCR0_AVX512)
    mask_512 = (0 if drop_avx512f else K_AVX512F) | (0 if drop_avx512vl else K_AVX512VL)
    bits_512_ok = (ebx7 & mask_512) == mask_512
    has_avx512 = z3.And(has_avx2, xcr0_512_ok, bits_512_ok)

    return z3.If(
        z3.And(compiled_avx512, has_avx512),
        AVX512,
        z3.If(
            z3.And(compiled_avx2, has_avx2),
            AVX2,
            z3.If(compiled_baseline, BASELINE, SCALAR),
        ),
    )


def hw_supports_avx2(max_leaf, ecx1, ebx7, xcr0):
    return z3.And(
        z3.UGE(max_leaf, z3.BitVecVal(7, 32)),
        (ecx1 & (K_OSXSAVE | K_AVX | K_FMA)) == (K_OSXSAVE | K_AVX | K_FMA),
        (xcr0 & K_XCR0_AVX) == K_XCR0_AVX,
        (ebx7 & K_AVX2) == K_AVX2,
    )


def hw_supports_avx512(max_leaf, ecx1, ebx7, xcr0):
    return z3.And(
        hw_supports_avx2(max_leaf, ecx1, ebx7, xcr0),
        (xcr0 & K_XCR0_AVX512) == K_XCR0_AVX512,
        (ebx7 & (K_AVX512F | K_AVX512VL)) == (K_AVX512F | K_AVX512VL),
    )


def prove_rtcd_ud_freedom():
    max_leaf = z3.BitVec("max_leaf", 32)
    ecx1 = z3.BitVec("ecx1", 32)
    ebx7 = z3.BitVec("ebx7", 32)
    xcr0 = z3.BitVec("xcr0", 64)
    cb, c2, c5 = z3.Bools("cb c2 c5")

    selected = model_select(max_leaf, ecx1, ebx7, xcr0, cb, c2, c5)
    unsafe = z3.Or(
        z3.And(selected == AVX2, z3.Not(hw_supports_avx2(max_leaf, ecx1, ebx7, xcr0))),
        z3.And(selected == AVX512, z3.Not(hw_supports_avx512(max_leaf, ecx1, ebx7, xcr0))),
    )

    s = z3.Solver()
    s.add(unsafe)
    assert s.check() == z3.unsat, f"RTCD #UD-freedom FAILED: {s.model()}"

    # Mandatory SAT mutant refutations
    mutants = [
        ("drop_osxsave", dict(drop_osxsave=True)),
        ("drop_xcr0_avx", dict(drop_xcr0_avx=True)),
        ("drop_xcr0_avx512", dict(drop_xcr0_avx512=True)),
        ("drop_fma", dict(drop_fma=True)),
        ("drop_avx2", dict(drop_avx2=True)),
        ("drop_avx512f", dict(drop_avx512f=True)),
        ("drop_avx512vl", dict(drop_avx512vl=True)),
    ]
    for name, kwargs in mutants:
        sel_m = model_select(max_leaf, ecx1, ebx7, xcr0, cb, c2, c5, **kwargs)
        unsafe_m = z3.Or(
            z3.And(sel_m == AVX2, z3.Not(hw_supports_avx2(max_leaf, ecx1, ebx7, xcr0))),
            z3.And(sel_m == AVX512, z3.Not(hw_supports_avx512(max_leaf, ecx1, ebx7, xcr0))),
        )
        sm = z3.Solver()
        sm.add(unsafe_m)
        assert sm.check() == z3.sat, f"Mutant {name} was NOT refuted!"


def prove_pmaddwd_unsigned_exactness():
    a = z3.BitVec("a", 16)
    b = z3.BitVec("b", 16)
    a32 = z3.SignExt(16, a)
    b32 = z3.SignExt(16, b)
    pmaddwd_res = a32 * a32 + b32 * b32  # 32-bit wraparound = pmaddwd
    simd_u64 = z3.ZeroExt(32, pmaddwd_res)

    a64 = z3.SignExt(48, a)
    b64 = z3.SignExt(48, b)
    exact_u64 = a64 * a64 + b64 * b64

    s = z3.Solver()
    s.add(simd_u64 != exact_u64)
    assert s.check() == z3.unsat, f"pmaddwd exactness FAILED: {s.model()}"


def prove_half_step_shift_rounding():
    t = z3.BitVec("t", 32)
    s = z3.Solver()
    s.add(t >= z3.BitVecVal(-65536, 32))
    s.add(t <= z3.BitVecVal(65534, 32))

    # SIMD trick: t_biased = t + (t >= 0 ? 1 : 0); res = t_biased >> 1 (arithmetic)
    biased = t + z3.If(t > z3.BitVecVal(-1, 32), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
    simd_res = biased >> 1  # Z3 '>>' on BitVec is arithmetic shift right

    # Reference round-half-away-from-zero of t/2:
    # if t >= 0: (t + 1) / 2 (truncating); if t < 0: (t - 1) / 2 (truncating towards zero)
    ref_res = z3.If(
        t >= z3.BitVecVal(0, 32),
        (t + z3.BitVecVal(1, 32)) / z3.BitVecVal(2, 32),
        (t - z3.BitVecVal(1, 32)) / z3.BitVecVal(2, 32),
    )

    s.add(simd_res != ref_res)
    assert s.check() == z3.unsat, f"Half-step rounding FAILED: {s.model()}"


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for rel in ("tests/verify_simd_z3.py", "src/pcm.cpp", "src/pcm_avx2.cpp", "src/pcm_avx512.cpp"):
        h.update((repo_root / rel).read_bytes())
        h.update(b"\0")
    k_hash = h.hexdigest()

    cache_dir = os.environ.get("SYSAUDIO_PROOF_CACHE")
    cache_file = Path(cache_dir) / f"z3_{k_hash}.json" if cache_dir else None
    if cache_file and cache_file.exists():
        if json.loads(cache_file.read_text(encoding="utf-8")).get("ok"):
            print(f"[CACHE HIT] verify_simd_z3 K-hash={k_hash[:16]}")
            return 0

    prove_rtcd_ud_freedom()
    prove_pmaddwd_unsigned_exactness()
    prove_half_step_shift_rounding()
    print(f"[CACHE MISS] verify_simd_z3 K-hash={k_hash[:16]} PASSED (RTCD #UD-freedom + 7 mutants + pmaddwd + rounding)")
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"ok": True, "k_hash": k_hash}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
