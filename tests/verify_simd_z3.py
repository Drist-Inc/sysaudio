#!/usr/bin/env python3
"""Formal Z3 SMT verification for sysaudio SIMD RTCD and integer arithmetic tricks.

Powered by the unified `simd_verify.smt` ProofSuite and `simd_verify.cache`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
VENDOR_DIR = TESTS_DIR / "_vendor" / "simd-verify" / "src"
if str(VENDOR_DIR) not in sys.path:
    sys.path.append(str(VENDOR_DIR))

import z3  # noqa: E402

from simd_verify.cache import ProofCache, compute_sources_khash  # noqa: E402
from simd_verify.smt import (  # noqa: E402
    CPUID1_ECX_AVX,
    CPUID1_ECX_FMA,
    CPUID1_ECX_OSXSAVE,
    CPUID7_EBX_AVX2,
    CPUID7_EBX_AVX512F,
    CPUID7_EBX_AVX512VL,
    XCR0_AVX512_MASK,
    XCR0_AVX_MASK,
    ProofSuite,
    prove_x86_rtcd_ud_freedom,
)

SCALAR, BASELINE, AVX2, AVX512 = 0, 1, 2, 3


def run_proofs() -> None:
    suite = ProofSuite(timeout_ms=30_000, verbose=False)
    cb, c2, c5 = z3.Bools("cb c2 c5")

    def select(
        max_leaf, ecx1, ebx7, _ecx7, _eax7_1, xcr0, *,
        drop_osxsave=False,
        drop_xcr0_avx=False,
        drop_xcr0_avx512=False,
        drop_fma=False,
        drop_avx2=False,
        drop_avx512f=False,
        drop_avx512vl=False,
    ):
        has_leaf7 = z3.UGE(max_leaf, z3.BitVecVal(7, 32))
        ecx_mask = (
            CPUID1_ECX_AVX
            | (0 if drop_osxsave else CPUID1_ECX_OSXSAVE)
            | (0 if drop_fma else CPUID1_ECX_FMA)
        )
        has_avx_fma_os = (ecx1 & ecx_mask) == ecx_mask
        xcr0_avx_ok = z3.BoolVal(True) if drop_xcr0_avx else ((xcr0 & XCR0_AVX_MASK) == XCR0_AVX_MASK)
        avx2_bit_ok = z3.BoolVal(True) if drop_avx2 else ((ebx7 & CPUID7_EBX_AVX2) == CPUID7_EBX_AVX2)
        has_avx2 = z3.And(has_leaf7, has_avx_fma_os, xcr0_avx_ok, avx2_bit_ok)

        xcr0_512_ok = z3.BoolVal(True) if drop_xcr0_avx512 else ((xcr0 & XCR0_AVX512_MASK) == XCR0_AVX512_MASK)
        mask_512 = (0 if drop_avx512f else CPUID7_EBX_AVX512F) | (0 if drop_avx512vl else CPUID7_EBX_AVX512VL)
        has_avx512 = z3.And(has_avx2, xcr0_512_ok, (ebx7 & mask_512) == mask_512)

        return z3.If(
            z3.And(c5, has_avx512),
            AVX512,
            z3.If(z3.And(c2, has_avx2), AVX2, z3.If(cb, BASELINE, SCALAR)),
        )

    def hw_avx2(max_leaf, ecx1, ebx7, _ecx7, _eax7_1, xcr0):
        return z3.And(
            z3.UGE(max_leaf, z3.BitVecVal(7, 32)),
            (ecx1 & (CPUID1_ECX_OSXSAVE | CPUID1_ECX_AVX | CPUID1_ECX_FMA))
            == (CPUID1_ECX_OSXSAVE | CPUID1_ECX_AVX | CPUID1_ECX_FMA),
            (xcr0 & XCR0_AVX_MASK) == XCR0_AVX_MASK,
            (ebx7 & CPUID7_EBX_AVX2) == CPUID7_EBX_AVX2,
        )

    def hw_avx512(max_leaf, ecx1, ebx7, ecx7, eax7_1, xcr0):
        return z3.And(
            hw_avx2(max_leaf, ecx1, ebx7, ecx7, eax7_1, xcr0),
            (xcr0 & XCR0_AVX512_MASK) == XCR0_AVX512_MASK,
            (ebx7 & (CPUID7_EBX_AVX512F | CPUID7_EBX_AVX512VL))
            == (CPUID7_EBX_AVX512F | CPUID7_EBX_AVX512VL),
        )

    prove_x86_rtcd_ud_freedom(
        suite,
        label="sysaudio_rtcd_ud_freedom",
        select_fn=select,
        hardware_reqs={AVX2: hw_avx2, AVX512: hw_avx512},
        mutant_specs=[
            ("drop_osxsave", {"drop_osxsave": True}),
            ("drop_xcr0_avx", {"drop_xcr0_avx": True}),
            ("drop_xcr0_avx512", {"drop_xcr0_avx512": True}),
            ("drop_fma", {"drop_fma": True}),
            ("drop_avx2", {"drop_avx2": True}),
            ("drop_avx512f", {"drop_avx512f": True}),
            ("drop_avx512vl", {"drop_avx512vl": True}),
        ],
    )

    # pmaddwd(x, x) unsigned 32-bit exactness (including (-32768, -32768))
    a, b = z3.BitVecs("a b", 16)
    a32, b32 = z3.SignExt(16, a), z3.SignExt(16, b)
    a64, b64 = z3.SignExt(48, a), z3.SignExt(48, b)
    suite.prove_unsat(
        "pmaddwd_unsigned_exactness",
        z3.ZeroExt(32, a32 * a32 + b32 * b32) != (a64 * a64 + b64 * b64),
    )

    # Half-step shift rounding exactness for t in [-65536, 65534]
    t = z3.BitVec("t", 32)
    biased = t + z3.If(t > z3.BitVecVal(-1, 32), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
    ref_res = z3.If(
        t >= z3.BitVecVal(0, 32),
        (t + z3.BitVecVal(1, 32)) / z3.BitVecVal(2, 32),
        (t - z3.BitVecVal(1, 32)) / z3.BitVecVal(2, 32),
    )
    suite.prove_unsat(
        "half_step_shift_rounding",
        (biased >> 1) != ref_res,
        assumptions=[t >= z3.BitVecVal(-65536, 32), t <= z3.BitVecVal(65534, 32)],
        check_vacuity=True,
    )
    suite.finish()


def main() -> int:
    repo_root = TESTS_DIR.parent
    k_hash = compute_sources_khash(
        repo_root,
        ("tests/verify_simd_z3.py", "src/pcm.cpp", "src/pcm_avx2.cpp", "src/pcm_avx512.cpp"),
    )
    cache = ProofCache(os.environ.get("SYSAUDIO_PROOF_CACHE", ""), "sysaudio_z3")
    if cache.load(k_hash) is not None:
        print(f"[CACHE HIT] verify_simd_z3 K-hash={k_hash[:16]}")
        return 0

    run_proofs()
    print(
        f"[CACHE MISS] verify_simd_z3 K-hash={k_hash[:16]} PASSED "
        "(RTCD #UD-freedom + 7 mutants + pmaddwd + rounding)"
    )
    cache.save(k_hash, {"k_hash": k_hash})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
