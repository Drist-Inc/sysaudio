#!/usr/bin/env python3
"""Binary ISA purity verifier for libsysaudio.a (thin adapter over simd_verify)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
VENDOR_DIR = TESTS_DIR / "_vendor" / "simd-verify" / "src"
if str(VENDOR_DIR) not in sys.path:
    sys.path.append(str(VENDOR_DIR))

from simd_verify.cache import file_sha256  # noqa: E402
from simd_verify.isa import (  # noqa: E402
    PolicyError,
    audit_archive,
    load_policy_toml,
    run_decoder_self_test,
)

POLICY_PATH = TESTS_DIR / "verify.toml"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify x86_64 ISA purity of libsysaudio.a")
    parser.add_argument("archive", nargs="?", type=Path, help="Path to libsysaudio.a")
    parser.add_argument("--objdump", default="objdump")
    parser.add_argument("--self-test", action="store_true", help="Run built-in EVEX decoder self-test")
    parser.add_argument("--cache-dir", default=os.environ.get("SYSAUDIO_PROOF_CACHE", ""))
    args = parser.parse_args()

    if args.self_test:
        errs = run_decoder_self_test()
        if errs:
            for e in errs:
                print(f"SELF-TEST FAIL: {e}", file=sys.stderr)
            return 1
        print("check_isa.py --self-test: PASSED")
        if not args.archive:
            return 0

    if not args.archive:
        parser.error("archive path is required unless --self-test is used alone")

    try:
        policy = load_policy_toml(POLICY_PATH)
        res = audit_archive(
            args.archive,
            policy=policy,
            objdump=args.objdump,
            arch="x86_64",
            cache_dir=args.cache_dir,
            cache_prefix="sysaudio_isa",
            extra_cache_parts=(file_sha256(POLICY_PATH),),
        )
    except (OSError, ValueError, PolicyError) as exc:
        print(f"ISA VIOLATION: {exc}", file=sys.stderr)
        return 1

    if res.cache_hit:
        print(f"[CACHE HIT] check_isa K-hash={res.khash[:16]} ({args.archive.name})")
        return 0

    if not res.ok:
        for err in res.errors[:30]:
            print(f"ISA VIOLATION: {err}", file=sys.stderr)
        print(f"Total ISA violations: {len(res.errors)}", file=sys.stderr)
        return 1

    print(f"[CACHE MISS] check_isa K-hash={res.khash[:16]} PASSED ({args.archive.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
