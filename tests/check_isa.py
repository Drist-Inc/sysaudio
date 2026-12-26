#!/usr/bin/env python3
"""
Binary ISA purity verifier for sysaudio static library (libsysaudio.a).

Decodes raw x86_64 instruction bytes from `objdump -d` to verify:
  - pcm.cpp.o & pcm_baseline.cpp.o: SSE2 baseline only (0 SSE3/SSSE3/SSE4/VEX/EVEX)
  - pcm_avx2.cpp.o: AVX2+FMA only (0 EVEX/AVX-512, 0 legacy SSE, vzeroupper present)
  - pcm_avx512.cpp.o: AVX-512F+VL+AVX2+FMA only (0 AVX-512BW, 0 AVX-512DQ, 0 legacy SSE, vzeroupper present)

Supports normalized ASM K-hash caching via SYSAUDIO_PROOF_CACHE and a built-in --self-test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

INSN_RE = re.compile(r"^\s*[0-9a-f]+:\s+((?:[0-9a-f]{2}\s)+)\s*(.*)$")
MEMBER_RE = re.compile(r"^In archive\s+|^([^\s:]+):\s+file format")

# Legacy SSE3 / SSSE3 / SSE4.1 / SSE4.2 mnemonics forbidden in baseline SSE2 TUs
SSE3_PLUS_MNEMONICS = {
    "addsubpd", "addsubps", "haddpd", "haddps", "hsubpd", "hsubps",
    "lddqu", "movddup", "movshdup", "movsldup", "fisttp",
    "pshufb", "phaddw", "phaddd", "phaddsw", "pmaddubsw", "phsubw", "phsubd",
    "phsubsw", "psignb", "psignw", "psignd", "pmulhrsw", "palignr", "pabsb",
    "pabsw", "pabsd",
    "blendpd", "blendps", "blendvpd", "blendvps", "dppd", "dpps", "extractps",
    "insertps", "movntdqa", "mpsadbw", "packusdw", "pblendvb", "pblendw",
    "pcmpeqq", "pextrb", "pextrd", "pextrq", "pextrw", "phminposuw", "pinsrb",
    "pinsrd", "pinsrq", "pmaxsb", "pmaxsd", "pmaxud", "pmaxuw", "pminsb",
    "pminsd", "pminud", "pminuw", "pmovsxbd", "pmovsxbq", "pmovsxbw",
    "pmovsxdq", "pmovsxwd", "pmovsxwq", "pmovzxbd", "pmovzxbq", "pmovzxbw",
    "pmovzxdq", "pmovzxwd", "pmovzxwq", "pmuldq", "pmulld", "ptest",
    "roundpd", "roundps", "roundsd", "roundss",
    "crc32", "pcmpestri", "pcmpestrm", "pcmpgtq", "pcmpistri", "pcmpistrm",
}

# AVX-512BW mnemonics (byte/word EVEX ops and 32/64-bit k-mask ops)
AVX512BW_MNEMONICS = {
    "vmovdqu8", "vmovdqu16", "vpabsb", "vpabsw", "vpaddb", "vpaddw",
    "vpaddsb", "vpaddsw", "vpaddusb", "vpaddusw", "vpavgb", "vpavgw",
    "vpcmpeqb", "vpcmpeqw", "vpcmpgtb", "vpcmpgtw", "vpcmpb", "vpcmpub",
    "vpcmpw", "vpcmpuw", "vpacksswb", "vpackssdw", "vpackuswb", "vpackusdw",
    "vpmaddubsw", "vpmaddwd", "vpmaxsb", "vpmaxsw", "vpmaxub", "vpmaxuw",
    "vpminsb", "vpminsw", "vpminub", "vpminuw", "vpmovb2m", "vpmovm2b",
    "vpmovw2m", "vpmovm2w", "vpmovwb", "vpmovswb", "vpmovuswb",
    "vpmulhrsw", "vpmulhuw", "vpmulhw", "vpmullw", "vpshufb", "vpshufhw",
    "vpshuflw", "vpsllvw", "vpsllw", "vpsravw", "vpsraw", "vpsrlvw", "vpsrlw",
    "vpsubb", "vpsubw", "vpsubsb", "vpsubsw", "vpsubusb", "vpsubusw",
    "vpunpckhbw", "vpunpckhwd", "vpunpcklbw", "vpunpcklwd", "vdbpsadbw",
    "vpermw", "vpermi2w", "vpermt2w", "vpblendmb", "vpblendmw", "vpbroadcastb",
    "vpbroadcastw", "vpmovsxbw", "vpmovzxbw", "kmovd", "kmovq", "kaddd", "kaddq",
    "kandd", "kandq", "kandnd", "kandnq", "knotd", "knotq", "kord", "korq",
    "kshiftld", "kshiftlq", "kshiftrd", "kshiftrq", "ktestd", "ktestq",
    "kunpckdq", "kunpckwd", "kxord", "kxorq", "kxnord", "kxnorq",
}

# AVX-512DQ mnemonics (dword/qword float logical ops, vpmullq, fpclass, range, kmovb)
AVX512DQ_MNEMONICS = {
    "vandps", "vandpd", "vandnps", "vandnpd", "vorps", "vorpd",
    "vxorps", "vxorpd", "vpmullq", "vfpclassps", "vfpclasspd", "vfpclassss",
    "vfpclasssd", "vrangeps", "vrangepd", "vrangess", "vrangesd",
    "vreduceps", "vreducepd", "vreducess", "vreducesd",
    "vcvtqq2ps", "vcvtqq2pd", "vcvtuqq2ps", "vcvtuqq2pd",
    "vcvtps2qq", "vcvtpd2qq", "vcvtps2uqq", "vcvtpd2uqq",
    "vcvttps2qq", "vcvttpd2qq", "vcvttps2uqq", "vcvttpd2uqq",
    "vpmovd2m", "vpmovm2d", "vpmovq2m", "vpmovm2q",
    "vextractf32x8", "vextracti32x8", "vinsertf32x8", "vinserti32x8",
    "vextractf64x2", "vextracti64x2", "vinsertf64x2", "vinserti64x2",
    "vbroadcastf32x2", "vbroadcasti32x2", "vbroadcastf32x8", "vbroadcasti32x8",
    "vbroadcastf64x2", "vbroadcasti64x2",
    "kmovb", "kaddb", "kandb", "kandnb", "knotb", "korb", "kshiftlb",
    "kshiftrb", "ktestb", "kxorb", "kxnorb", "kaddw", "ktestw",
}

LEGACY_SSE_OPS = {
    "movaps", "movups", "movapd", "movupd", "movss", "movsd", "movdqa", "movdqu",
    "addps", "addpd", "addss", "addsd", "subps", "subpd", "subss", "subsd",
    "mulps", "mulpd", "mulss", "mulsd", "divps", "divpd", "divss", "divsd",
    "maxps", "maxpd", "maxss", "maxsd", "minps", "minpd", "minss", "minsd",
    "andps", "andpd", "orps", "orpd", "xorps", "xorpd", "andnps", "andnpd",
    "paddd", "paddq", "paddw", "paddsw", "pmaddwd", "psrad", "packs", "packssdw",
    "punpcklwd", "punpckhwd", "punpckldq", "punpckhdq", "pxor", "pand", "por",
    "cvttps2dq", "cvtdq2ps", "cvtps2pd", "cvtss2sd", "cvtsd2ss", "cvtsi2ss", "cvtsi2sd",
    "comiss", "comisd", "ucomiss", "ucomisd", "cmpps", "cmppd", "shufps", "movhlps",
}


def decode_encoding(raw_bytes: list[int], mnemonic: str) -> set[str]:
    """Classify instruction encoding & required ISA extensions from raw bytes + mnemonic."""
    tags: set[str] = set()
    if not raw_bytes:
        return tags

    idx = 0
    # Skip legacy prefixes (operand size, address size, segment, lock/rep)
    while idx < len(raw_bytes) and raw_bytes[idx] in (
        0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3
    ):
        idx += 1

    b0 = raw_bytes[idx] if idx < len(raw_bytes) else 0
    mnem = mnemonic.lower()

    if b0 == 0x62 and idx + 4 < len(raw_bytes):
        # EVEX prefix (4 bytes: 0x62, P0, P1, P2) + opcode
        tags.add("EVEX")
        p0 = raw_bytes[idx + 1]
        p1 = raw_bytes[idx + 2]
        p2 = raw_bytes[idx + 3]
        opcode = raw_bytes[idx + 4]
        mm = p0 & 0x03
        pp = p1 & 0x03
        w = (p1 >> 7) & 1
        ll = (p2 >> 5) & 0x03

        if mnem in AVX512BW_MNEMONICS:
            tags.add("AVX512BW")
        if mnem in AVX512DQ_MNEMONICS:
            tags.add("AVX512DQ")

        # Raw-byte checks independent of disassembler spelling:
        # AVX-512DQ: EVEX 0F 54/55/56/57 (vandps/vandnps/vorps/vxorps / pd)
        if mm == 1 and opcode in (0x54, 0x55, 0x56, 0x57):
            tags.add("AVX512DQ")
        # AVX-512DQ: EVEX 0F38 40 W=1 (vpmullq)
        if mm == 2 and opcode == 0x40 and w == 1:
            tags.add("AVX512DQ")
        # AVX-512BW: EVEX 0F ED (vpaddsw), 0F F5 (vpmaddwd), 0F38 00 (vpshufb), 0F 6F/7F pp=3/2 W=0/1 (vmovdqu8/16)
        if mm == 1 and opcode in (0xED, 0xF5, 0x6B, 0x63, 0x67, 0xE5, 0xD5):
            tags.add("AVX512BW")
        if mm == 2 and opcode in (0x00, 0x04):
            tags.add("AVX512BW")
        if mm == 1 and opcode in (0x6F, 0x7F) and pp == 3:
            # EVEX.F2.0F.W0/W1 6F/7F -> vmovdqu8 (W=0) / vmovdqu16 (W=1) (AVX-512BW).
            # EVEX.F3.0F.W0/W1 6F/7F -> vmovdqu32 (W=0) / vmovdqu64 (W=1) (AVX-512F).
            tags.add("AVX512BW")
        if ll in (0, 1):
            tags.add("AVX512VL")
        else:
            tags.add("AVX512F")
    elif b0 in (0xC4, 0xC5):
        tags.add("VEX")
        if mnem.startswith("vfmadd") or mnem.startswith("vfmsub") or mnem.startswith("vfnmadd"):
            tags.add("FMA")
        if mnem in AVX512BW_MNEMONICS and mnem.startswith("k"):
            tags.add("AVX512BW")
        if mnem in AVX512DQ_MNEMONICS and mnem.startswith("k"):
            tags.add("AVX512DQ")
    else:
        if mnem in SSE3_PLUS_MNEMONICS:
            tags.add("SSE3+")
        if mnem in LEGACY_SSE_OPS:
            tags.add("LEGACY_SSE")
        if mnem == "vzeroupper":
            tags.add("VZEROUPPER")

    if mnem == "vzeroupper":
        tags.add("VZEROUPPER")
    return tags


def parse_objdump_members(disasm: str) -> dict[str, list[tuple[list[int], str, str]]]:
    members: dict[str, list[tuple[list[int], str, str]]] = {}
    current = "<root>"
    for line in disasm.splitlines():
        m_mem = MEMBER_RE.match(line)
        if m_mem and m_mem.group(1):
            current = m_mem.group(1)
            members.setdefault(current, [])
            continue
        m_ins = INSN_RE.match(line)
        if not m_ins:
            continue
        raw = [int(tok, 16) for tok in m_ins.group(1).strip().split()]
        asm_text = m_ins.group(2).strip()
        if not asm_text:
            continue
        mnem = asm_text.split()[0]
        members.setdefault(current, []).append((raw, mnem, asm_text))
    return members


def compute_k_hash(disasm: str) -> str:
    # Normalize addresses so relocations/offsets do not spuriously bust cache
    normalized = re.sub(r"^\s*[0-9a-f]+:", "ADDR:", disasm, flags=re.MULTILINE)
    script_src = Path(__file__).read_bytes()
    h = hashlib.sha256()
    h.update(script_src)
    h.update(b"\0")
    h.update(normalized.encode("utf-8"))
    return h.hexdigest()


def verify_archive(archive_path: Path) -> list[str]:
    proc = subprocess.run(
        ["objdump", "-d", str(archive_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    disasm = proc.stdout

    cache_dir = os.environ.get("SYSAUDIO_PROOF_CACHE")
    k_hash = compute_k_hash(disasm)
    cache_file = Path(cache_dir) / f"isa_{k_hash}.json" if cache_dir else None
    if cache_file and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("ok"):
            print(f"[CACHE HIT] check_isa K-hash={k_hash[:16]} ({archive_path.name})")
            return []

    members = parse_objdump_members(disasm)
    errors: list[str] = []

    for name, insns in members.items():
        if name.endswith("pcm.cpp.o") or name.endswith("pcm_baseline.cpp.o"):
            for raw, mnem, text in insns:
                tags = decode_encoding(raw, mnem)
                forbidden = tags & {"SSE3+", "VEX", "EVEX", "AVX512BW", "AVX512DQ"}
                if forbidden:
                    errors.append(f"{name}: forbidden {sorted(forbidden)} in '{text}'")

        elif name.endswith("pcm_avx2.cpp.o"):
            has_vzeroupper = False
            for raw, mnem, text in insns:
                tags = decode_encoding(raw, mnem)
                if "VZEROUPPER" in tags:
                    has_vzeroupper = True
                forbidden = tags & {"EVEX", "AVX512F", "AVX512VL", "AVX512BW", "AVX512DQ", "LEGACY_SSE"}
                if forbidden:
                    errors.append(f"{name}: forbidden {sorted(forbidden)} in '{text}'")
            if insns and not has_vzeroupper:
                errors.append(f"{name}: missing vzeroupper")

        elif name.endswith("pcm_avx512.cpp.o"):
            has_vzeroupper = False
            for raw, mnem, text in insns:
                tags = decode_encoding(raw, mnem)
                if "VZEROUPPER" in tags:
                    has_vzeroupper = True
                forbidden = tags & {"AVX512BW", "AVX512DQ", "LEGACY_SSE"}
                if forbidden:
                    errors.append(f"{name}: forbidden {sorted(forbidden)} in '{text}'")
            if insns and not has_vzeroupper:
                errors.append(f"{name}: missing vzeroupper")

    if not errors:
        print(f"[CACHE MISS] check_isa K-hash={k_hash[:16]} PASSED ({archive_path.name})")
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"ok": True, "k_hash": k_hash}), encoding="utf-8")
    return errors


def run_self_test() -> int:
    # Synthetic raw encodings for decoder verification
    cases = [
        # vpaddsw zmm0, zmm1, zmm2 -> EVEX 62 F1 75 48 ED C2 (AVX-512BW)
        ([0x62, 0xF1, 0x75, 0x48, 0xED, 0xC2], "vpaddsw", {"EVEX", "AVX512BW"}),
        # vpshufb zmm0, zmm1, zmm2 -> EVEX 62 F2 75 48 00 C2 (AVX-512BW)
        ([0x62, 0xF2, 0x75, 0x48, 0x00, 0xC2], "vpshufb", {"EVEX", "AVX512BW"}),
        # vmovdqu16 zmm0, [rdi] -> EVEX.512.F2.0F.W1 6F 07 -> 62 F1 FF 48 6F 07 (AVX-512BW)
        ([0x62, 0xF1, 0xFF, 0x48, 0x6F, 0x07], "vmovdqu16", {"EVEX", "AVX512BW"}),
        # vmovdqu64 zmm0, [rdi] -> EVEX.512.F3.0F.W1 6F 07 -> 62 F1 FE 48 6F 07 (AVX-512F ONLY)
        ([0x62, 0xF1, 0xFE, 0x48, 0x6F, 0x07], "vmovdqu64", {"EVEX", "AVX512F"}),
        # vandps zmm0, zmm1, zmm2 -> EVEX 62 F1 74 48 54 C2 (AVX-512DQ)
        ([0x62, 0xF1, 0x74, 0x48, 0x54, 0xC2], "vandps", {"EVEX", "AVX512DQ"}),
        # vxorps zmm0, zmm1, zmm2 -> EVEX 62 F1 74 48 57 C2 (AVX-512DQ)
        ([0x62, 0xF1, 0x74, 0x48, 0x57, 0xC2], "vxorps", {"EVEX", "AVX512DQ"}),
        # vpmullq zmm0, zmm1, zmm2 -> EVEX 62 F2 F5 48 40 C2 (AVX-512DQ)
        ([0x62, 0xF2, 0xF5, 0x48, 0x40, 0xC2], "vpmullq", {"EVEX", "AVX512DQ"}),
        # vpandd zmm0, zmm1, zmm2 -> EVEX 62 F1 75 48 DB C2 (AVX-512F ONLY, not BW/DQ)
        ([0x62, 0xF1, 0x75, 0x48, 0xDB, 0xC2], "vpandd", {"EVEX", "AVX512F"}),
        # vpmovsdw ymm0, zmm1 -> EVEX 62 F2 7E 48 23 C8 (AVX-512F ONLY)
        ([0x62, 0xF2, 0x7E, 0x48, 0x23, 0xC8], "vpmovsdw", {"EVEX", "AVX512F"}),
    ]
    for raw, mnem, expected in cases:
        got = decode_encoding(raw, mnem)
        if not expected.issubset(got):
            print(f"SELF-TEST FAIL: {mnem} expected {expected}, got {got}", file=sys.stderr)
            return 1
        if mnem in ("vpandd", "vpmovsdw", "vmovdqu64") and (got & {"AVX512BW", "AVX512DQ"}):
            print(f"SELF-TEST FAIL: {mnem} falsely flagged BW/DQ: {got}", file=sys.stderr)
            return 1
    print(f"check_isa.py --self-test: PASSED ({len(cases)}/{len(cases)} synthetic EVEX cases)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify x86_64 ISA purity of libsysaudio.a")
    parser.add_argument("archive", nargs="?", type=Path, help="Path to libsysaudio.a")
    parser.add_argument("--self-test", action="store_true", help="Run built-in EVEX decoder self-test")
    args = parser.parse_args()

    if args.self_test:
        rc = run_self_test()
        if rc != 0 or not args.archive:
            return rc

    if not args.archive:
        parser.error("archive path is required unless --self-test is used alone")

    errors = verify_archive(args.archive)
    if errors:
        for err in errors[:30]:
            print(f"ISA VIOLATION: {err}", file=sys.stderr)
        print(f"Total ISA violations: {len(errors)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
