#!/usr/bin/env python3
"""
Standalone Apple Silicon ARM64 + NEON Mach-O kernel generator for
deluair/oilhedge-silicon -> dist/oilhedge_arm64.

Zero libc / libm / libSystem imports (otool -L empty, nm -u empty rc=0),
ad-hoc codesigned, <= 65,536 bytes.

Enforces all 8 hardening rules:
  1. TOCTOU-free aliasing guard (open WITHOUT O_TRUNC, fstat64, dev+ino compare,
     ONLY THEN ftruncate + write loop + close rc check).
  2. Private MAP_PRIVATE|MAP_ANON input copy via read() loop before validation.
  3. IEEE-754 0x7FF finiteness guard on BOTH all inputs AND every output f64.
  4. Subnormal-safe branchless 2^54 _ln_2d and split-k Cody-Waite _exp_2d
     exposed via direct Mode 2 math probe.
  5. Clean ARM64 disassembly: compile-time assertions forbid x18, SP/XZR misuse,
     and udf instructions.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_BIN = REPO_ROOT / "dist" / "oilhedge_arm64"

# Register indices
SP = 31
XZR = 31

# macOS ARM64 BSD syscall numbers (verified via ABI probe)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

# macOS ARM64 struct stat64 offsets (sizeof=144)
STAT_ST_DEV = 0     # u32
STAT_ST_MODE = 4    # u16
STAT_ST_INO = 8     # u64
STAT_ST_SIZE = 96   # i64

O_RDONLY_NB = 0x0004       # O_RDONLY | O_NONBLOCK (never hang on FIFOs!)
O_WRONLY_CREAT_NB = 0x0205 # O_WRONLY (1) | O_CREAT (0x200) | O_NONBLOCK (4), NO O_TRUNC!
PROT_RW = 3
MAP_PRIV_ANON = 0x1002
FLAG_SEG_IDS = 1

# Exact exit codes matching c_ref/oilhedge_ref.c
EXIT_OK = 0
EXIT_BAD_ARGC = 10
EXIT_OPEN_IN = 11
EXIT_STAT_IN = 12
EXIT_OPEN_OUT = 13
EXIT_ALIAS = 14
EXIT_IO_READ = 15
EXIT_IO_WRITE = 16
EXIT_IO_CLOSE = 17
EXIT_BAD_HEADER = 20
EXIT_BAD_DIMS = 21
EXIT_NONFINITE_IN = 22
EXIT_DOMAIN = 23
EXIT_NONFINITE_OUT = 30

IN_MAGIC = 0x484C494F
OUT_MAGIC = 0x524C494F
CH_REC_DOUBLES = 36
SS_SUM_DOUBLES = 24

COND_MAP = {
    "eq": 0, "ne": 1, "cs": 2, "hs": 2, "cc": 3, "lo": 3,
    "mi": 4, "pl": 5, "vs": 6, "vc": 7, "hi": 8, "ls": 9,
    "ge": 10, "lt": 11, "gt": 12, "le": 13, "al": 14,
}


def f2u(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


class ConstPool:
    """16-byte aligned duplicated .2d constant pool indexed from x28."""

    def __init__(self) -> None:
        self.slots: list[tuple[int, int]] = []
        self.key_to_off: dict[tuple[int, int], int] = {}

    def add_u64_pair(self, lo: int, hi: int) -> int:
        key = (lo & 0xFFFFFFFFFFFFFFFF, hi & 0xFFFFFFFFFFFFFFFF)
        if key not in self.key_to_off:
            off = len(self.slots) * 16
            self.slots.append(key)
            self.key_to_off[key] = off
        return self.key_to_off[key]

    def add_u64(self, u: int) -> int:
        return self.add_u64_pair(u, u)

    def add_f64(self, x: float) -> int:
        return self.add_u64(f2u(x))

    def to_bytes(self) -> bytes:
        out = bytearray()
        for lo, hi in self.slots:
            out.extend(struct.pack("<QQ", lo, hi))
        return bytes(out)


class Arm64Asm:
    """Strict ARM64 + NEON instruction encoder with zero-x18 and SP/XZR guards."""

    def __init__(self) -> None:
        self.code: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.neon_count = 0

    @staticmethod
    def _gpr(r: int, allow_zr: bool = False) -> int:
        if r == 18:
            raise ValueError("Forbidden Darwin platform register x18")
        if not (0 <= r <= 31):
            raise ValueError(f"Bad GPR {r}")
        if r == 31 and not allow_zr:
            raise ValueError("Reg 31 (XZR) not allowed here")
        return r

    @staticmethod
    def _sp_gpr(r: int) -> int:
        if r == 18:
            raise ValueError("Forbidden Darwin platform register x18")
        if not (0 <= r <= 31):
            raise ValueError(f"Bad SP/GPR {r}")
        return r

    @staticmethod
    def _vreg(v: int) -> int:
        if not (0 <= v <= 31):
            raise ValueError(f"Bad V-reg {v}")
        return v

    def emit(self, word: int, is_neon: bool = False) -> None:
        self.code.append(word & 0xFFFFFFFF)
        if is_neon:
            self.neon_count += 1

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = len(self.code)

    # --- Branches & PC-relative ---
    def b(self, lbl: str) -> None:
        self.fixups.append((len(self.code), "b26", lbl))
        self.emit(0x14000000)

    def bl(self, lbl: str) -> None:
        self.fixups.append((len(self.code), "b26", lbl))
        self.emit(0x94000000)

    def b_cond(self, cond: str, lbl: str) -> None:
        c = COND_MAP[cond]
        self.fixups.append((len(self.code), "b19", lbl))
        self.emit(0x54000000 | c)

    def cbz(self, rt: int, lbl: str) -> None:
        rt = self._gpr(rt)
        self.fixups.append((len(self.code), "b19", lbl))
        self.emit(0xB4000000 | rt)

    def cbnz(self, rt: int, lbl: str) -> None:
        rt = self._gpr(rt)
        self.fixups.append((len(self.code), "b19", lbl))
        self.emit(0xB5000000 | rt)

    def cbz_w(self, rt: int, lbl: str) -> None:
        rt = self._gpr(rt)
        self.fixups.append((len(self.code), "b19", lbl))
        self.emit(0x34000000 | rt)

    def cbnz_w(self, rt: int, lbl: str) -> None:
        rt = self._gpr(rt)
        self.fixups.append((len(self.code), "b19", lbl))
        self.emit(0x35000000 | rt)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def adr(self, rd: int, lbl: str) -> None:
        rd = self._gpr(rd)
        self.fixups.append((len(self.code), "adr", lbl))
        self.emit(0x10000000 | rd)

    # --- System ---
    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntvct(self, rd: int) -> None:
        self.emit(0xD53BE040 | self._gpr(rd))

    def mrs_cntfrq(self, rd: int) -> None:
        self.emit(0xD53BE000 | self._gpr(rd))

    # --- Integer ALU ---
    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        self.emit(0xD2800000 | ((shift // 16) << 21) | ((imm16 & 0xFFFF) << 5) | self._gpr(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        self.emit(0xF2800000 | ((shift // 16) << 21) | ((imm16 & 0xFFFF) << 5) | self._gpr(rd))

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        self.emit(0x92800000 | ((shift // 16) << 21) | ((imm16 & 0xFFFF) << 5) | self._gpr(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        v = val & 0xFFFFFFFFFFFFFFFF
        if val < 0 and (~v & 0xFFFFFFFFFFFFFFFF) <= 0xFFFF:
            self.movn(rd, (~v) & 0xFFFF, 0)
            return
        chunks = [(v >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for i, ch in enumerate(chunks):
            if ch != 0 or (i == 0 and all(c == 0 for c in chunks)):
                if first:
                    self.movz(rd, ch, i * 16)
                    first = False
                else:
                    self.movk(rd, ch, i * 16)

    def mov_reg(self, rd: int, rm: int) -> None:
        # ORR Xd, XZR, Xm (only non-SP!)
        self.emit(0xAA0003E0 | (self._gpr(rm, allow_zr=True) << 16) | self._gpr(rd))

    def mov_sp(self, rd: int, rn: int) -> None:
        # ADD Xd/SP, Xn/SP, #0
        self.emit(0x91000000 | (self._sp_gpr(rn) << 5) | self._sp_gpr(rd))

    def add_imm(self, rd: int, rn: int, imm12: int, sh12: int = 0) -> None:
        assert 0 <= imm12 < 4096 and sh12 in (0, 1)
        self.emit(0x91000000 | (sh12 << 22) | (imm12 << 10) | (self._sp_gpr(rn) << 5) | self._sp_gpr(rd))

    def sub_imm(self, rd: int, rn: int, imm12: int, sh12: int = 0) -> None:
        assert 0 <= imm12 < 4096 and sh12 in (0, 1)
        self.emit(0xD1000000 | (sh12 << 22) | (imm12 << 10) | (self._sp_gpr(rn) << 5) | self._sp_gpr(rd))

    def subs_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0xF1000000 | (imm12 << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rd, allow_zr=True))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        self.subs_imm(XZR, rn, imm12)

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0x8B000000 | (self._gpr(rm) << 16) | (lsl << 10) | (self._gpr(rn) << 5) | self._gpr(rd))

    def sub_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0xCB000000 | (self._gpr(rm) << 16) | (lsl << 10) | (self._gpr(rn) << 5) | self._gpr(rd))

    def cmp_reg(self, rn: int, rm: int) -> None:
        self.emit(0xEB00001F | (self._gpr(rm, allow_zr=True) << 16) | (self._gpr(rn, allow_zr=True) << 5))

    def mul(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9B007C00 | (self._gpr(rm) << 16) | (self._gpr(rn) << 5) | self._gpr(rd))

    def umulh(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9BC07C00 | (self._gpr(rm) << 16) | (self._gpr(rn) << 5) | self._gpr(rd))

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B000000 | (self._gpr(rm) << 16) | (self._gpr(ra) << 10) | (self._gpr(rn) << 5) | self._gpr(rd))

    def msub(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B008000 | (self._gpr(rm) << 16) | (self._gpr(ra) << 10) | (self._gpr(rn) << 5) | self._gpr(rd))

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC00800 | (self._gpr(rm) << 16) | (self._gpr(rn) << 5) | self._gpr(rd))

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A000000 | (self._gpr(rm) << 16) | (self._gpr(rn) << 5) | self._gpr(rd))

    def tst_reg(self, rn: int, rm: int) -> None:
        self.emit(0xEA00001F | (self._gpr(rm) << 16) | (self._gpr(rn) << 5))

    def eor_reg(self, rd: int, rn: int, rm: int, shift_type: int = 0, imm6: int = 0) -> None:
        # shift_type: 0=LSL, 1=LSR, 2=ASR
        self.emit(0xCA000000 | (shift_type << 22) | (self._gpr(rm) << 16) | (imm6 << 10) | (self._gpr(rn) << 5) | self._gpr(rd))

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        # UBFM Xd, Xn, #shift, #63
        self.emit(0xD340FC00 | (shift << 16) | (self._gpr(rn) << 5) | self._gpr(rd))

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        immr = (64 - shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (self._gpr(rn) << 5) | self._gpr(rd))

    def asr_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        self.emit(0x9340FC00 | (shift << 16) | (self._gpr(rn) << 5) | self._gpr(rd))

    def csel(self, rd: int, rn: int, rm: int, cond: str) -> None:
        self.emit(0x9A800000 | (self._gpr(rm, allow_zr=True) << 16) | (COND_MAP[cond] << 12) | (self._gpr(rn, allow_zr=True) << 5) | self._gpr(rd))

    # --- Memory (GPR) ---
    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        assert off % 8 == 0 and 0 <= off <= 32760
        self.emit(0xF9400000 | ((off // 8) << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rt))

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        assert off % 8 == 0 and 0 <= off <= 32760
        self.emit(0xF9000000 | ((off // 8) << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rt, allow_zr=True))

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        assert off % 4 == 0 and 0 <= off <= 16380
        self.emit(0xB9400000 | ((off // 4) << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rt))

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        assert off % 4 == 0 and 0 <= off <= 16380
        self.emit(0xB9000000 | ((off // 4) << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rt, allow_zr=True))

    def ldrh(self, rt: int, rn: int, off: int = 0) -> None:
        assert off % 2 == 0 and 0 <= off <= 8190
        self.emit(0x79400000 | ((off // 2) << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rt))

    def ldr_w_reg(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0xB8607800 | (self._gpr(rm) << 16) | (self._sp_gpr(rn) << 5) | self._gpr(rt))

    def str_w_reg(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0xB8207800 | (self._gpr(rm) << 16) | (self._sp_gpr(rn) << 5) | self._gpr(rt, allow_zr=True))

    def ldr_x_reg(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0xF8607800 | (self._gpr(rm) << 16) | (self._sp_gpr(rn) << 5) | self._gpr(rt))

    def str_x_reg(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0xF8207800 | (self._gpr(rm) << 16) | (self._sp_gpr(rn) << 5) | self._gpr(rt, allow_zr=True))

    def stp_x_pre(self, rt1: int, rt2: int, rn: int, imm: int) -> None:
        assert imm % 8 == 0 and -512 <= imm <= 504
        imm7 = (imm // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (self._gpr(rt2, allow_zr=True) << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rt1, allow_zr=True))

    def ldp_x_post(self, rt1: int, rt2: int, rn: int, imm: int) -> None:
        assert imm % 8 == 0 and -512 <= imm <= 504
        imm7 = (imm // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (self._gpr(rt2) << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rt1))

    def stp_x_off(self, rt1: int, rt2: int, rn: int, imm: int) -> None:
        assert imm % 8 == 0 and -512 <= imm <= 504
        imm7 = (imm // 8) & 0x7F
        self.emit(0xA9000000 | (imm7 << 15) | (self._gpr(rt2, allow_zr=True) << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rt1, allow_zr=True))

    def ldp_x_off(self, rt1: int, rt2: int, rn: int, imm: int) -> None:
        assert imm % 8 == 0 and -512 <= imm <= 504
        imm7 = (imm // 8) & 0x7F
        self.emit(0xA9400000 | (imm7 << 15) | (self._gpr(rt2) << 10) | (self._sp_gpr(rn) << 5) | self._gpr(rt1))

    # --- Memory (FP / NEON) ---
    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        assert off % 8 == 0 and 0 <= off <= 32760
        self.emit(0xFD400000 | ((off // 8) << 10) | (self._sp_gpr(rn) << 5) | self._vreg(vt))

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        assert off % 8 == 0 and 0 <= off <= 32760
        self.emit(0xFD000000 | ((off // 8) << 10) | (self._sp_gpr(rn) << 5) | self._vreg(vt))

    def ldr_d_reg(self, vt: int, rn: int, rm: int) -> None:
        self.emit(0xFC607800 | (self._gpr(rm) << 16) | (self._sp_gpr(rn) << 5) | self._vreg(vt))

    def str_d_reg(self, vt: int, rn: int, rm: int) -> None:
        self.emit(0xFC207800 | (self._gpr(rm) << 16) | (self._sp_gpr(rn) << 5) | self._vreg(vt))

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        assert off % 16 == 0 and 0 <= off <= 65520
        self.emit(0x3DC00000 | ((off // 16) << 10) | (self._sp_gpr(rn) << 5) | self._vreg(vt), is_neon=True)

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        assert off % 16 == 0 and 0 <= off <= 65520
        self.emit(0x3D800000 | ((off // 16) << 10) | (self._sp_gpr(rn) << 5) | self._vreg(vt), is_neon=True)

    def ldp_q_off(self, vt1: int, vt2: int, rn: int, imm: int = 0) -> None:
        assert imm % 16 == 0 and -1024 <= imm <= 1008
        imm7 = (imm // 16) & 0x7F
        self.emit(0xAD400000 | (imm7 << 15) | (self._vreg(vt2) << 10) | (self._sp_gpr(rn) << 5) | self._vreg(vt1), is_neon=True)

    def stp_q_off(self, vt1: int, vt2: int, rn: int, imm: int = 0) -> None:
        assert imm % 16 == 0 and -1024 <= imm <= 1008
        imm7 = (imm // 16) & 0x7F
        self.emit(0xAD000000 | (imm7 << 15) | (self._vreg(vt2) << 10) | (self._sp_gpr(rn) << 5) | self._vreg(vt1), is_neon=True)

    def ldp_q_post(self, vt1: int, vt2: int, rn: int, imm: int) -> None:
        assert imm % 16 == 0 and -1024 <= imm <= 1008
        imm7 = (imm // 16) & 0x7F
        self.emit(0xACC00000 | (imm7 << 15) | (self._vreg(vt2) << 10) | (self._sp_gpr(rn) << 5) | self._vreg(vt1), is_neon=True)

    def stp_q_pre(self, vt1: int, vt2: int, rn: int, imm: int) -> None:
        assert imm % 16 == 0 and -1024 <= imm <= 1008
        imm7 = (imm // 16) & 0x7F
        self.emit(0xAD800000 | (imm7 << 15) | (self._vreg(vt2) << 10) | (self._sp_gpr(rn) << 5) | self._vreg(vt1), is_neon=True)

    # --- Scalar FP (f64) ---
    def fmov_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E604000 | (self._vreg(vn) << 5) | self._vreg(vd))

    def fmov_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E670000 | (self._gpr(rn, allow_zr=True) << 5) | self._vreg(vd))

    def fmov_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (self._vreg(vn) << 5) | self._gpr(rd))

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd))

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F400000 | (self._vreg(vm) << 16) | (self._vreg(va) << 10) | (self._vreg(vn) << 5) | self._vreg(vd))

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F408000 | (self._vreg(vm) << 16) | (self._vreg(va) << 10) | (self._vreg(vn) << 5) | self._vreg(vd))

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (self._vreg(vn) << 5) | self._vreg(vd))

    def fneg_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E614000 | (self._vreg(vn) << 5) | self._vreg(vd))

    def fabs_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E60C000 | (self._vreg(vn) << 5) | self._vreg(vd))

    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (self._vreg(vn) << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cond: str) -> None:
        self.emit(0x1E600C00 | (self._vreg(vm) << 16) | (COND_MAP[cond] << 12) | (self._vreg(vn) << 5) | self._vreg(vd))

    def scvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E620000 | (self._gpr(rn) << 5) | self._vreg(vd))

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E630000 | (self._gpr(rn) << 5) | self._vreg(vd))

    def fcvtzu_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E790000 | (self._vreg(vn) << 5) | self._gpr(rd))

    # --- NEON .2d Vector Instructions ---
    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0CC00 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def fmla_2d_lane(self, vd: int, vn: int, vm: int, lane: int) -> None:
        assert lane in (0, 1)
        self.emit(0x4FC01000 | (lane << 11) | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def fmls_2d_lane(self, vd: int, vn: int, vm: int, lane: int) -> None:
        assert lane in (0, 1)
        self.emit(0x4FC05000 | (lane << 11) | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def fmul_2d_lane(self, vd: int, vn: int, vm: int, lane: int) -> None:
        assert lane in (0, 1)
        self.emit(0x4FC09000 | (lane << 11) | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def frintn_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E618800 | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def fcvtzs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE1B800 | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def scvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61D800 | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def cmhi_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE03400 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E601C00 | (self._vreg(vm) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def shl_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        self.emit(0x4F405400 | (shift << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def sshr_2d(self, vd: int, vn: int, shift: int) -> None:
        assert 1 <= shift <= 64
        self.emit(0x4F400400 | ((64 - shift) << 16) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def dup_2d_lane(self, vd: int, vn: int, lane: int) -> None:
        assert lane in (0, 1)
        self.emit(0x4E080400 | (lane << 20) | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def dup_2d_x(self, vd: int, rn: int) -> None:
        self.emit(0x4E080C00 | (self._gpr(rn) << 5) | self._vreg(vd), is_neon=True)

    def mov_v(self, vd: int, vn: int) -> None:
        v = self._vreg(vn)
        self.emit(0x4EA01C00 | (v << 16) | (v << 5) | self._vreg(vd), is_neon=True)

    def zero_v(self, vd: int) -> None:
        v = self._vreg(vd)
        self.emit(0x6E201C00 | (v << 16) | (v << 5) | v, is_neon=True)

    def faddp_d(self, vd: int, vn: int) -> None:
        self.emit(0x7E70D800 | (self._vreg(vn) << 5) | self._vreg(vd), is_neon=True)

    def resolve(self) -> bytes:
        words = list(self.code)
        for idx, kind, lbl in self.fixups:
            if lbl not in self.labels:
                raise KeyError(f"Undefined label: {lbl}")
            target = self.labels[lbl]
            delta = target - idx
            if kind == "b26":
                assert -(1 << 25) <= delta < (1 << 25), f"b26 out of range for {lbl}: {delta}"
                words[idx] |= (delta & 0x03FFFFFF)
            elif kind == "b19":
                assert -(1 << 18) <= delta < (1 << 18), f"b19 out of range for {lbl}: {delta}"
                words[idx] |= ((delta & 0x7FFFF) << 5)
            elif kind == "adr":
                byte_delta = delta * 4
                assert -(1 << 20) <= byte_delta < (1 << 20), f"adr out of range for {lbl}: {byte_delta}"
                immlo = byte_delta & 0x3
                immhi = (byte_delta >> 2) & 0x7FFFF
                words[idx] |= (immlo << 29) | (immhi << 5)
            else:
                raise ValueError(f"Unknown fixup kind {kind}")
        return struct.pack(f"<{len(words)}I", *words)


def build_kernel() -> tuple[bytes, bytes, int]:
    """Assemble the complete ARM64+NEON kernel. Returns (text_bytes, const_bytes, neon_count)."""
    a = Arm64Asm()
    cp = ConstPool()

    # =========================================================================
    # Constant Pool Layout (16-byte .2d pairs, indexed via x28)
    # Place hot _ln_2d and _exp_2d constants in paired slots for ldp q, q!
    # =========================================================================
    C_SUB_THRESH = cp.add_u64(0x0010000000000000)   # 0
    cp.add_f64(18014398509481984.0)                 # 16 (paired with C_SUB_THRESH via ldp)
    C_ONE        = cp.add_f64(1.0)                  # 32
    cp.add_f64(-54.0)                               # 48 (paired with C_ONE via ldp)
    C_ZERO       = cp.add_f64(0.0)                  # 64
    C_SQRT_HALF  = cp.add_u64(0x3FE6A09E667F3BCD)   # 80
    C_LN_C0      = cp.add_f64(3.33333333333333315e-01)
    cp.add_f64(2.00000000000004396e-01)             # paired with C_LN_C0
    C_LN_C2      = cp.add_f64(1.42857142854005609e-01)
    cp.add_f64(1.11111111961110801e-01)             # paired with C_LN_C2
    C_LN_C4      = cp.add_f64(9.09089779538095333e-02)
    cp.add_f64(7.69312108217418272e-02)             # paired with C_LN_C4
    C_LN_C6      = cp.add_f64(6.63435614466663104e-02)
    cp.add_f64(6.54360851578949521e-02)             # paired with C_LN_C6
    C_LN2_HI_LN  = cp.add_u64(0x3FE62E42FEFA3800)
    cp.add_u64(0x3D2EF35793C76730)                  # C_LN2_LO_LN (paired)

    # _exp_2d constants
    C_INV_LN2    = cp.add_u64(0x3FF71547652B82FE)
    cp.add_u64(0x3FE62E42FEE00000)                  # C_LN2_HI_EX (paired)
    C_LN2_LO_EX  = cp.add_u64(0x3DEA39EF35793C76)
    C_EXP_C2     = cp.add_f64(0.5)
    cp.add_f64(1.0 / 6.0)
    C_EXP_C4     = cp.add_f64(1.0 / 24.0)
    cp.add_f64(1.0 / 120.0)
    C_EXP_C6     = cp.add_f64(1.0 / 720.0)
    cp.add_f64(1.0 / 5040.0)
    C_EXP_C8     = cp.add_f64(1.0 / 40320.0)
    cp.add_f64(1.0 / 362880.0)
    C_EXP_C10    = cp.add_f64(1.0 / 3628800.0)
    cp.add_f64(1.0 / 39916800.0)
    C_EXP_C12    = cp.add_f64(1.0 / 479001600.0)
    cp.add_f64(1.0 / 6227020800.0)
    C_BIAS1023   = cp.add_u64(1023)

    # Scalar & domain constants
    C_TWO        = cp.add_f64(2.0)
    C_NHALF      = cp.add_f64(-0.5)
    C_FOUR       = cp.add_f64(4.0)
    C_DT         = cp.add_f64(1.0 / 252.0)
    C_4LOG2PI    = cp.add_f64(4.0 * math.log(2.0 * math.pi))
    C_LN2_EXACT  = cp.add_f64(math.log(2.0))
    C_252        = cp.add_f64(252.0)
    C_025        = cp.add_f64(0.25)
    C_EPS30      = cp.add_f64(1e-30)
    C_EPS12      = cp.add_f64(1e-12)
    C_NEG1E300   = cp.add_f64(-1e300)
    C_EXP_MIN    = cp.add_f64(-745.1332191019412)
    C_EXP_MAX    = cp.add_f64(709.782712893384)
    C_LAM_LO     = cp.add_f64(0.5)
    C_LAM_HI     = cp.add_f64(0.999)
    C_RHO_LO     = cp.add_f64(-0.999)
    C_RHO_HI     = cp.add_f64(0.999)
    C_RHO_CL_LO  = cp.add_f64(-0.995)
    C_RHO_CL_HI  = cp.add_f64(0.995)
    C_Z95        = cp.add_f64(-1.6448536269514722)
    C_Z99        = cp.add_f64(-2.3263478740408408)
    C_INV6       = cp.add_f64(1.0 / 6.0)
    C_INV24      = cp.add_f64(1.0 / 24.0)
    C_INV36      = cp.add_f64(1.0 / 36.0)
    C_THREE      = cp.add_f64(3.0)
    C_FIVE       = cp.add_f64(5.0)
    C_TEN        = cp.add_f64(10.0)
    C_NEGTEN     = cp.add_f64(-10.0)
    C_FORTY      = cp.add_f64(40.0)
    C_NEGTWO     = cp.add_f64(-2.0)
    C_P05        = cp.add_f64(0.05)
    C_P01        = cp.add_f64(0.01)
    C_P025       = cp.add_f64(0.025)
    C_P975       = cp.add_f64(0.975)
    C_16         = cp.add_f64(16.0)
    C_8          = cp.add_f64(8.0)
    C_NM_FTOL    = cp.add_f64(1e-8)
    C_NM_UTOL    = cp.add_f64(1e-5)
    C_RST_GAIN   = cp.add_f64(1e-6)
    C_RST_DEC    = cp.add_f64(0.05)
    C_RST_MIN    = cp.add_f64(0.1)
    C_RST_INIT   = cp.add_f64(0.8)
    C_NEG5       = cp.add_f64(-5.0)
    C_NEG6       = cp.add_f64(-6.0)
    C_NEG9       = cp.add_f64(-9.0)
    C_NEG3       = cp.add_f64(-3.0)
    C_1P5        = cp.add_f64(1.5)
    C_STEP_A     = cp.add_f64(0.20)
    C_STEP_B     = cp.add_f64(0.15)

    # Entry trampoline: jump immediately to _start so _start is at text offset 0
    a.b("_start")

    # =========================================================================
    # Helper: _exit_code(x0 = code) -> never returns
    # =========================================================================
    a.label("_exit_code")
    a.movz(16, SYS_EXIT)
    a.svc(0x80)

    # =========================================================================
    # Helper: _ln_2d(v0.2d) -> v0.2d
    # Leaf function: preserves all callee-saved regs, uses v0..v7, v16..v23
    # Branchless 2^54 subnormal normalization + 8-term Estrin minimax (<0.67 ULP)
    # =========================================================================
    a.label("_ln_2d")
    a.ldp_q_off(16, 17, 28, C_SUB_THRESH)   # v16 = 0x0010..., v17 = 2^54
    a.ldp_q_off(18, 19, 28, C_ONE)          # v18 = 1.0, v19 = -54.0
    a.ldp_q_off(20, 21, 28, C_ZERO)         # v20 = 0.0, v21 = SQRT_HALF
    a.cmhi_2d(1, 16, 0)                     # v1 = mask (SUB_THRESH > u) i.e. is_sub
    a.mov_v(2, 1)
    a.bsl_16b(1, 17, 18)                    # v1 = scale = is_sub ? 2^54 : 1.0
    a.bsl_16b(2, 19, 20)                    # v2 = adj   = is_sub ? -54.0 : 0.0
    a.fmul_2d(0, 0, 1)                      # v0 = x1 = x * scale
    a.sub_2d(3, 0, 21)                      # v3 = u1 - SQRT_HALF
    a.sshr_2d(3, 3, 52)                     # v3 = k (signed i64)
    a.shl_2d(4, 3, 52)                      # v4 = k << 52
    a.sub_2d(0, 0, 4)                       # v0 = m = u1 - (k << 52)
    a.scvtf_2d(3, 3)                        # v3 = (double)k
    a.fadd_2d(3, 3, 2)                      # v3 = kf = k + adj
    a.fsub_2d(4, 0, 18)                     # v4 = m - 1
    a.fadd_2d(5, 0, 18)                     # v5 = m + 1
    a.fdiv_2d(0, 4, 5)                      # v0 = t = (m - 1) / (m + 1)
    a.fmul_2d(1, 0, 0)                      # v1 = t2
    a.fmul_2d(2, 1, 1)                      # v2 = t4
    a.fmul_2d(4, 2, 2)                      # v4 = t8
    a.ldp_q_off(16, 17, 28, C_LN_C0)        # c0, c1
    a.ldp_q_off(18, 19, 28, C_LN_C2)        # c2, c3
    a.ldp_q_off(20, 21, 28, C_LN_C4)        # c4, c5
    a.ldp_q_off(22, 23, 28, C_LN_C6)        # c6, c7
    a.fmla_2d(16, 1, 17)                    # p01 = c0 + t2*c1
    a.fmla_2d(18, 1, 19)                    # p23 = c2 + t2*c3
    a.fmla_2d(20, 1, 21)                    # p45 = c4 + t2*c5
    a.fmla_2d(22, 1, 23)                    # p67 = c6 + t2*c7
    a.fmla_2d(16, 2, 18)                    # lo_p = p01 + t4*p23
    a.fmla_2d(20, 2, 22)                    # hi_p = p45 + t4*p67
    a.fmla_2d(16, 4, 20)                    # poly = lo_p + t8*hi_p
    a.fmul_2d(1, 1, 16)                     # v1 = t2 * poly
    a.fadd_2d(0, 0, 0)                      # v0 = 2*t
    a.fmul_2d(1, 0, 1)                      # v1 = 2*t * t2 * poly
    a.ldp_q_off(16, 17, 28, C_LN2_HI_LN)    # v16 = LN2_HI, v17 = LN2_LO
    a.fmla_2d(1, 3, 17)                     # v1 = lo = 2*t*t2*poly + kf*LN2_LO
    a.fadd_2d(0, 0, 1)                      # v0 = 2*t + lo
    a.fmla_2d(0, 3, 16)                     # v0 = kf*LN2_HI + (2*t + lo)
    a.ret()

    # =========================================================================
    # Helper: _exp_2d(v0.2d) -> v0.2d
    # Leaf function: split-k Cody-Waite reduction + degree-13 Estrin ([-745.13, +709.7827])
    # =========================================================================
    a.label("_exp_2d")
    a.ldp_q_off(16, 17, 28, C_INV_LN2)      # v16 = INV_LN2, v17 = LN2_HI_EX
    a.ldr_q(18, 28, C_LN2_LO_EX)            # v18 = LN2_LO_EX
    a.fmul_2d(1, 0, 16)                     # x * INV_LN2
    a.frintn_2d(1, 1)                       # v1 = kf = round(x * INV_LN2)
    a.fmls_2d(0, 1, 17)                     # v0 = x - kf * LN2_HI
    a.fmls_2d(0, 1, 18)                     # v0 = r = (x - kf*LN2_HI) - kf*LN2_LO
    a.fmul_2d(2, 0, 0)                      # v2 = r2
    a.fmul_2d(3, 2, 2)                      # v3 = r4
    a.fmul_2d(4, 3, 3)                      # v4 = r8
    a.ldr_q(5, 28, C_ONE)                   # v5 = 1.0
    a.fadd_2d(5, 5, 0)                      # p01 = 1 + r
    a.ldp_q_off(16, 17, 28, C_EXP_C2)       # c2, c3
    a.ldp_q_off(18, 19, 28, C_EXP_C4)       # c4, c5
    a.ldp_q_off(20, 21, 28, C_EXP_C6)       # c6, c7
    a.ldp_q_off(22, 23, 28, C_EXP_C8)       # c8, c9
    a.ldp_q_off(24, 25, 28, C_EXP_C10)      # c10, c11
    a.ldp_q_off(26, 27, 28, C_EXP_C12)      # c12, c13
    a.fmla_2d(16, 0, 17)                    # p23
    a.fmla_2d(18, 0, 19)                    # p45
    a.fmla_2d(20, 0, 21)                    # p67
    a.fmla_2d(22, 0, 23)                    # p89
    a.fmla_2d(24, 0, 25)                    # p1011
    a.fmla_2d(26, 0, 27)                    # p1213
    a.fmla_2d(5, 2, 16)                     # p01 + r2*p23
    a.fmla_2d(18, 2, 20)                    # p45 + r2*p67
    a.fmla_2d(22, 2, 24)                    # p89 + r2*p1011
    a.fmla_2d(5, 3, 18)                     # lo_p
    a.fmla_2d(22, 3, 26)                    # hi_p
    a.fmla_2d(5, 4, 22)                     # v5 = poly
    # Split-k scaling: ki = (i64)kf, k1 = ki >> 1, k2 = ki - k1
    a.fcvtzs_2d(1, 1)                       # v1 = ki
    a.sshr_2d(6, 1, 1)                      # v6 = k1 = ki >> 1
    a.sub_2d(7, 1, 6)                       # v7 = k2 = ki - k1
    a.ldr_q(16, 28, C_BIAS1023)             # v16 = 1023
    a.add_2d(6, 6, 16)
    a.add_2d(7, 7, 16)
    a.shl_2d(6, 6, 52)                      # v6 = s1 = 2^k1
    a.shl_2d(7, 7, 52)                      # v7 = s2 = 2^k2
    a.fmul_2d(0, 5, 6)                      # poly * s1
    a.fmul_2d(0, 0, 7)                      # (poly * s1) * s2
    a.ret()

    # Scalar wrappers: dup lane 0, call _ln_2d/_exp_2d
    a.label("_ln_d")
    a.dup_2d_lane(0, 0, 0)
    a.b("_ln_2d")

    a.label("_exp_d")
    a.dup_2d_lane(0, 0, 0)
    a.b("_exp_2d")

    # =========================================================================
    # Helper: _heapsort_f64(x0 = double *a, x1 = uint64_t n)
    # Leaf function, uses x0..x9, d0..d3
    # =========================================================================
    a.label("_heapsort_f64")
    a.cmp_imm(1, 2)
    a.b_cond("lo", "_hs_done")
    a.lsr_imm(2, 1, 1)                      # x2 = n / 2
    a.sub_imm(2, 2, 1)                      # x2 = start = n/2 - 1
    a.label("_hs_build_loop")
    a.mov_reg(3, 2)                         # root = start
    a.label("_hs_sift1")
    a.lsl_imm(4, 3, 1)
    a.add_imm(4, 4, 1)                      # child = 2*root + 1
    a.cmp_reg(4, 1)
    a.b_cond("hs", "_hs_build_next")
    a.add_imm(5, 4, 1)                      # child + 1
    a.ldr_d_reg(0, 0, 4)                    # d0 = a[child]
    a.cmp_reg(5, 1)
    a.b_cond("hs", "_hs_sift1_chk")
    a.ldr_d_reg(1, 0, 5)                    # d1 = a[child+1]
    a.fcmp_d(0, 1)
    a.b_cond("ge", "_hs_sift1_chk")
    a.mov_reg(4, 5)
    a.fmov_d(0, 1)
    a.label("_hs_sift1_chk")
    a.ldr_d_reg(2, 0, 3)                    # d2 = a[root]
    a.fcmp_d(2, 0)
    a.b_cond("ge", "_hs_build_next")
    a.str_d_reg(0, 0, 3)
    a.str_d_reg(2, 0, 4)
    a.mov_reg(3, 4)
    a.b("_hs_sift1")
    a.label("_hs_build_next")
    a.cbz(2, "_hs_extract_init")
    a.sub_imm(2, 2, 1)
    a.b("_hs_build_loop")

    a.label("_hs_extract_init")
    a.sub_imm(2, 1, 1)                      # end = n - 1
    a.label("_hs_extract_loop")
    a.cbz(2, "_hs_done")
    a.ldr_d(0, 0, 0)                        # a[0]
    a.ldr_d_reg(1, 0, 2)                    # a[end]
    a.str_d_reg(0, 0, 2)
    a.str_d(1, 0, 0)
    a.movz(3, 0)                            # root = 0
    a.label("_hs_sift2")
    a.lsl_imm(4, 3, 1)
    a.add_imm(4, 4, 1)
    a.cmp_reg(4, 2)
    a.b_cond("hs", "_hs_extract_next")
    a.add_imm(5, 4, 1)
    a.ldr_d_reg(0, 0, 4)
    a.cmp_reg(5, 2)
    a.b_cond("hs", "_hs_sift2_chk")
    a.ldr_d_reg(1, 0, 5)
    a.fcmp_d(0, 1)
    a.b_cond("ge", "_hs_sift2_chk")
    a.mov_reg(4, 5)
    a.fmov_d(0, 1)
    a.label("_hs_sift2_chk")
    a.ldr_d_reg(2, 0, 3)
    a.fcmp_d(2, 0)
    a.b_cond("ge", "_hs_extract_next")
    a.str_d_reg(0, 0, 3)
    a.str_d_reg(2, 0, 4)
    a.mov_reg(3, 4)
    a.b("_hs_sift2")
    a.label("_hs_extract_next")
    a.sub_imm(2, 2, 1)
    a.b("_hs_extract_loop")
    a.label("_hs_done")
    a.ret()

    # =========================================================================
    # Helper: _compute_risk_metrics(x0=r, x1=n, x2=scratch, x3=out6)
    # Writes [var95_h, es95_h, var99_h, es99_h, var95_cf, var99_cf] to out6
    # =========================================================================
    a.label("_compute_risk_metrics")
    a.stp_x_pre(29, 30, SP, -48)
    a.stp_x_off(19, 20, SP, 16)
    a.stp_x_off(21, 22, SP, 32)
    a.mov_reg(19, 0)   # r
    a.mov_reg(20, 1)   # n
    a.mov_reg(21, 2)   # scratch
    a.mov_reg(22, 3)   # out6

    # Copy r -> scratch and sum
    a.ldr_d(0, 28, C_ZERO)   # sum
    a.movz(4, 0)
    a.label("_crm_sum_loop")
    a.cmp_reg(4, 20)
    a.b_cond("hs", "_crm_sum_done")
    a.ldr_d_reg(1, 19, 4)
    a.str_d_reg(1, 21, 4)
    a.fadd_d(0, 0, 1)
    a.add_imm(4, 4, 1)
    a.b("_crm_sum_loop")
    a.label("_crm_sum_done")
    a.ucvtf_d_x(7, 20)       # d7 = (double)n
    a.fdiv_d(6, 0, 7)        # d6 = mu

    # Central moments cm2, cm3, cm4
    a.ldr_d(0, 28, C_ZERO)   # cm2
    a.ldr_d(1, 28, C_ZERO)   # cm3
    a.ldr_d(2, 28, C_ZERO)   # cm4
    a.movz(4, 0)
    a.label("_crm_mom_loop")
    a.cmp_reg(4, 20)
    a.b_cond("hs", "_crm_mom_done")
    a.ldr_d_reg(3, 19, 4)
    a.fsub_d(3, 3, 6)        # d = r[i] - mu
    a.fmul_d(4, 3, 3)        # d2
    a.fadd_d(0, 0, 4)        # cm2 += d2
    a.fmadd_d(1, 4, 3, 1)    # cm3 += d2*d
    a.fmadd_d(2, 4, 4, 2)    # cm4 += d2*d2
    a.add_imm(4, 4, 1)
    a.b("_crm_mom_loop")
    a.label("_crm_mom_done")

    a.fdiv_d(0, 0, 7)        # var = cm2 / n
    a.ldr_d(5, 28, C_EPS30)
    a.fcmp_d(0, 5)
    a.fcsel_d(0, 0, 5, "gt")
    a.fsqrt_d(5, 0)          # d5 = sd
    a.ldr_d(4, 28, C_ONE)
    a.fdiv_d(4, 4, 5)        # d4 = inv_sd
    a.fmul_d(3, 4, 4)        # d3 = inv_sd^2
    a.fdiv_d(1, 1, 7)        # cm3/n
    a.fmul_d(1, 1, 3)
    a.fmul_d(1, 1, 4)        # d1 = skew
    a.fdiv_d(2, 2, 7)        # cm4/n
    a.fmul_d(2, 2, 3)
    a.fmul_d(2, 2, 3)
    a.ldr_d(3, 28, C_THREE)
    a.fsub_d(2, 2, 3)        # d2 = exkurt

    # Clamp skew to [-10, 10], exkurt to [-2, 40]
    a.ldr_d(3, 28, C_TEN)
    a.fcmp_d(1, 3)
    a.fcsel_d(1, 3, 1, "gt")
    a.ldr_d(3, 28, C_NEGTEN)
    a.fcmp_d(1, 3)
    a.fcsel_d(1, 3, 1, "lt")
    a.ldr_d(3, 28, C_FORTY)
    a.fcmp_d(2, 3)
    a.fcsel_d(2, 3, 2, "gt")
    a.ldr_d(3, 28, C_NEGTWO)
    a.fcmp_d(2, 3)
    a.fcsel_d(2, 3, 2, "lt")

    # Compute CF95 and CF99 using d1=skew, d2=exkurt, d5=sd, d6=mu
    # Put skew^2 in d16
    a.fmul_d(16, 1, 1)
    for out_off, z_off in [(32, C_Z95), (40, C_Z99)]:
        a.ldr_d(17, 28, z_off)       # z
        a.fmul_d(18, 17, 17)         # z2
        a.fmul_d(19, 18, 17)         # z3
        a.ldr_d(20, 28, C_ONE)
        a.fsub_d(20, 18, 20)         # z2 - 1
        a.ldr_d(21, 28, C_INV6)
        a.fmul_d(20, 20, 21)
        a.fmadd_d(22, 20, 1, 17)     # z + (1/6)(z2-1)*skew
        a.ldr_d(20, 28, C_THREE)
        a.fmul_d(20, 20, 17)
        a.fsub_d(20, 19, 20)         # z3 - 3z
        a.ldr_d(21, 28, C_INV24)
        a.fmul_d(20, 20, 21)
        a.fmadd_d(22, 20, 2, 22)     # + (1/24)(z3-3z)*exkurt
        a.ldr_d(20, 28, C_TWO)
        a.fmul_d(20, 20, 19)         # 2*z3
        a.ldr_d(21, 28, C_FIVE)
        a.fmul_d(21, 21, 17)         # 5*z
        a.fsub_d(20, 20, 21)         # 2z3 - 5z
        a.ldr_d(21, 28, C_INV36)
        a.fmul_d(20, 20, 21)
        a.fmsub_d(22, 20, 16, 22)    # cf = cf - (1/36)(2z3-5z)*skew^2
        a.fmadd_d(22, 22, 5, 6)      # mu + cf * sd
        a.fneg_d(22, 22)             # -(mu + cf * sd)
        a.str_d(22, 22, out_off)     # store to out6[4 or 5]

    # Sort scratch
    a.mov_reg(0, 21)
    a.mov_reg(1, 20)
    a.bl("_heapsort_f64")

    # Historical VaR95/ES95 & VaR99/ES99
    a.ucvtf_d_x(7, 20)
    for var_off, es_off, p_off, tag in [(0, 8, C_P05, "95"), (16, 24, C_P01, "99")]:
        a.ldr_d(0, 28, p_off)
        a.fmul_d(0, 0, 7)
        a.fcvtzu_x_d(4, 0)           # k = (uint)(p * n)
        a.cmp_imm(4, 1)
        a.b_cond("hs", f"_crm_k_ok_{tag}")
        a.movz(4, 1)
        a.label(f"_crm_k_ok_{tag}")
        a.ldr_d_reg(0, 21, 4)
        a.fneg_d(0, 0)
        a.str_d(0, 22, var_off)
        a.ldr_d(1, 28, C_ZERO)       # sum
        a.movz(5, 0)
        a.label(f"_crm_es_loop_{tag}")
        a.cmp_reg(5, 4)
        a.b_cond("hs", f"_crm_es_done_{tag}")
        a.ldr_d_reg(2, 21, 5)
        a.fadd_d(1, 1, 2)
        a.add_imm(5, 5, 1)
        a.b(f"_crm_es_loop_{tag}")
        a.label(f"_crm_es_done_{tag}")
        a.ucvtf_d_x(2, 4)
        a.fdiv_d(1, 1, 2)
        a.fneg_d(1, 1)
        a.str_d(1, 22, es_off)

    a.ldp_x_off(21, 22, SP, 32)
    a.ldp_x_off(19, 20, SP, 16)
    a.ldp_x_post(29, 30, SP, 48)
    a.ret()

    # =========================================================================
    # HOT KERNEL #1: _run_block_bootstrap
    # Args:
    #   x0 = ds_wrap, x1 = df_wrap, x2 = n_boot, x3 = block_len,
    #   x4 = starts (u32*), x5 = n_blocks, x6 = boot_beta, x7 = boot_he
    # 4-chain independent .2d accumulators (v0..v19) + 2-block pairing for L==21
    # (zero scalar latency chain, zero inner loop branch!) + general loop.
    # Preserves q8..q15 on stack.
    # =========================================================================
    a.label("_run_block_bootstrap")
    a.stp_q_pre(8, 9, SP, -128)
    a.stp_q_off(10, 11, SP, 32)
    a.stp_q_off(12, 13, SP, 64)
    a.stp_q_off(14, 15, SP, 96)

    # inv_n = 1.0 / (n_blocks * block_len) -> keep on stack? Better: keep in d31?
    # Wait: inside loop we use v0..v19 (4 chains x 5 stats) + v20..v27 (loads).
    # So v28..v31 are FREE! Keep d28=inv_n, d29=1e-30, d30=1.0, d31=0.0!
    a.mul(8, 5, 3)
    a.ucvtf_d_x(28, 8)
    a.ldr_d(30, 28, C_ONE)
    a.fdiv_d(28, 30, 28)           # d28 = inv_n
    a.ldr_d(29, 28, C_EPS30)       # d29 = 1e-30
    a.ldr_d(31, 28, C_ZERO)        # d31 = 0.0

    a.movz(9, 0)                   # b = 0
    a.label("_rbb_b_loop")
    a.cmp_reg(9, 2)
    a.b_cond("hs", "_rbb_done")

    # Zero 4 independent .2d accumulator chains (v0..v19):
    # Chain 0: v0=s, v2=f, v4=ss, v6=ff, v8=sf
    # Chain 1: v1=s, v3=f, v5=ss, v7=ff, v9=sf
    # Chain 2: v10=s, v12=f, v14=ss, v16=ff, v18=sf
    # Chain 3: v11=s, v13=f, v15=ss, v17=ff, v19=sf
    for vr in range(20):
        a.zero_v(vr)

    a.mul(10, 9, 5)
    a.add_reg(10, 4, 10, lsl=2)    # bs = starts + b * n_blocks * 4
    a.movz(11, 0)                  # k = 0

    a.cmp_imm(3, 21)
    a.b_cond("ne", "_rbb_gen_k")

    # Specialized L == 21: process 2 blocks (k, k+1) per iteration with 4 independent chains!
    a.sub_imm(8, 5, 1)             # n_blocks - 1
    a.label("_rbb_fast21_k2")
    a.cmp_reg(11, 8)
    a.b_cond("hs", "_rbb_fast21_k1")
    a.ldr_w_reg(12, 10, 11)        # st0 = bs[k]
    a.add_imm(15, 11, 1)
    a.ldr_w_reg(15, 10, 15)        # st1 = bs[k+1]
    a.add_reg(13, 0, 12, lsl=3)    # ps0
    a.add_reg(14, 1, 12, lsl=3)    # pf0
    # Block 0: 5 x 4 doubles alternating chains (0,1) and (2,3) -> 4-wide ILP!
    for idx_off, off in enumerate((0, 32, 64, 96, 128)):
        a.ldp_q_off(20, 21, 13, off)
        a.ldp_q_off(22, 23, 14, off)
        c = 0 if (idx_off & 1) == 0 else 10
        a.fadd_2d(c + 0, c + 0, 20); a.fadd_2d(c + 1, c + 1, 21)
        a.fadd_2d(c + 2, c + 2, 22); a.fadd_2d(c + 3, c + 3, 23)
        a.fmla_2d(c + 4, 20, 20);    a.fmla_2d(c + 5, 21, 21)
        a.fmla_2d(c + 6, 22, 22);    a.fmla_2d(c + 7, 23, 23)
        a.fmla_2d(c + 8, 20, 22);    a.fmla_2d(c + 9, 21, 23)
    # Load 21st element of block 0 into d24 (s), d25 (f)
    a.ldr_d(24, 13, 160)
    a.ldr_d(25, 14, 160)

    # Block 1: 5 x 4 doubles alternating chains (2,3) and (0,1)!
    a.add_reg(13, 0, 15, lsl=3)    # ps1
    a.add_reg(14, 1, 15, lsl=3)    # pf1
    for idx_off, off in enumerate((0, 32, 64, 96, 128)):
        a.ldp_q_off(20, 21, 13, off)
        a.ldp_q_off(22, 23, 14, off)
        c = 10 if (idx_off & 1) == 0 else 0
        a.fadd_2d(c + 0, c + 0, 20); a.fadd_2d(c + 1, c + 1, 21)
        a.fadd_2d(c + 2, c + 2, 22); a.fadd_2d(c + 3, c + 3, 23)
        a.fmla_2d(c + 4, 20, 20);    a.fmla_2d(c + 5, 21, 21)
        a.fmla_2d(c + 6, 22, 22);    a.fmla_2d(c + 7, 23, 23)
        a.fmla_2d(c + 8, 20, 22);    a.fmla_2d(c + 9, 21, 23)
    # Pack 21st element of block 1 into lane 1 of v24/v25 (ins v.d[1], v.d[0] -> 0x6E180400)
    a.ldr_d(26, 13, 160)
    a.ldr_d(27, 14, 160)
    # ins v24.d[1], v26.d[0] = 0x6E180400 | (26<<5) | 24
    a.emit(0x6E180400 | (26 << 5) | 24, is_neon=True)
    a.emit(0x6E180400 | (27 << 5) | 25, is_neon=True)
    a.fadd_2d(10, 10, 24); a.fadd_2d(12, 12, 25)
    a.fmla_2d(14, 24, 24); a.fmla_2d(16, 25, 25); a.fmla_2d(18, 24, 25)

    a.add_imm(11, 11, 2)
    a.b("_rbb_fast21_k2")

    # Remainder single block if n_blocks is odd
    a.label("_rbb_fast21_k1")
    a.cmp_reg(11, 5)
    a.b_cond("hs", "_rbb_reduce")
    a.ldr_w_reg(12, 10, 11)
    a.add_reg(13, 0, 12, lsl=3)
    a.add_reg(14, 1, 12, lsl=3)
    for idx_off, off in enumerate((0, 32, 64, 96, 128)):
        a.ldp_q_off(20, 21, 13, off)
        a.ldp_q_off(22, 23, 14, off)
        c = 0 if (idx_off & 1) == 0 else 10
        a.fadd_2d(c + 0, c + 0, 20); a.fadd_2d(c + 1, c + 1, 21)
        a.fadd_2d(c + 2, c + 2, 22); a.fadd_2d(c + 3, c + 3, 23)
        a.fmla_2d(c + 4, 20, 20);    a.fmla_2d(c + 5, 21, 21)
        a.fmla_2d(c + 6, 22, 22);    a.fmla_2d(c + 7, 23, 23)
        a.fmla_2d(c + 8, 20, 22);    a.fmla_2d(c + 9, 21, 23)
    # 21st element into lane 0 of v24/v25 (lane 1 = 0 via fmov d24, d24 which zeroes upper 64 bits!)
    a.ldr_d(24, 13, 160)
    a.ldr_d(25, 14, 160)
    a.fadd_2d(10, 10, 24); a.fadd_2d(12, 12, 25)
    a.fmla_2d(14, 24, 24); a.fmla_2d(16, 25, 25); a.fmla_2d(18, 24, 25)
    a.b("_rbb_reduce")

    # General block_len loop (any L in 1..64)
    a.label("_rbb_gen_k")
    a.cmp_reg(11, 5)
    a.b_cond("hs", "_rbb_reduce")
    a.ldr_w_reg(12, 10, 11)
    a.add_reg(13, 0, 12, lsl=3)
    a.add_reg(14, 1, 12, lsl=3)
    a.movz(15, 0)                  # j = 0
    a.label("_rbb_gen_j4")
    a.add_imm(12, 15, 4)
    a.cmp_reg(12, 3)
    a.b_cond("hi", "_rbb_gen_j1")
    a.ldp_q_post(20, 21, 13, 32)
    a.ldp_q_post(22, 23, 14, 32)
    a.fadd_2d(0, 0, 20); a.fadd_2d(1, 1, 21)
    a.fadd_2d(2, 2, 22); a.fadd_2d(3, 3, 23)
    a.fmla_2d(4, 20, 20); a.fmla_2d(5, 21, 21)
    a.fmla_2d(6, 22, 22); a.fmla_2d(7, 23, 23)
    a.fmla_2d(8, 20, 22); a.fmla_2d(9, 21, 23)
    a.mov_reg(15, 12)
    a.b("_rbb_gen_j4")
    a.label("_rbb_gen_j1")
    a.cmp_reg(15, 3)
    a.b_cond("hs", "_rbb_gen_k_next")
    a.ldr_d(24, 13, 0); a.add_imm(13, 13, 8)
    a.ldr_d(25, 14, 0); a.add_imm(14, 14, 8)
    a.fadd_2d(10, 10, 24); a.fadd_2d(12, 12, 25)
    a.fmla_2d(14, 24, 24); a.fmla_2d(16, 25, 25); a.fmla_2d(18, 24, 25)
    a.add_imm(15, 15, 1)
    a.b("_rbb_gen_j1")
    a.label("_rbb_gen_k_next")
    a.add_imm(11, 11, 1)
    a.b("_rbb_gen_k")

    # Reduce all 4 chains -> scalar sums
    a.label("_rbb_reduce")
    a.fadd_2d(0, 0, 1); a.fadd_2d(10, 10, 11); a.fadd_2d(0, 0, 10); a.faddp_d(0, 0)   # sum_s
    a.fadd_2d(2, 2, 3); a.fadd_2d(12, 12, 13); a.fadd_2d(2, 2, 12); a.faddp_d(2, 2)   # sum_f
    a.fadd_2d(4, 4, 5); a.fadd_2d(14, 14, 15); a.fadd_2d(4, 4, 14); a.faddp_d(4, 4)   # sum_ss
    a.fadd_2d(6, 6, 7); a.fadd_2d(16, 16, 17); a.fadd_2d(6, 6, 16); a.faddp_d(6, 6)   # sum_ff
    a.fadd_2d(8, 8, 9); a.fadd_2d(18, 18, 19); a.fadd_2d(8, 8, 18); a.faddp_d(8, 8)   # sum_sf

    a.fmul_d(0, 0, 28)             # ms
    a.fmul_d(2, 2, 28)             # mf
    a.fmul_d(4, 4, 28); a.fmsub_d(4, 0, 0, 4)  # vss
    a.fmul_d(6, 6, 28); a.fmsub_d(6, 2, 2, 6)  # vff
    a.fmul_d(8, 8, 28); a.fmsub_d(8, 0, 2, 8)  # vsf

    a.fdiv_d(20, 8, 6)
    a.fcmp_d(6, 29)
    a.fcsel_d(20, 20, 31, "gt")
    a.str_d_reg(20, 6, 9)

    a.fmul_d(21, 8, 8)
    a.fmul_d(22, 4, 6)
    a.fdiv_d(21, 21, 22)
    a.fcmp_d(4, 29)
    a.fcsel_d(21, 21, 31, "gt")
    a.fcmp_d(6, 29)
    a.fcsel_d(21, 21, 31, "gt")
    a.fcmp_d(21, 30)
    a.fcsel_d(21, 30, 21, "gt")
    a.fcmp_d(21, 31)
    a.fcsel_d(21, 31, 21, "lt")
    a.str_d_reg(21, 7, 9)

    a.add_imm(9, 9, 1)
    a.b("_rbb_b_loop")

    a.label("_rbb_done")
    a.ldp_q_off(14, 15, SP, 96)
    a.ldp_q_off(12, 13, SP, 64)
    a.ldp_q_off(10, 11, SP, 32)
    a.ldp_q_post(8, 9, SP, 128)
    a.ret()

    # =========================================================================
    # HOT KERNEL #2: _ss_kalman_ll_4pt
    # ZERO-SPILL INTERLEAVED DUAL-STREAM (2 x .2d = 4 parameter points)
    # Args: x0 = y_mat, x1 = T, x2 = mats[4], x3 = th4[32], x4 = ll_out[4]
    #
    # Compact L1 parameter block on stack (640 bytes, 16-byte aligned, read-only
    # inside the T-loop; ZERO register spills inside the T-loop!):
    #   Off  0: g1A,   16: g1B    (ldp pair)
    #   Off 32: g12A,  48: g12B
    #   Off 64: w11A,  80: w11B
    #   Off 96: w12A, 112: w12B
    #   Off128: w22A, 144: w22B
    #   Off160: muA,  176: muB
    #   Off192: b11A, 208: b11B
    #   Off224: 2b12A,240: 2b12B  (pre-multiplied by 2!)
    #   Off256: b12A, 272: b12B
    #   Off288: b22A, 304: b22B
    #   Off320: dBA,  336: dBB
    #   Off352: tauA, 368: tauB
    #   Off384: c0A,  400: c0B
    #   Off416: z0A,  432: z0B
    #   Off448: z1A,  464: z1B
    #   Off480: z2A,  496: z2B
    #   Off512: z3A,  528: z3B
    #   Off544: d0A,  560: d0B
    #   Off576: d1A,  592: d1B
    #   Off608: d2A,  624: d2B
    #   Off640: d3A,  656: d3B
    #   Off672: xi0A, 688: xi0B
    # Total frame = 704 + 192 (saved regs) = 896 bytes!
    #
    # Persistent state in V0..V11 across all T steps:
    #   v0, v1   = chiA, chiB
    #   v2, v3   = xiA,  xiB
    #   v4, v5   = p11A, p11B
    #   v6, v7   = p12A, p12B
    #   v8, v9   = p22A, p22B
    #   v10, v11 = accA, accB  (accumulates ln(del) + quad; scaled ONCE after loop!)
    #   v12      = 1.0 (pinned!)
    #   v13      = SQRT_HALF (pinned for interleaved dual-stream _ln_2d!)
    # =========================================================================
    P_G1   = 0
    P_G12  = 32
    P_W11  = 64
    P_W12  = 96
    P_W22  = 128
    P_MU   = 160
    P_B11  = 192
    P_2B12 = 224
    P_B12  = 256
    P_B22  = 288
    P_DB   = 320
    P_TAU  = 352
    P_C0   = 384
    P_Z0   = 416
    P_Z1   = 448
    P_Z2   = 480
    P_Z3   = 512
    P_D0   = 544
    P_D1   = 576
    P_D2   = 608
    P_D3   = 640
    P_XI0  = 672

    a.label("_ss_kalman_ll_4pt")
    a.stp_x_pre(29, 30, SP, -64)
    a.stp_x_off(19, 20, SP, 16)
    a.stp_x_off(21, 22, SP, 32)
    a.stp_x_off(23, 24, SP, 48)
    a.stp_q_pre(8, 9, SP, -128)
    a.stp_q_off(10, 11, SP, 32)
    a.stp_q_off(12, 13, SP, 64)
    a.stp_q_off(14, 15, SP, 96)
    # Allocate 704-byte parameter frame on stack -> x24 = SP
    a.sub_imm(SP, SP, 704)
    a.mov_sp(24, SP)

    a.mov_reg(19, 0)   # y_mat
    a.mov_reg(20, 1)   # T
    a.mov_reg(21, 2)   # mats[4]
    a.mov_reg(22, 3)   # th4[32]
    a.mov_reg(23, 4)   # ll_out[4]

    # Precompute 4 parameter points into [x24 + P_* + k*8] (k = 0..3)
    a.movz(12, 0)      # k = 0 (preserved across _exp_d/_ln_d? No! Use x25? Wait: save x25 or use x9..x15? _exp_2d/_ln_2d are leaf funcs touching ONLY V-regs! ZERO GPRs clobbered!!)
    # YES! _ln_2d and _exp_2d touch ZERO GPRs! So x8..x15 are 100% preserved across calls to _ln_d/_exp_d!
    a.label("_ss4_prep_k")
    a.cmp_imm(12, 4)
    a.b_cond("hs", "_ss4_prep_done")
    a.lsl_imm(13, 12, 6)           # k * 64 (8 doubles)
    a.add_reg(13, 22, 13)          # th = th4 + k*8
    a.lsl_imm(14, 12, 3)           # k * 8 (lane offset inside 32-byte A/B pair!)
    a.add_reg(14, 24, 14)          # dst_base = x24 + k*8

    # Load th[0..7] into d8..d15 (callee-saved, preserved across _exp_d/_ln_d!)
    a.ldr_d(8, 13, 0)              # d8  = kappa
    a.ldr_d(9, 13, 8)              # d9  = sig_c
    a.ldr_d(10, 13, 16)            # d10 = lam_c
    a.ldr_d(11, 13, 24)            # d11 = mu_x
    a.ldr_d(12, 13, 32)            # d12 = sig_x
    a.ldr_d(13, 13, 40)            # d13 = rho
    a.ldr_d(14, 13, 48)            # d14 = mu_xs
    a.ldr_d(15, 13, 56)            # d15 = sig_m

    # g1 = exp(-kappa * DT)
    a.ldr_d(0, 28, C_DT)
    a.fmul_d(0, 8, 0)
    a.fneg_d(0, 0)
    a.bl("_exp_d")                 # d0 = g1
    a.str_d(0, 14, P_G1)
    a.fmul_d(1, 0, 0)              # d1 = g12
    a.str_d(1, 14, P_G12)

    # w11 = (sig_c^2 / (2*kappa)) * (1 - g12)
    a.ldr_d(2, 28, C_ONE)
    a.fsub_d(3, 2, 1)              # 1 - g12
    a.fmul_d(4, 9, 9)              # sig_c^2
    a.fadd_d(5, 8, 8)              # 2*kappa
    a.fdiv_d(4, 4, 5)              # sig_c^2 / (2*kappa) -> keep in d24!
    a.fmov_d(24, 4)
    a.fmul_d(3, 4, 3)
    a.str_d(3, 14, P_W11)

    # w12 = (rho*sig_c*sig_x / kappa) * (1 - g1)
    a.fsub_d(3, 2, 0)              # 1 - g1
    a.fmul_d(5, 13, 9)
    a.fmul_d(5, 5, 12)
    a.fdiv_d(5, 5, 8)              # rho*sig_c*sig_x/kappa -> keep in d25!
    a.fmov_d(25, 5)
    a.fmul_d(3, 5, 3)
    a.str_d(3, 14, P_W12)

    # w22 = sig_x^2 * DT, mu_dt = mu_x * DT
    a.ldr_d(6, 28, C_DT)
    a.fmul_d(7, 12, 12)            # sig_x^2 -> keep in d26!
    a.fmov_d(26, 7)
    a.fmul_d(3, 7, 6)
    a.str_d(3, 14, P_W22)
    a.fmul_d(3, 11, 6)
    a.str_d(3, 14, P_MU)

    # Clean, fast, ZERO-clobber: compute em0..em3 with TWO _exp_2d calls!
    a.ldp_q_off(0, 1, 21, 0)       # v0 = (T0, T1), v1 = (T2, T3)
    a.dup_2d_lane(2, 8, 0)         # (kappa, kappa)
    a.fmul_2d(0, 0, 2)
    a.fmul_2d(1, 1, 2)
    a.zero_v(3)
    a.fsub_2d(0, 3, 0)             # (-kappa*T0, -kappa*T1)
    a.fsub_2d(1, 3, 1)             # (-kappa*T2, -kappa*T3)
    a.mov_v(28, 1)                 # save (-kappa*T2, -kappa*T3) in v28 (not touched by _exp_2d!)
    a.bl("_exp_2d")                # v0 = (em0, em1)
    a.mov_v(29, 0)                 # v29 = (em0, em1)
    a.mov_v(0, 28)
    a.bl("_exp_2d")                # v0 = (em2, em3)
    a.mov_v(30, 0)                 # v30 = (em2, em3)
    # Note: _exp_2d touches v0..v7, v16..v27 -> v8..v15 and v28..v31 are 100% preserved!

    # Now compute z[m], d[m], g11 (d24), g12_s (d25) with ZERO further calls to _exp_2d!
    a.fmul_d(20, 9, 9); a.fadd_d(21, 8, 8); a.fdiv_d(20, 20, 21)     # d20 = sig_c^2 / (2*kappa)
    a.fmul_d(21, 13, 9); a.fmul_d(21, 21, 12); a.fdiv_d(21, 21, 8)   # d21 = rho*sig_c*sig_x / kappa
    a.fmul_d(22, 12, 12)                                              # d22 = sig_x^2
    a.fdiv_d(23, 10, 8)                                               # d23 = lam_c / kappa
    a.ldr_d(24, 28, C_ZERO)                                           # g11
    a.ldr_d(25, 28, C_ZERO)                                           # g12_s
    a.ldr_d(26, 28, C_ONE)
    a.ldr_d(27, 28, C_EXP_C2)                                         # 0.5

    for m, (src_v, lane, pz, pd) in enumerate([
        (29, 0, P_Z0, P_D0), (29, 1, P_Z1, P_D1),
        (30, 0, P_Z2, P_D2), (30, 1, P_Z3, P_D3),
    ]):
        a.dup_2d_lane(0, src_v, lane)  # d0 = em
        a.str_d(0, 14, pz)
        a.fmul_d(1, 0, 0)              # d1 = em2
        a.fadd_d(24, 24, 1)            # g11 += em2
        a.fadd_d(25, 25, 0)            # g12_s += em
        a.ldr_d(2, 21, m * 8)          # d2 = Tm
        a.fsub_d(3, 26, 1)             # 1 - em2
        a.fmul_d(3, 20, 3)             # (sig_c^2/2k)*(1-em2)
        a.fmadd_d(3, 22, 2, 3)         # + sig_x^2 * Tm
        a.fsub_d(4, 26, 0)             # 1 - em
        a.fmul_d(5, 21, 4)
        a.fadd_d(5, 5, 5)              # 2 * (rho*sc*sx/k) * (1-em)
        a.fadd_d(3, 3, 5)              # var_m
        a.fmul_d(3, 3, 27)             # 0.5 * var_m
        a.fmadd_d(3, 14, 2, 3)         # mu_xs * Tm + 0.5 * var_m
        a.fmsub_d(3, 23, 4, 3)         # - (1 - em) * (lam_c / kappa)
        a.str_d(3, 14, pd)

    # xi0 = y_mat[3] - d[3] (d3 still holds d[3]!)
    a.ldr_d(4, 19, 24)                 # y_mat[3]
    a.fsub_d(4, 4, 3)
    a.str_d(4, 14, P_XI0)

    # s2 = sig_m^2, tau = 1/s2, b11, b12, 2*b12, b22, detB, c0
    a.fmul_d(0, 15, 15)                # d0 = s2
    a.fdiv_d(1, 26, 0)                 # d1 = tau
    a.str_d(1, 14, P_TAU)
    a.fmul_d(2, 1, 24)                 # b11
    a.str_d(2, 14, P_B11)
    a.fmul_d(3, 1, 25)                 # b12
    a.str_d(3, 14, P_B12)
    a.fadd_d(4, 3, 3)                  # 2*b12
    a.str_d(4, 14, P_2B12)
    a.ldr_d(5, 28, C_FOUR)
    a.fmul_d(5, 1, 5)                  # b22 = 4*tau
    a.str_d(5, 14, P_B22)
    a.fmul_d(6, 2, 5)                  # b11*b22
    a.fmsub_d(6, 3, 3, 6)              # detB = b11*b22 - b12^2
    a.str_d(6, 14, P_DB)
    # c0 = 4*LOG_2PI + 4*ln(s2)  (d0 = s2!)
    a.bl("_ln_d")
    a.ldr_d(1, 28, C_FOUR)
    a.ldr_d(2, 28, C_4LOG2PI)
    a.fmadd_d(0, 0, 1, 2)
    a.str_d(0, 14, P_C0)

    a.add_imm(12, 12, 1)
    a.b("_ss4_prep_k")

    # -------------------------------------------------------------------------
    # ZERO-SPILL INTERLEAVED DUAL-STREAM T-LOOP (4 points simultaneously!)
    # Persistent state in v0..v13:
    #   v0,v1 = chiA,chiB | v2,v3 = xiA,xiB | v4,v5 = p11A,p11B
    #   v6,v7 = p12A,p12B | v8,v9 = p22A,p22B | v10,v11 = accA,accB
    #   v12 = 1.0 | v13 = SQRT_HALF
    # -------------------------------------------------------------------------
    a.label("_ss4_prep_done")
    a.zero_v(0); a.zero_v(1)               # chiA = 0, chiB = 0
    a.ldp_q_off(2, 3, 24, P_XI0)           # xiA, xiB
    a.ldr_q(4, 28, C_025); a.mov_v(5, 4)   # p11A, p11B = 0.25
    a.zero_v(6); a.zero_v(7)               # p12A, p12B = 0.0
    a.ldr_q(12, 28, C_ONE)                 # v12 = 1.0 (pinned)
    a.mov_v(8, 12); a.mov_v(9, 12)         # p22A, p22B = 1.0
    a.zero_v(10); a.zero_v(11)             # accA, accB = 0.0
    a.ldr_q(13, 28, C_SQRT_HALF)           # v13 = SQRT_HALF (pinned)

    a.mov_reg(8, 19)                       # x8 = y_ptr = y_mat
    a.mov_reg(9, 20)                       # x9 = t_rem = T

    a.label("_ss4_t_loop")
    a.cbz(9, "_ss4_t_done")

    # 1. Predict cp, xp, Q, detQ, delA, delB -> ISSUE ALL FOUR fdiv.2d IMMEDIATELY
    #    (idA = 1/delA, idB = 1/delB, tA = (mA-1)/(mA+1), tB = (mB-1)/(mB+1))
    #    BEFORE the 4-maturity innovation block so 100% of fdiv latency is hidden!
    a.ldp_q_off(14, 15, 24, P_G1)          # g1A, g1B
    a.ldp_q_off(16, 17, 24, P_G12)         # g12A, g12B
    a.ldp_q_off(18, 19, 24, P_W11)         # w11A, w11B
    a.ldp_q_off(20, 21, 24, P_W12)         # w12A, w12B
    a.ldp_q_off(22, 23, 24, P_W22)         # w22A, w22B
    a.ldp_q_off(24, 25, 24, P_MU)          # muA, muB

    a.fmul_2d(0, 0, 14); a.fmul_2d(1, 1, 15)          # cpA, cpB
    a.fadd_2d(2, 2, 24); a.fadd_2d(3, 3, 25)          # xpA, xpB
    a.fmla_2d(18, 16, 4); a.fmla_2d(19, 17, 5)        # q11A(18), q11B(19)
    a.fmla_2d(20, 14, 6); a.fmla_2d(21, 15, 7)        # q12A(20), q12B(21)
    a.fadd_2d(8, 8, 22);  a.fadd_2d(9, 9, 23)         # q22A(8),  q22B(9)

    # detQA(14), detQB(15)
    a.fmul_2d(14, 18, 8); a.fmul_2d(15, 19, 9)
    a.fmls_2d(14, 20, 20); a.fmls_2d(15, 21, 21)

    # delA(16), delB(17) — keep b11(22,23), b12(24,25), b22(26,27) for P numerators right after!
    a.ldp_q_off(22, 23, 24, P_B11)
    a.ldp_q_off(24, 25, 24, P_B12)
    a.ldp_q_off(26, 27, 24, P_B22)
    a.ldp_q_off(28, 29, 24, P_DB)
    a.mov_v(16, 12); a.mov_v(17, 12)                  # 1.0
    a.fmla_2d(16, 22, 18); a.fmla_2d(17, 23, 19)      # + b11*q11
    a.fadd_2d(30, 24, 24); a.fadd_2d(31, 25, 25)      # 2*b12 (no extra load!)
    a.fmla_2d(16, 30, 20); a.fmla_2d(17, 31, 21)      # + 2*b12*q12
    a.fmla_2d(16, 26, 8);  a.fmla_2d(17, 27, 9)       # + b22*q22
    a.fmla_2d(16, 28, 14); a.fmla_2d(17, 29, 15)      # delA(16), delB(17)

    # Compute P numerators right now into v4..v9 using b11(22,23), b12(24,25), b22(26,27) — ZERO reloads!
    a.fmla_2d(18, 26, 14); a.fmla_2d(19, 27, 15)      # num_p11 -> 18,19
    a.fmls_2d(20, 24, 14); a.fmls_2d(21, 25, 15)      # num_p12 -> 20,21
    a.fmla_2d(8, 22, 14);  a.fmla_2d(9, 23, 15)       # num_p22 -> 8,9
    a.mov_v(4, 18); a.mov_v(5, 19)                    # num_p11 -> v4,v5
    a.mov_v(6, 20); a.mov_v(7, 21)                    # num_p12 -> v6,v7

    # ISSUE FDIV #1 (idA=v14, idB=v15) AND PREPARE + ISSUE FDIV #2 (tA=v16, tB=v17)!
    a.fdiv_2d(14, 12, 16)                             # idA (in flight!)
    a.fdiv_2d(15, 12, 17)                             # idB (in flight!)

    # Range-reduce delA(16), delB(17) -> kfA(18), kfB(19) & issue FDIV #2 (tA=16, tB=17)!
    a.sub_2d(18, 16, 13);  a.sub_2d(19, 17, 13)
    a.sshr_2d(18, 18, 52); a.sshr_2d(19, 19, 52)
    a.shl_2d(20, 18, 52);  a.shl_2d(21, 19, 52)
    a.sub_2d(16, 16, 20);  a.sub_2d(17, 17, 21)       # mA, mB
    a.scvtf_2d(18, 18);    a.scvtf_2d(19, 19)         # kfA(18), kfB(19) — keep until Estrin!
    a.fsub_2d(20, 16, 12); a.fsub_2d(21, 17, 12)      # m - 1
    a.fadd_2d(22, 16, 12); a.fadd_2d(23, 17, 12)      # m + 1
    a.fdiv_2d(16, 20, 22)                             # tA (in flight!)
    a.fdiv_2d(17, 21, 23)                             # tB (in flight!)

    # Fold kf*LN2_HI + kf*LN2_LO into accA(10), accB(11) RIGHT NOW while all 4 fdivs run!
    a.ldp_q_off(20, 21, 28, C_LN2_HI_LN)              # LN2_HI, LN2_LO
    a.fmla_2d(10, 18, 20); a.fmla_2d(11, 19, 20)      # acc += kf * LN2_HI
    a.fmla_2d(10, 18, 21); a.fmla_2d(11, 19, 21)      # acc += kf * LN2_LO
    # Now v18, v19 are FREE! Live regs: v0..v13 (state+const), v14,v15 (idA,idB), v16,v17 (tA,tB)!

    # 2. WHILE ALL 4 fdiv.2d COMPLETE IN PARALLEL: run all 4 maturities v0..v3 -> vv(18,19), szv(20,21), sv(22,23)!
    a.ldp_q_post(30, 31, 8, 32)                       # v30=(y0,y1), v31=(y2,y3)
    # Maturity 0
    a.dup_2d_lane(24, 30, 0)
    a.ldp_q_off(26, 27, 24, P_D0)
    a.ldp_q_off(28, 29, 24, P_Z0)
    a.fsub_2d(26, 24, 26); a.fsub_2d(27, 24, 27)
    a.fsub_2d(26, 26, 2);  a.fsub_2d(27, 27, 3)
    a.fmls_2d(26, 28, 0);  a.fmls_2d(27, 29, 1)
    a.fmul_2d(18, 26, 26); a.fmul_2d(19, 27, 27)      # vv
    a.fmul_2d(20, 28, 26); a.fmul_2d(21, 29, 27)      # szv
    a.mov_v(22, 26);       a.mov_v(23, 27)            # sv
    # Maturity 1
    a.dup_2d_lane(24, 30, 1)
    a.ldp_q_off(26, 27, 24, P_D1)
    a.ldp_q_off(28, 29, 24, P_Z1)
    a.fsub_2d(26, 24, 26); a.fsub_2d(27, 24, 27)
    a.fsub_2d(26, 26, 2);  a.fsub_2d(27, 27, 3)
    a.fmls_2d(26, 28, 0);  a.fmls_2d(27, 29, 1)
    a.fmla_2d(18, 26, 26); a.fmla_2d(19, 27, 27)
    a.fmla_2d(20, 28, 26); a.fmla_2d(21, 29, 27)
    a.fadd_2d(22, 22, 26); a.fadd_2d(23, 23, 27)
    # Maturity 2
    a.dup_2d_lane(24, 31, 0)
    a.ldp_q_off(26, 27, 24, P_D2)
    a.ldp_q_off(28, 29, 24, P_Z2)
    a.fsub_2d(26, 24, 26); a.fsub_2d(27, 24, 27)
    a.fsub_2d(26, 26, 2);  a.fsub_2d(27, 27, 3)
    a.fmls_2d(26, 28, 0);  a.fmls_2d(27, 29, 1)
    a.fmla_2d(18, 26, 26); a.fmla_2d(19, 27, 27)
    a.fmla_2d(20, 28, 26); a.fmla_2d(21, 29, 27)
    a.fadd_2d(22, 22, 26); a.fadd_2d(23, 23, 27)
    # Maturity 3
    a.dup_2d_lane(24, 31, 1)
    a.ldp_q_off(26, 27, 24, P_D3)
    a.ldp_q_off(28, 29, 24, P_Z3)
    a.fsub_2d(26, 24, 26); a.fsub_2d(27, 24, 27)
    a.fsub_2d(26, 26, 2);  a.fsub_2d(27, 27, 3)
    a.fmls_2d(26, 28, 0);  a.fmls_2d(27, 29, 1)
    a.fmla_2d(18, 26, 26); a.fmla_2d(19, 27, 27)
    a.fmla_2d(20, 28, 26); a.fmla_2d(21, 29, 27)
    a.fadd_2d(22, 22, 26); a.fadd_2d(23, 23, 27)

    # 3. ALL 4 fdivs (idA=14, idB=15, tA=16, tB=17) ARE NOW 100% READY!
    #    Finalize P = num * id, u1/u2, dc/dx, chi/xi, quad INTERLEAVED with Estrin ln(m)!
    a.fmul_2d(4, 4, 14);   a.fmul_2d(5, 5, 15)        # p11A, p11B
    a.fmul_2d(6, 6, 14);   a.fmul_2d(7, 7, 15)        # p12A, p12B
    a.fmul_2d(8, 8, 14);   a.fmul_2d(9, 9, 15)        # p22A, p22B
    # Now v14, v15 are FREE! Start t2, t4, t8 from tA(16), tB(17) right alongside tau scaling!
    a.ldp_q_off(24, 25, 24, P_TAU)
    a.fmul_2d(14, 16, 16); a.fmul_2d(15, 17, 17)      # t2A(14), t2B(15)
    a.fmul_2d(20, 20, 24); a.fmul_2d(21, 21, 25)      # u1A, u1B
    a.fmul_2d(22, 22, 24); a.fmul_2d(23, 23, 25)      # u2A, u2B
    a.fmul_2d(18, 18, 24); a.fmul_2d(19, 19, 25)      # tau*vv A, B

    # dc(24,25), dx(26,27) interleaved with t4(28,29), 2*t(16,17)
    a.fmul_2d(24, 4, 20);  a.fmul_2d(25, 5, 21)
    a.fmul_2d(26, 6, 20);  a.fmul_2d(27, 7, 21)
    a.fmul_2d(28, 14, 14); a.fmul_2d(29, 15, 15)      # t4A(28), t4B(29)
    a.fmla_2d(24, 6, 22);  a.fmla_2d(25, 7, 23)       # dcA, dcB
    a.fmla_2d(26, 8, 22);  a.fmla_2d(27, 9, 23)       # dxA, dxB
    a.fadd_2d(16, 16, 16); a.fadd_2d(17, 17, 17)      # 2*tA, 2*tB

    a.fadd_2d(0, 0, 24);   a.fadd_2d(1, 1, 25)        # chi = cp + dc
    a.fadd_2d(2, 2, 26);   a.fadd_2d(3, 3, 27)        # xi  = xp + dx
    a.fmls_2d(18, 20, 24); a.fmls_2d(19, 21, 25)      # tau*vv - u1*dc
    a.fmls_2d(18, 22, 26); a.fmls_2d(19, 23, 27)      # quad
    a.fadd_2d(10, 10, 18); a.fadd_2d(11, 11, 19)      # acc += quad
    a.fadd_2d(10, 10, 16); a.fadd_2d(11, 11, 17)      # acc += 2*t

    # Estrin 8-term minimax poly(t2) (IDENTICAL coefficients to Mode 2 _ln_2d!)
    # Live: t2(14,15), 2*t(16,17), t4(28,29). Free: v18..v27, v30, v31!
    a.fmul_2d(16, 16, 14); a.fmul_2d(17, 17, 15)      # 2*t*t2 (16,17)
    a.ldp_q_off(18, 19, 28, C_LN_C0)                  # c0, c1
    a.ldp_q_off(20, 21, 28, C_LN_C2)                  # c2, c3
    a.mov_v(24, 18); a.fmla_2d(18, 14, 19); a.fmla_2d(24, 15, 19)  # p01A(18), p01B(24)
    a.mov_v(25, 20); a.fmla_2d(20, 14, 21); a.fmla_2d(25, 15, 21)  # p23A(20), p23B(25)
    a.fmla_2d(18, 28, 20); a.fmla_2d(24, 29, 25)                   # lo_pA(18), lo_pB(24)
    a.ldp_q_off(20, 21, 28, C_LN_C4)                  # c4, c5
    a.ldp_q_off(22, 23, 28, C_LN_C6)                  # c6, c7
    a.mov_v(26, 20); a.fmla_2d(20, 14, 21); a.fmla_2d(26, 15, 21)  # p45A(20), p45B(26)
    a.mov_v(27, 22); a.fmla_2d(22, 14, 23); a.fmla_2d(27, 15, 23)  # p67A(22), p67B(27)
    a.fmla_2d(20, 28, 22); a.fmla_2d(26, 29, 27)                   # hi_pA(20), hi_pB(26)
    a.fmul_2d(28, 28, 28); a.fmul_2d(29, 29, 29)                   # t8A(28), t8B(29)
    a.fmla_2d(18, 28, 20); a.fmla_2d(24, 29, 26)                   # polyA(18), polyB(24)
    a.fmla_2d(10, 16, 18); a.fmla_2d(11, 17, 24)                   # acc += (2*t*t2)*poly

    a.sub_imm(9, 9, 1)
    a.b("_ss4_t_loop")

    # Finalize: ll = -0.5 * (T * c0 + acc)
    a.label("_ss4_t_done")
    a.ucvtf_d_x(14, 20)
    a.dup_2d_lane(14, 14, 0)               # (T, T)
    a.ldp_q_off(16, 17, 24, P_C0)          # c0A, c0B
    a.ldr_q(18, 28, C_NHALF)               # -0.5
    a.fmla_2d(10, 14, 16)                  # accA + T*c0A
    a.fmla_2d(11, 14, 17)                  # accB + T*c0B
    a.fmul_2d(10, 10, 18)                  # llA
    a.fmul_2d(11, 11, 18)                  # llB
    a.stp_q_off(10, 11, 23, 0)             # store ll_out[0..3]

    a.add_imm(SP, SP, 704)
    a.ldp_q_off(14, 15, SP, 96)
    a.ldp_q_off(12, 13, SP, 64)
    a.ldp_q_off(10, 11, SP, 32)
    a.ldp_q_post(8, 9, SP, 128)
    a.ldp_x_off(23, 24, SP, 48)
    a.ldp_x_off(21, 22, SP, 32)
    a.ldp_x_off(19, 20, SP, 16)
    a.ldp_x_post(29, 30, SP, 64)
    a.ret()

    # =========================================================================
    # Helper: _ss_kalman_ll_final
    # Final MLE pass: computes ll_final (d0), chi_filt, xi_filt, rmse_log[4], rmse_usd[4]
    # Args: x0=y_mat, x1=T, x2=mats, x3=th[8], x4=chi_out, x5=xi_out,
    #       x6=rmse_log[4], x7=rmse_usd[4], [sp_caller]=fut_raw -> pass fut_raw in x8?
    # Better: pass fut_raw in x15 (caller sets x15 = ss_fut before bl)!
    # =========================================================================
    a.label("_ss_kalman_ll_final")
    a.stp_x_pre(29, 30, SP, -80)
    a.stp_x_off(19, 20, SP, 16)
    a.stp_x_off(21, 22, SP, 32)
    a.stp_x_off(23, 24, SP, 48)
    a.stp_x_off(25, 26, SP, 64)
    a.stp_q_pre(8, 9, SP, -128)
    a.stp_q_off(10, 11, SP, 32)
    a.stp_q_off(12, 13, SP, 64)
    a.stp_q_off(14, 15, SP, 96)
    # 256B local scratch for z[4](0), d[4](32), se_log[4](64), se_usd[4](96), params(128..255)
    a.sub_imm(SP, SP, 256)
    a.mov_sp(26, SP)

    a.mov_reg(19, 0)   # y_mat
    a.mov_reg(20, 1)   # T
    a.mov_reg(21, 2)   # mats
    a.mov_reg(22, 3)   # th
    a.mov_reg(23, 4)   # chi_out
    a.mov_reg(24, 5)   # xi_out
    a.mov_reg(25, 15)  # fut_raw
    a.str_x(6, 26, 224)  # rmse_log
    a.str_x(7, 26, 232)  # rmse_usd

    # Zero se_log[4], se_usd[4]
    a.zero_v(0)
    a.stp_q_off(0, 0, 26, 64)
    a.stp_q_off(0, 0, 26, 96)

    # Load th[0..7] -> d8..d15
    a.ldr_d(8, 22, 0); a.ldr_d(9, 22, 8); a.ldr_d(10, 22, 16); a.ldr_d(11, 22, 24)
    a.ldr_d(12, 22, 32); a.ldr_d(13, 22, 40); a.ldr_d(14, 22, 48); a.ldr_d(15, 22, 56)

    # g1 = exp(-kappa*DT)
    a.ldr_d(0, 28, C_DT); a.fmul_d(0, 8, 0); a.fneg_d(0, 0)
    a.bl("_exp_d")
    a.str_d(0, 26, 128)                # g1
    a.fmul_d(1, 0, 0)
    a.str_d(1, 26, 136)                # g12
    a.ldr_d(2, 28, C_ONE)
    a.fsub_d(3, 2, 1); a.fmul_d(4, 9, 9); a.fadd_d(5, 8, 8); a.fdiv_d(4, 4, 5); a.fmul_d(3, 4, 3)
    a.str_d(3, 26, 144)                # w11
    a.fsub_d(3, 2, 0); a.fmul_d(5, 13, 9); a.fmul_d(5, 5, 12); a.fdiv_d(5, 5, 8); a.fmul_d(3, 5, 3)
    a.str_d(3, 26, 152)                # w12
    a.ldr_d(6, 28, C_DT); a.fmul_d(7, 12, 12); a.fmul_d(3, 7, 6)
    a.str_d(3, 26, 160)                # w22
    a.fmul_d(3, 11, 6)
    a.str_d(3, 26, 168)                # mu_dt

    # em0..em3 via two _exp_2d calls
    a.ldp_q_off(0, 1, 21, 0)
    a.dup_2d_lane(2, 8, 0)
    a.fmul_2d(0, 0, 2); a.fmul_2d(1, 1, 2)
    a.zero_v(3); a.fsub_2d(0, 3, 0); a.fsub_2d(1, 3, 1)
    a.mov_v(28, 1)
    a.bl("_exp_2d"); a.mov_v(29, 0)
    a.mov_v(0, 28)
    a.bl("_exp_2d"); a.mov_v(30, 0)
    a.stp_q_off(29, 30, 26, 0)         # z[0..3] at [26+0..24]

    a.fmul_d(20, 9, 9); a.fadd_d(21, 8, 8); a.fdiv_d(20, 20, 21)
    a.fmul_d(21, 13, 9); a.fmul_d(21, 21, 12); a.fdiv_d(21, 21, 8)
    a.fmul_d(22, 12, 12); a.fdiv_d(23, 10, 8)
    a.ldr_d(24, 28, C_ZERO); a.ldr_d(25, 28, C_ZERO)
    a.ldr_d(26, 28, C_ONE); a.ldr_d(27, 28, C_EXP_C2)
    for m in range(4):
        a.ldr_d(0, 26, m * 8)          # z[m]
        a.fmul_d(1, 0, 0)
        a.fadd_d(24, 24, 1); a.fadd_d(25, 25, 0)
        a.ldr_d(2, 21, m * 8)          # Tm
        a.fsub_d(3, 26, 1); a.fmul_d(3, 20, 3); a.fmadd_d(3, 22, 2, 3)
        a.fsub_d(4, 26, 0); a.fmul_d(5, 21, 4); a.fadd_d(5, 5, 5); a.fadd_d(3, 3, 5)
        a.fmul_d(3, 3, 27); a.fmadd_d(3, 14, 2, 3); a.fmsub_d(3, 23, 4, 3)
        a.str_d(3, 26, 32 + m * 8)     # d[m]

    # tau, b11, b12, b22, detB, c0
    a.fmul_d(0, 15, 15)                # s2
    a.fdiv_d(1, 26, 0); a.str_d(1, 26, 176)         # tau
    a.fmul_d(2, 1, 24); a.str_d(2, 26, 184)         # b11
    a.fmul_d(3, 1, 25); a.str_d(3, 26, 192)         # b12
    a.ldr_d(4, 28, C_FOUR); a.fmul_d(4, 1, 4); a.str_d(4, 26, 200)  # b22
    a.fmul_d(5, 2, 4); a.fmsub_d(5, 3, 3, 5); a.str_d(5, 26, 208)   # detB
    a.bl("_ln_d")
    a.ldr_d(1, 28, C_FOUR); a.ldr_d(2, 28, C_4LOG2PI)
    a.fmadd_d(0, 0, 1, 2); a.str_d(0, 26, 216)      # c0

    # State in d8..d13: chi(8), xi(9), p11(10), p12(11), p22(12), ll(13)
    a.ldr_d(8, 28, C_ZERO)
    a.ldr_d(9, 19, 24); a.ldr_d(0, 26, 56); a.fsub_d(9, 9, 0)  # y_mat[3] - d[3]
    a.ldr_d(10, 28, C_025); a.ldr_d(11, 28, C_ZERO); a.ldr_d(12, 28, C_ONE)
    a.ldr_d(13, 28, C_ZERO)

    a.movz(9, 0)                       # t = 0
    a.label("_ssf_loop")
    a.cmp_reg(9, 20)
    a.b_cond("hs", "_ssf_done")

    a.ldr_d(0, 26, 128); a.fmul_d(8, 8, 0)                     # cp
    a.ldr_d(1, 26, 168); a.fadd_d(9, 9, 1)                     # xp
    a.ldr_d(2, 26, 136); a.ldr_d(3, 26, 144); a.fmadd_d(10, 10, 2, 3)  # q11
    a.ldr_d(3, 26, 152); a.fmadd_d(11, 11, 0, 3)                       # q12
    a.ldr_d(3, 26, 160); a.fadd_d(12, 12, 3)                           # q22

    # yt ptr -> x10
    a.lsl_imm(10, 9, 5)
    a.add_reg(10, 19, 10)

    # Innovations v0..v3 -> vv(d14), szv(d15), sv(d16)
    a.ldr_d(14, 28, C_ZERO); a.ldr_d(15, 28, C_ZERO); a.ldr_d(16, 28, C_ZERO)
    for m in range(4):
        a.ldr_d(0, 10, m * 8)          # y_m
        a.ldr_d(1, 26, 32 + m * 8)     # d_m
        a.ldr_d(2, 26, m * 8)          # z_m
        a.fsub_d(0, 0, 1); a.fsub_d(0, 0, 9); a.fmsub_d(0, 2, 8, 0)   # v_m
        a.fmadd_d(14, 0, 0, 14)        # vv += v^2
        a.fmadd_d(15, 2, 0, 15)        # szv += z*v
        a.fadd_d(16, 16, 0)            # sv += v

    a.ldr_d(17, 26, 176)               # tau
    a.fmul_d(15, 15, 17)               # u1
    a.fmul_d(16, 16, 17)               # u2
    a.fmul_d(14, 14, 17)               # tau*vv

    a.fmul_d(0, 10, 12); a.fmsub_d(0, 11, 11, 0)   # d0 = detQ
    a.ldr_d(1, 26, 184); a.ldr_d(2, 26, 192); a.ldr_d(3, 26, 200); a.ldr_d(4, 26, 208)
    a.ldr_d(5, 28, C_ONE)
    a.fmadd_d(5, 1, 10, 5)
    a.fadd_d(6, 2, 2); a.fmadd_d(5, 6, 11, 5)
    a.fmadd_d(5, 3, 12, 5)
    a.fmadd_d(5, 4, 0, 5)              # d5 = delta
    a.ldr_d(6, 28, C_ONE); a.fdiv_d(6, 6, 5)       # d6 = inv_delta

    a.fmadd_d(10, 3, 0, 10); a.fmul_d(10, 10, 6)   # p11
    a.fmsub_d(11, 2, 0, 11); a.fmul_d(11, 11, 6)   # p12
    a.fmadd_d(12, 1, 0, 12); a.fmul_d(12, 12, 6)   # p22

    a.fmul_d(0, 10, 15); a.fmadd_d(0, 11, 16, 0)   # dc
    a.fmul_d(1, 11, 15); a.fmadd_d(1, 12, 16, 1)   # dx
    a.fadd_d(8, 8, 0); a.fadd_d(9, 9, 1)           # chi, xi
    a.fmsub_d(14, 15, 0, 14); a.fmsub_d(14, 16, 1, 14)  # quad -> save in d28 (preserved across _ln_d!)
    a.fmov_d(28, 14)
    a.fmov_d(0, 5)                     # delta
    a.bl("_ln_d")                      # d0 = ln(delta)
    a.ldr_d(1, 26, 216)                # c0
    a.fadd_d(0, 0, 1); a.fadd_d(0, 0, 28)
    a.ldr_d(2, 28, C_NHALF)
    a.fmadd_d(13, 0, 2, 13)            # ll += -0.5*(c0 + ln(delta) + quad)

    # Store chi_out[t], xi_out[t] and accumulate curve RMSE (if chi_out != 0)
    a.cbz(23, "_ssf_next")
    a.str_d_reg(8, 23, 9)
    a.str_d_reg(9, 24, 9)
    a.lsl_imm(11, 9, 5)
    a.add_reg(11, 25, 11)              # fut_raw + t*4
    for m in range(4):
        a.ldr_d(0, 26, 32 + m * 8)     # d[m]
        a.ldr_d(1, 26, m * 8)          # z[m]
        a.fadd_d(0, 0, 9)              # d[m] + xi
        a.fmadd_d(0, 1, 8, 0)          # yhat
        a.ldr_d(2, 10, m * 8)          # y[t,m]
        a.fsub_d(2, 2, 0)              # err_log
        a.ldr_d(3, 26, 64 + m * 8)
        a.fmadd_d(3, 2, 2, 3)
        a.str_d(3, 26, 64 + m * 8)
        a.bl("_exp_d")                 # d0 = fhat = exp(yhat)
        a.ldr_d(2, 11, m * 8)          # fut_raw[t,m]
        a.fsub_d(2, 2, 0)              # err_usd
        a.ldr_d(3, 26, 96 + m * 8)
        a.fmadd_d(3, 2, 2, 3)
        a.str_d(3, 26, 96 + m * 8)

    a.label("_ssf_next")
    a.add_imm(9, 9, 1)
    a.b("_ssf_loop")

    a.label("_ssf_done")
    a.cbz(23, "_ssf_ret")
    a.ldr_x(6, 26, 224)                # rmse_log
    a.ldr_x(7, 26, 232)                # rmse_usd
    a.ucvtf_d_x(1, 20)                 # (double)T
    for m in range(4):
        a.ldr_d(0, 26, 64 + m * 8); a.fdiv_d(0, 0, 1); a.fsqrt_d(0, 0); a.str_d(0, 6, m * 8)
        a.ldr_d(0, 26, 96 + m * 8); a.fdiv_d(0, 0, 1); a.fsqrt_d(0, 0); a.str_d(0, 7, m * 8)

    a.label("_ssf_ret")
    a.fmov_d(0, 13)                    # return ll in d0
    a.add_imm(SP, SP, 256)
    a.ldp_q_off(14, 15, SP, 96)
    a.ldp_q_off(12, 13, SP, 64)
    a.ldp_q_off(10, 11, SP, 32)
    a.ldp_q_post(8, 9, SP, 128)
    a.ldp_x_off(25, 26, SP, 64)
    a.ldp_x_off(23, 24, SP, 48)
    a.ldp_x_off(21, 22, SP, 32)
    a.ldp_x_off(19, 20, SP, 16)
    a.ldp_x_post(29, 30, SP, 80)
    a.ret()

    # =========================================================================
    # Helpers: _u_to_theta(x0=u[8], x1=th[8]) and _theta_to_u(x0=th[8], x1=u[8])
    # =========================================================================
    def emit_clamp(d_reg: int, lo_off: int, hi_off: int) -> None:
        a.ldr_d(29, 28, lo_off)
        a.fcmp_d(d_reg, 29)
        a.fcsel_d(d_reg, 29, d_reg, "lt")
        a.ldr_d(29, 28, hi_off)
        a.fcmp_d(d_reg, 29)
        a.fcsel_d(d_reg, 29, d_reg, "gt")

    a.label("_u_to_theta")
    a.stp_x_pre(29, 30, SP, -16)
    # th[0] = exp(clamp(u[0], -5, 4))
    a.ldr_d(0, 0, 0); emit_clamp(0, C_NEG5, C_FOUR); a.bl("_exp_d"); a.str_d(0, 1, 0)
    # th[1] = exp(clamp(u[1], -6, 1.5))
    a.ldr_d(0, 0, 8); emit_clamp(0, C_NEG6, C_1P5); a.bl("_exp_d"); a.str_d(0, 1, 8)
    # th[2] = clamp(u[2], -5, 5)
    a.ldr_d(0, 0, 16); emit_clamp(0, C_NEG5, C_FIVE); a.str_d(0, 1, 16)
    # th[3] = clamp(u[3], -2, 2)
    a.ldr_d(0, 0, 24); emit_clamp(0, C_NEGTWO, C_TWO); a.str_d(0, 1, 24)
    # th[4] = exp(clamp(u[4], -6, 1.5))
    a.ldr_d(0, 0, 32); emit_clamp(0, C_NEG6, C_1P5); a.bl("_exp_d"); a.str_d(0, 1, 32)
    # th[5] = tanh(clamp(u[5], -3, 3))
    a.ldr_d(0, 0, 40); emit_clamp(0, C_NEG3, C_THREE); a.fadd_d(0, 0, 0); a.bl("_exp_d")
    a.ldr_d(1, 28, C_ONE); a.fsub_d(2, 0, 1); a.fadd_d(3, 0, 1); a.fdiv_d(0, 2, 3); a.str_d(0, 1, 40)
    # th[6] = clamp(u[6], -2, 2)
    a.ldr_d(0, 0, 48); emit_clamp(0, C_NEGTWO, C_TWO); a.str_d(0, 1, 48)
    # th[7] = exp(clamp(u[7], -9, 0))
    a.ldr_d(0, 0, 56); emit_clamp(0, C_NEG9, C_ZERO); a.bl("_exp_d"); a.str_d(0, 1, 56)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    a.label("_theta_to_u")
    a.stp_x_pre(29, 30, SP, -16)
    a.ldr_d(0, 0, 0); a.bl("_ln_d"); a.str_d(0, 1, 0)
    a.ldr_d(0, 0, 8); a.bl("_ln_d"); a.str_d(0, 1, 8)
    a.ldr_d(0, 0, 16); a.str_d(0, 1, 16)
    a.ldr_d(0, 0, 24); a.str_d(0, 1, 24)
    a.ldr_d(0, 0, 32); a.bl("_ln_d"); a.str_d(0, 1, 32)
    a.ldr_d(0, 0, 40); emit_clamp(0, C_RHO_CL_LO, C_RHO_CL_HI)
    a.ldr_d(1, 28, C_ONE); a.fadd_d(2, 1, 0); a.fsub_d(3, 1, 0); a.fdiv_d(0, 2, 3)
    a.bl("_ln_d"); a.ldr_d(1, 28, C_EXP_C2); a.fmul_d(0, 0, 1); a.str_d(0, 1, 40)
    a.ldr_d(0, 0, 48); a.str_d(0, 1, 48)
    a.ldr_d(0, 0, 56); a.bl("_ln_d"); a.str_d(0, 1, 56)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    # =========================================================================
    # Helper: _nelder_mead_ss(x0=y_mat, x1=T, x2=mats, x3=th_init, x4=th_best,
    #                         x5=max_iters, d0=step_scale) -> d0=best_ll
    # Speculative 4-point NEON Nelder-Mead with both f_spread and u_diam checks!
    # =========================================================================
    # Local frame (1440 bytes, base x24):
    #   0..575    : simp[9][8] (9 * 64 = 576B)
    #   576..647  : fval[9]    (72B, pad to 80 -> 656)
    #   656..719  : cen[8]     (64B)
    #   720..975  : trial_u[4][8] (xr, xe, xoc, xic = 256B)
    #   976..1231 : trial_th[4][8] (256B)
    #   1232..1263: ll4[4]    (32B)
    #   1264..1335: ord[9]    (9*8 = 72B)
    #   1344..1351: step_scale (8B)
    NM_SIMP  = 0
    NM_FVAL  = 576
    NM_CEN   = 656
    NM_TU    = 720
    NM_TTH   = 976
    NM_LL4   = 1232
    NM_ORD   = 1264
    NM_SCALE = 1344

    a.label("_nelder_mead_ss")
    a.stp_x_pre(29, 30, SP, -80)
    a.stp_x_off(19, 20, SP, 16)
    a.stp_x_off(21, 22, SP, 32)
    a.stp_x_off(23, 24, SP, 48)
    a.stp_x_off(25, 26, SP, 64)
    a.sub_imm(SP, SP, 1440)
    a.mov_sp(24, SP)

    a.mov_reg(19, 0)   # y_mat
    a.mov_reg(20, 1)   # T
    a.mov_reg(21, 2)   # mats
    a.mov_reg(22, 3)   # th_init
    a.mov_reg(23, 4)   # th_best
    a.mov_reg(26, 5)   # max_iters
    a.str_d(0, 24, NM_SCALE)

    # simp[0] = theta_to_u(th_init)
    a.mov_reg(0, 22)
    a.mov_reg(1, 24)
    a.bl("_theta_to_u")

    # Initialize simp[1..8] = simp[0] + step[i-1] * step_scale * e_{i-1}
    a.ldr_d(2, 24, NM_SCALE)
    step_offs = [C_STEP_A, C_STEP_B, C_STEP_B, C_P05, C_STEP_B, C_STEP_B, C_P05, C_STEP_A]
    for i in range(1, 9):
        dst = i * 64
        for qoff in (0, 32):
            a.ldp_q_off(0, 1, 24, qoff)
            a.stp_q_off(0, 1, 24, dst + qoff)
        joff = (i - 1) * 8
        a.ldr_d(0, 24, dst + joff)
        a.ldr_d(1, 28, step_offs[i - 1])
        a.fmadd_d(0, 1, 2, 0)
        a.str_d(0, 24, dst + joff)

    # Evaluate initial 9 vertices in 3 calls to _ss_kalman_ll_4pt (0..3, 4..7, 8+pad)!
    for batch_start, count in [(0, 4), (4, 4), (8, 1)]:
        for k in range(4):
            idx = batch_start + (k if k < count else 0)
            a.add_imm(0, 24, idx * 64)
            a.add_imm(1, 24, NM_TTH + k * 64)
            a.bl("_u_to_theta")
        a.mov_reg(0, 19); a.mov_reg(1, 20); a.mov_reg(2, 21)
        a.add_imm(3, 24, NM_TTH)
        a.add_imm(4, 24, NM_LL4)
        a.bl("_ss_kalman_ll_4pt")
        for k in range(count):
            a.ldr_d(0, 24, NM_LL4 + k * 8)
            a.str_d(0, 24, NM_FVAL + (batch_start + k) * 8)

    # Main max_iters loop (x25 = iter, x26 = max_iters)
    a.movz(25, 0)
    a.label("_nm_iter")
    a.cmp_reg(25, 26)
    a.b_cond("hs", "_nm_done")

    # Initialize ord[0..8] = 0..8 and selection-sort descending by fval
    for i in range(9):
        a.movz(0, i); a.str_x(0, 24, NM_ORD + i * 8)
    a.movz(8, 0)
    a.label("_nm_sort_i")
    a.cmp_imm(8, 8)
    a.b_cond("hs", "_nm_sort_done")
    a.add_imm(9, 8, 1)
    a.label("_nm_sort_j")
    a.cmp_imm(9, 9)
    a.b_cond("hs", "_nm_sort_inext")
    a.add_imm(10, 24, NM_ORD)
    a.ldr_x_reg(11, 10, 8)             # oi = ord[i]
    a.ldr_x_reg(12, 10, 9)             # oj = ord[j]
    a.add_imm(13, 24, NM_FVAL)
    a.ldr_d_reg(0, 13, 11)
    a.ldr_d_reg(1, 13, 12)
    a.fcmp_d(1, 0)
    a.b_cond("le", "_nm_sort_jnext")
    a.str_x_reg(12, 10, 8)
    a.str_x_reg(11, 10, 9)
    a.label("_nm_sort_jnext")
    a.add_imm(9, 9, 1)
    a.b("_nm_sort_j")
    a.label("_nm_sort_inext")
    a.add_imm(8, 8, 1)
    a.b("_nm_sort_i")

    a.label("_nm_sort_done")
    a.ldr_x(8, 24, NM_ORD + 0)         # best
    a.ldr_x(9, 24, NM_ORD + 56)        # sec_worst (ord[7])
    a.ldr_x(10, 24, NM_ORD + 64)       # worst (ord[8])
    a.add_imm(13, 24, NM_FVAL)
    a.ldr_d_reg(0, 13, 8)              # f_best
    a.ldr_d_reg(1, 13, 10)             # f_worst
    a.fsub_d(2, 0, 1)
    a.ldr_d(3, 28, C_NM_FTOL)
    a.fcmp_d(2, 3)
    a.b_cond("ge", "_nm_not_conv")
    # Also verify simplex L-infinity diameter < 1e-5 before stopping
    a.ldr_d(4, 28, C_ZERO)             # u_diam = 0.0
    a.lsl_imm(14, 8, 6); a.add_reg(14, 24, 14)   # &simp[best]
    a.movz(11, 1)
    a.label("_nm_diam_i")
    a.cmp_imm(11, 9); a.b_cond("hs", "_nm_diam_chk")
    a.add_imm(12, 24, NM_ORD); a.ldr_x_reg(12, 12, 11)
    a.lsl_imm(15, 12, 6); a.add_reg(15, 24, 15)  # &simp[ord[i]]
    a.movz(0, 0)
    a.label("_nm_diam_j")
    a.cmp_imm(0, 8); a.b_cond("hs", "_nm_diam_inext")
    a.ldr_d_reg(5, 15, 0); a.ldr_d_reg(6, 14, 0)
    a.fsub_d(5, 5, 6); a.fabs_d(5, 5)
    a.fcmp_d(5, 4); a.fcsel_d(4, 5, 4, "gt")
    a.add_imm(0, 0, 1); a.b("_nm_diam_j")
    a.label("_nm_diam_inext")
    a.add_imm(11, 11, 1); a.b("_nm_diam_i")
    a.label("_nm_diam_chk")
    a.ldr_d(3, 28, C_NM_UTOL)
    a.fcmp_d(4, 3)
    a.b_cond("lt", "_nm_done")
    a.label("_nm_not_conv")

    # Compute centroid cen[0..7] of ord[0..7] using NEON .2d (4 vectors = 8 doubles)
    a.zero_v(0); a.zero_v(1); a.zero_v(2); a.zero_v(3)
    a.movz(11, 0)
    a.label("_nm_cen_loop")
    a.cmp_imm(11, 8)
    a.b_cond("hs", "_nm_cen_div")
    a.add_imm(12, 24, NM_ORD)
    a.ldr_x_reg(12, 12, 11)
    a.lsl_imm(12, 12, 6)
    a.add_reg(12, 24, 12)
    a.ldp_q_off(4, 5, 12, 0)
    a.ldp_q_off(6, 7, 12, 32)
    a.fadd_2d(0, 0, 4); a.fadd_2d(1, 1, 5)
    a.fadd_2d(2, 2, 6); a.fadd_2d(3, 3, 7)
    a.add_imm(11, 11, 1)
    a.b("_nm_cen_loop")
    a.label("_nm_cen_div")
    a.ldr_q(4, 28, C_8)
    a.fdiv_2d(0, 0, 4); a.fdiv_2d(1, 1, 4)
    a.fdiv_2d(2, 2, 4); a.fdiv_2d(3, 3, 4)
    a.stp_q_off(0, 1, 24, NM_CEN + 0)
    a.stp_q_off(2, 3, 24, NM_CEN + 32)

    # Build xr, xe, xoc, xic in NM_TU (0, 64, 128, 192)
    a.lsl_imm(12, 10, 6)
    a.add_reg(12, 24, 12)              # simp[worst]
    a.ldr_q(20, 28, C_TWO)
    a.ldr_q(21, 28, C_EXP_C2)          # 0.5
    for qoff in (0, 16, 32, 48):
        a.ldr_q(0, 24, NM_CEN + qoff)  # cen
        a.ldr_q(1, 12, qoff)           # worst
        a.fsub_2d(2, 0, 1)             # diff = cen - worst
        a.fadd_2d(3, 0, 2); a.str_q(3, 24, NM_TU + 0 + qoff)           # xr  = cen + diff
        a.mov_v(4, 0); a.fmla_2d(4, 20, 2); a.str_q(4, 24, NM_TU + 64 + qoff)   # xe  = cen + 2*diff
        a.mov_v(5, 0); a.fmla_2d(5, 21, 2); a.str_q(5, 24, NM_TU + 128 + qoff)  # xoc = cen + 0.5*diff
        a.mov_v(6, 0); a.fmls_2d(6, 21, 2); a.str_q(6, 24, NM_TU + 192 + qoff)  # xic = cen - 0.5*diff

    # Convert all 4 trial points to theta & evaluate simultaneously in ONE 4pt NEON call!
    for k in range(4):
        a.add_imm(0, 24, NM_TU + k * 64)
        a.add_imm(1, 24, NM_TTH + k * 64)
        a.bl("_u_to_theta")
    a.mov_reg(0, 19); a.mov_reg(1, 20); a.mov_reg(2, 21)
    a.add_imm(3, 24, NM_TTH)
    a.add_imm(4, 24, NM_LL4)
    a.bl("_ss_kalman_ll_4pt")

    # Reload best, sec_worst, worst indices & fvals
    a.ldr_x(8, 24, NM_ORD + 0)
    a.ldr_x(9, 24, NM_ORD + 56)
    a.ldr_x(10, 24, NM_ORD + 64)
    a.add_imm(13, 24, NM_FVAL)
    a.ldr_d_reg(0, 13, 8)              # d0 = f_best
    a.ldr_d_reg(1, 13, 9)              # d1 = f_sec_worst
    a.ldr_d_reg(2, 13, 10)             # d2 = f_worst
    a.ldr_d(3, 24, NM_LL4 + 0)         # d3 = fr
    a.ldr_d(4, 24, NM_LL4 + 8)         # d4 = fe
    a.ldr_d(5, 24, NM_LL4 + 16)        # d5 = foc
    a.ldr_d(6, 24, NM_LL4 + 24)        # d6 = fic

    a.lsl_imm(14, 10, 6)
    a.add_reg(14, 24, 14)              # x14 = &simp[worst]

    # if (fr > f_best)
    a.fcmp_d(3, 0)
    a.b_cond("le", "_nm_chk_sec")
    a.fcmp_d(4, 3)
    a.b_cond("le", "_nm_accept_xr")
    # accept xe
    a.add_imm(15, 24, NM_TU + 64)
    a.fmov_d(7, 4)
    a.b("_nm_copy_to_worst")

    a.label("_nm_chk_sec")
    a.fcmp_d(3, 1)
    a.b_cond("ge", "_nm_accept_xr")

    # Contraction
    a.fcmp_d(3, 2)
    a.b_cond("le", "_nm_inside")
    a.fcmp_d(5, 3)
    a.b_cond("lt", "_nm_shrink")
    a.add_imm(15, 24, NM_TU + 128)
    a.fmov_d(7, 5)
    a.b("_nm_copy_to_worst")

    a.label("_nm_inside")
    a.fcmp_d(6, 2)
    a.b_cond("le", "_nm_shrink")
    a.add_imm(15, 24, NM_TU + 192)
    a.fmov_d(7, 6)
    a.b("_nm_copy_to_worst")

    a.label("_nm_accept_xr")
    a.add_imm(15, 24, NM_TU + 0)
    a.fmov_d(7, 3)

    a.label("_nm_copy_to_worst")
    a.ldp_q_off(0, 1, 15, 0); a.stp_q_off(0, 1, 14, 0)
    a.ldp_q_off(2, 3, 15, 32); a.stp_q_off(2, 3, 14, 32)
    a.str_d_reg(7, 13, 10)
    a.b("_nm_next")

    # Shrink: simp[ord[1..8]] = best + 0.5*(simp - best), evaluated in 2 x 4pt NEON calls!
    a.label("_nm_shrink")
    a.lsl_imm(15, 8, 6)
    a.add_reg(15, 24, 15)              # &simp[best]
    a.ldr_q(20, 28, C_EXP_C2)          # 0.5
    for bidx in (0, 1):
        for k in range(4):
            a.ldr_x(11, 24, NM_ORD + (1 + bidx * 4 + k) * 8)
            a.lsl_imm(12, 11, 6); a.add_reg(12, 24, 12)
            for qoff in (0, 16, 32, 48):
                a.ldr_q(0, 15, qoff)
                a.ldr_q(1, 12, qoff)
                a.fsub_2d(1, 1, 0)
                a.fmla_2d(0, 20, 1)
                a.str_q(0, 12, qoff)
            a.mov_reg(0, 12)
            a.add_imm(1, 24, NM_TTH + k * 64)
            a.bl("_u_to_theta")
        a.mov_reg(0, 19); a.mov_reg(1, 20); a.mov_reg(2, 21)
        a.add_imm(3, 24, NM_TTH)
        a.add_imm(4, 24, NM_LL4)
        a.bl("_ss_kalman_ll_4pt")
        a.add_imm(13, 24, NM_FVAL)
        for k in range(4):
            a.ldr_x(11, 24, NM_ORD + (1 + bidx * 4 + k) * 8)
            a.ldr_d(0, 24, NM_LL4 + k * 8)
            a.str_d_reg(0, 13, 11)

    a.label("_nm_next")
    a.add_imm(25, 25, 1)
    a.b("_nm_iter")

    a.label("_nm_done")
    # Pick best among 0..8
    a.movz(8, 0)
    a.ldr_d(0, 24, NM_FVAL)
    for i in range(1, 9):
        a.ldr_d(1, 24, NM_FVAL + i * 8)
        a.fcmp_d(1, 0)
        a.b_cond("le", f"_nm_pick_{i}")
        a.fmov_d(0, 1)
        a.movz(8, i)
        a.label(f"_nm_pick_{i}")
    a.str_d(0, 24, NM_LL4)             # preserve best_ll across _u_to_theta
    a.lsl_imm(0, 8, 6); a.add_reg(0, 24, 0)
    a.mov_reg(1, 23)
    a.bl("_u_to_theta")
    a.ldr_d(0, 24, NM_LL4)             # return best_ll in d0

    a.add_imm(SP, SP, 1440)
    a.ldp_x_off(25, 26, SP, 64)
    a.ldp_x_off(23, 24, SP, 48)
    a.ldp_x_off(21, 22, SP, 32)
    a.ldp_x_off(19, 20, SP, 16)
    a.ldp_x_post(29, 30, SP, 80)
    a.ret()

    # =========================================================================
    # Helper: _write_all(x0=fd, x1=buf, x2=len) -> x0 = 0 on ok, -1 on err
    # =========================================================================
    a.label("_write_all")
    a.mov_reg(9, 0); a.mov_reg(10, 1); a.mov_reg(11, 2)
    a.label("_wa_loop")
    a.cbz(11, "_wa_ok")
    a.mov_reg(0, 9); a.mov_reg(1, 10); a.mov_reg(2, 11)
    a.movz(16, SYS_WRITE); a.svc(0x80)
    a.b_cond("cs", "_wa_err")
    a.cbz(0, "_wa_err")
    a.add_reg(10, 10, 0)
    a.sub_reg(11, 11, 0)
    a.b("_wa_loop")
    a.label("_wa_ok")
    a.movz(0, 0); a.ret()
    a.label("_wa_err")
    a.mov_imm64(0, -1); a.ret()

    # =========================================================================
    # Helper: _check_finite(x0=ptr, x1=n_doubles) -> x0=0 ok, x0=1 non-finite
    # Uses IEEE-754 exponent mask 0x7FF0000000000000
    # =========================================================================
    a.label("_check_finite")
    a.mov_imm64(2, 0x7FF0000000000000)
    a.label("_cf_loop")
    a.cbz(1, "_cf_ok")
    a.ldr_x(3, 0, 0)
    a.add_imm(0, 0, 8)
    a.and_reg(3, 3, 2)
    a.cmp_reg(3, 2)
    a.b_cond("eq", "_cf_bad")
    a.sub_imm(1, 1, 1)
    a.b("_cf_loop")
    a.label("_cf_ok")
    a.movz(0, 0); a.ret()
    a.label("_cf_bad")
    a.movz(0, 1); a.ret()

    # =========================================================================
    # MAIN ENTRY: _start(x0=argc, x1=argv)
    # Local state frame at x27 (SP, 1024 bytes) holds all pointers & scalars!
    # x28 = &__const (global read-only constant pool base)
    # =========================================================================
    S_STAT_IN   = 0    # 144B
    S_STAT_OUT  = 160  # 144B
    S_IN_FD     = 320
    S_OUT_FD    = 328
    S_IN_SIZE   = 336
    S_IN_BUF    = 344
    S_OUT_BUF   = 352
    S_OUT_TOTAL = 360
    S_WORK_BUF  = 368
    S_N_OBS     = 376
    S_N_ASSETS  = 384
    S_N_BOOT    = 392
    S_BLOCK_LEN = 400
    S_N_SS_OBS  = 408
    S_N_GRID    = 416
    S_N_STARTS  = 424
    S_LAMBDA    = 432
    S_RNG       = 440
    S_T0        = 448
    S_T1        = 456
    S_LOG_F     = 464
    S_LOG_S     = 472
    S_DS_WRAP   = 480
    S_DF_WRAP   = 488
    S_R_UNH     = 496
    S_R_OLS     = 504
    S_R_EWMA    = 512
    S_SORT_SC   = 520
    S_BOOT_B    = 528
    S_BOOT_H    = 536
    S_Y_MAT     = 544
    S_B_STARTS  = 552
    S_CH_OUT    = 560
    S_SS_SUM    = 568
    S_SS_GLL    = 576
    S_CHI_FILT  = 584
    S_XI_FILT   = 592
    S_EWMA_P    = 600
    S_FUT_P     = 608
    S_SPOT_P    = 616
    S_SS_MATS   = 624
    S_SS_FUT    = 632
    S_SS_GRID   = 640
    S_N_OUT_D   = 648
    # Per-asset / per-horizon scratch slots (656..960)
    S_ECM_ALP   = 656
    S_ECM_GAM   = 664
    S_ALP_TR    = 672
    S_GAM_TR    = 680
    S_BETA_OLS  = 688
    S_HE_OLS_IS = 696
    S_BETA_OTR  = 704
    S_BETA_ECM  = 712
    S_ECM_DEL   = 720
    S_HE_ECM_IS = 728
    S_BETA_ETR  = 736
    S_RISK6_U   = 744  # 48B
    S_RISK6_E   = 792  # 48B
    S_RISK6_O   = 840  # 48B
    S_TOP_IDX   = 888  # 16*8 = 128B (888..1016)
    S_BEST_TH   = 1024 # 64B (1024..1088)
    S_CAND_TH   = 1088 # 64B (1088..1152)
    S_RMSE_LOG  = 1152 # 32B
    S_RMSE_USD  = 1184 # 32B
    S_EXTRA_B   = 1216 # 16B
    S_LL_BEST   = 1232
    S_LL_GBEST  = 1240
    S_MS_ALL    = 1248
    S_MF_ALL    = 1256
    S_VSS_ALL   = 1264
    S_MTR_S     = 1272
    S_MTR_F     = 1280
    S_N_RET     = 1288
    S_SPLIT     = 1296
    S_N_OOS     = 1304
    S_H_VAL     = 1312
    S_ASSET_A   = 1320
    S_HI_IDX    = 1328
    S_REC_PTR   = 1336
    S_FLAGS     = 1344
    S_SEG_IDS   = 1352
    S_ORIG_I    = 1360
    S_WARM_IDX  = 1368
    S_OOS_START = 1376
    S_OOS_DAY   = 1384
    S_N_TRAIN   = 1392
    S_RST_SCALE = 1400
    S_PREV_LL   = 1408
    S_FRAME_SZ  = 1536

    a.label("_start")
    a.adr(28, "_const_pool")           # x28 = &__const globally!
    a.sub_imm(SP, SP, S_FRAME_SZ)
    a.mov_sp(27, SP)

    # 1. Check argc == 3
    a.cmp_imm(0, 3)
    a.b_cond("eq", "_argc_ok")
    a.movz(0, EXIT_BAD_ARGC); a.b("_exit_code")
    a.label("_argc_ok")
    a.ldr_x(19, 1, 8)                  # x19 = argv[1] (in_path)
    a.ldr_x(20, 1, 16)                 # x20 = argv[2] (out_path)

    # 2. open(in_path, O_RDONLY | O_NONBLOCK, 0) so FIFOs never block before fstat
    a.mov_reg(0, 19); a.movz(1, O_RDONLY_NB); a.movz(2, 0)
    a.movz(16, SYS_OPEN); a.svc(0x80)
    a.b_cond("cc", "_open_in_ok")
    a.movz(0, EXIT_OPEN_IN); a.b("_exit_code")
    a.label("_open_in_ok")
    a.str_x(0, 27, S_IN_FD)

    # 3. fstat64(in_fd, &st_in)
    a.add_imm(1, 27, S_STAT_IN)
    a.movz(16, SYS_FSTAT64); a.svc(0x80)
    a.b_cond("cc", "_stat_in_ok")
    a.movz(0, EXIT_STAT_IN); a.b("_exit_code")
    a.label("_stat_in_ok")

    # Verify S_ISREG: (st_mode & 0170000) == 0100000
    a.ldrh(0, 27, S_STAT_IN + STAT_ST_MODE)
    a.mov_imm64(1, 0o170000)
    a.and_reg(0, 0, 1)
    a.mov_imm64(1, 0o100000)
    a.cmp_reg(0, 1)
    a.b_cond("eq", "_in_isreg")
    a.movz(0, EXIT_STAT_IN); a.b("_exit_code")
    a.label("_in_isreg")

    # Verify 64 <= st_size <= 64MB
    a.ldr_x(0, 27, S_STAT_IN + STAT_ST_SIZE)
    a.cmp_imm(0, 64)
    a.b_cond("lt", "_bad_in_stat")
    a.mov_imm64(1, 64 * 1024 * 1024)
    a.cmp_reg(0, 1)
    a.b_cond("le", "_in_size_ok")
    a.label("_bad_in_stat")
    a.movz(0, EXIT_STAT_IN); a.b("_exit_code")
    a.label("_in_size_ok")
    a.str_x(0, 27, S_IN_SIZE)

    # 4. TOCTOU-free aliasing guard: open(out_path, O_WRONLY|O_CREAT|O_NONBLOCK, 0644) NO O_TRUNC!
    a.mov_reg(0, 20); a.movz(1, O_WRONLY_CREAT_NB); a.movz(2, 0o644)
    a.movz(16, SYS_OPEN); a.svc(0x80)
    a.b_cond("cc", "_open_out_ok")
    a.movz(0, EXIT_OPEN_OUT); a.b("_exit_code")
    a.label("_open_out_ok")
    a.str_x(0, 27, S_OUT_FD)

    a.add_imm(1, 27, S_STAT_OUT)
    a.movz(16, SYS_FSTAT64); a.svc(0x80)
    a.b_cond("cc", "_stat_out_ok")
    a.movz(0, EXIT_OPEN_OUT); a.b("_exit_code")
    a.label("_stat_out_ok")

    # Compare (st_dev, st_ino)
    a.ldr_w(0, 27, S_STAT_IN + STAT_ST_DEV)
    a.ldr_w(1, 27, S_STAT_OUT + STAT_ST_DEV)
    a.cmp_reg(0, 1)
    a.b_cond("ne", "_no_alias")
    a.ldr_x(0, 27, S_STAT_IN + STAT_ST_INO)
    a.ldr_x(1, 27, S_STAT_OUT + STAT_ST_INO)
    a.cmp_reg(0, 1)
    a.b_cond("ne", "_no_alias")
    # Aliasing detected BEFORE any ftruncate! Close and exit(EXIT_ALIAS)
    a.ldr_x(0, 27, S_OUT_FD); a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.ldr_x(0, 27, S_IN_FD);  a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.movz(0, EXIT_ALIAS); a.b("_exit_code")
    a.label("_no_alias")

    # 5. Private MAP_PRIVATE|MAP_ANON copy of input file via read() loop
    a.ldr_x(1, 27, S_IN_SIZE)
    a.add_imm(1, 1, 4095)
    a.mov_imm64(2, ~4095)
    a.and_reg(1, 1, 2)                 # page-aligned size
    a.movz(0, 0); a.movz(2, PROT_RW); a.movz(3, MAP_PRIV_ANON)
    a.mov_imm64(4, -1); a.movz(5, 0)
    a.movz(16, SYS_MMAP); a.svc(0x80)
    a.b_cond("cc", "_mmap_in_ok")
    a.movz(0, EXIT_IO_READ); a.b("_exit_code")
    a.label("_mmap_in_ok")
    a.str_x(0, 27, S_IN_BUF)

    # read() loop until exact S_IN_SIZE bytes
    a.mov_reg(19, 0)                   # cur_ptr
    a.ldr_x(20, 27, S_IN_SIZE)         # rem
    a.label("_read_loop")
    a.cbz(20, "_read_check_eof")
    a.ldr_x(0, 27, S_IN_FD); a.mov_reg(1, 19); a.mov_reg(2, 20)
    a.movz(16, SYS_READ); a.svc(0x80)
    a.b_cond("cs", "_read_err")
    a.cbz(0, "_read_err")
    a.add_reg(19, 19, 0)
    a.sub_reg(20, 20, 0)
    a.b("_read_loop")
    a.label("_read_check_eof")
    a.ldr_x(0, 27, S_IN_FD); a.add_imm(1, 27, S_EXTRA_B); a.movz(2, 1)
    a.movz(16, SYS_READ); a.svc(0x80)
    a.b_cond("cs", "_read_err")
    a.cbnz(0, "_read_err")
    a.ldr_x(0, 27, S_IN_FD); a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.b("_hdr_check")
    a.label("_read_err")
    a.movz(0, EXIT_IO_READ); a.b("_exit_code")

    # 6. Canonical Header Validation on private buffer (strict order: 20 -> 21 -> 22 -> 23)
    a.label("_hdr_check")
    a.ldr_x(19, 27, S_IN_BUF)
    a.ldr_w(0, 19, 0)                  # magic
    a.mov_imm64(1, IN_MAGIC)
    a.cmp_reg(0, 1); a.b_cond("ne", "_bad_hdr")
    a.ldr_w(0, 19, 4)                  # version == 1
    a.cmp_imm(0, 1); a.b_cond("ne", "_bad_hdr")
    a.ldr_w(21, 19, 12)                # flags
    a.str_x(21, 27, S_FLAGS)
    a.ldr_w(20, 19, 8)                 # mode
    a.cmp_imm(20, 2); a.b_cond("eq", "_mode_probe_hdr")
    a.cmp_imm(20, 1); a.b_cond("eq", "_mode_comp_hdr")
    a.label("_bad_hdr")
    a.movz(0, EXIT_BAD_HEADER); a.b("_exit_code")

    a.label("_mode_probe_hdr")
    a.cbnz(21, "_bad_hdr")             # Mode 2 requires flags == 0
    a.b("_mode_probe")

    a.label("_mode_comp_hdr")
    a.cmp_imm(21, 1); a.b_cond("hi", "_bad_hdr")   # Mode 1 allows flags in {0, 1}
    a.b("_mode_comp")

    # =========================================================================
    # MODE 2: DIRECT TRANSCENDENTAL MATH PROBE (_ln_2d & _exp_2d)
    # =========================================================================
    a.label("_mode_probe")
    # 1) Dims & exact file size -> 21
    a.ldr_w(0, 19, 16)                 # n_obs
    a.cmp_imm(0, 1); a.b_cond("lo", "_bad_dims")
    a.mov_imm64(1, 65536)
    a.cmp_reg(0, 1); a.b_cond("hi", "_bad_dims")
    for off in (20, 24, 28, 32, 36, 40, 44):
        a.ldr_w(1, 19, off); a.cbnz(1, "_bad_dims")
    a.ldr_x(1, 19, 56); a.cbnz(1, "_bad_dims")
    a.str_x(0, 27, S_N_OBS)
    a.lsl_imm(1, 0, 4); a.add_imm(1, 1, 64)
    a.ldr_x(2, 27, S_IN_SIZE)
    a.cmp_reg(1, 2); a.b_cond("ne", "_bad_dims")

    # 2) Input finiteness check FIRST: offset 48 + all 2*n_obs doubles -> 22
    a.add_imm(0, 19, 48); a.movz(1, 1); a.bl("_check_finite")
    a.cbnz(0, "_bad_nonfin_in")
    a.add_imm(0, 19, 64)
    a.ldr_x(1, 27, S_N_OBS); a.lsl_imm(1, 1, 1)
    a.bl("_check_finite")
    a.cbnz(0, "_bad_nonfin_in")

    # 3) Domain checks AFTER finiteness: offset 48 must be 0, ln_in > 0, exp_in in [-745.1332.., 709.7827..] -> 23
    a.ldr_x(0, 19, 48); a.cbnz(0, "_bad_domain")
    a.ldr_x(1, 27, S_N_OBS)
    a.add_imm(2, 19, 64)               # ln_in
    a.add_reg(3, 2, 1, lsl=3)          # exp_in
    a.ldr_d(4, 28, C_EXP_MIN)
    a.ldr_d(5, 28, C_EXP_MAX)
    a.movz(6, 0)
    a.label("_mp_dom_loop")
    a.cmp_reg(6, 1); a.b_cond("hs", "_mp_dom_ok")
    a.ldr_d_reg(0, 2, 6)
    a.fcmp_d_zero(0); a.b_cond("le", "_bad_domain")
    a.ldr_d_reg(0, 3, 6)
    a.fcmp_d(0, 4); a.b_cond("lt", "_bad_domain")
    a.fcmp_d(0, 5); a.b_cond("gt", "_bad_domain")
    a.add_imm(6, 6, 1); a.b("_mp_dom_loop")
    a.label("_mp_dom_ok")

    # Allocate output buffer (64 + 16*n_obs) and page pre-touch (matched with C)
    a.ldr_x(0, 27, S_N_OBS); a.lsl_imm(0, 0, 4); a.add_imm(0, 0, 64)
    a.str_x(0, 27, S_OUT_TOTAL)
    a.add_imm(1, 0, 4095); a.mov_imm64(2, ~4095); a.and_reg(1, 1, 2)
    a.mov_reg(21, 1)
    a.movz(0, 0); a.movz(2, PROT_RW); a.movz(3, MAP_PRIV_ANON)
    a.mov_imm64(4, -1); a.movz(5, 0)
    a.movz(16, SYS_MMAP); a.svc(0x80)
    a.b_cond("cs", "_write_err")
    a.str_x(0, 27, S_OUT_BUF)
    a.mov_reg(2, 0); a.mov_reg(3, 21)
    a.label("_mp_touch")
    a.cbz(3, "_mp_touch_done")
    a.str_x(XZR, 2, 0); a.add_imm(2, 2, 1, sh12=1); a.sub_imm(3, 3, 1, sh12=1)
    a.b("_mp_touch")
    a.label("_mp_touch_done")

    # Timed Mode 2 compute
    a.isb(); a.mrs_cntvct(0); a.str_x(0, 27, S_T0)

    a.ldr_x(21, 27, S_N_OBS)
    a.add_imm(22, 19, 64)              # ln_in
    a.add_reg(23, 22, 21, lsl=3)       # exp_in
    a.ldr_x(24, 27, S_OUT_BUF); a.add_imm(24, 24, 64)  # ln_out
    a.add_reg(25, 24, 21, lsl=3)       # exp_out
    a.movz(26, 0)
    a.label("_mp_vec_loop")
    a.add_imm(8, 26, 2)
    a.cmp_reg(8, 21); a.b_cond("hi", "_mp_tail")
    a.lsl_imm(9, 26, 3)
    a.add_reg(10, 22, 9); a.ldr_q(0, 10, 0); a.bl("_ln_2d")
    a.add_reg(10, 24, 9); a.str_q(0, 10, 0)
    a.add_reg(10, 23, 9); a.ldr_q(0, 10, 0); a.bl("_exp_2d")
    a.add_reg(10, 25, 9); a.str_q(0, 10, 0)
    a.mov_reg(26, 8); a.b("_mp_vec_loop")
    a.label("_mp_tail")
    a.cmp_reg(26, 21); a.b_cond("hs", "_mp_done")
    a.ldr_d_reg(0, 22, 26); a.bl("_ln_d");  a.str_d_reg(0, 24, 26)
    a.ldr_d_reg(0, 23, 26); a.bl("_exp_d"); a.str_d_reg(0, 25, 26)
    a.label("_mp_done")

    a.isb(); a.mrs_cntvct(0); a.str_x(0, 27, S_T1)

    # Post-compute output finiteness guard
    a.ldr_x(0, 27, S_OUT_BUF); a.add_imm(0, 0, 64)
    a.ldr_x(1, 27, S_N_OBS); a.lsl_imm(1, 1, 1)
    a.bl("_check_finite")
    a.cbnz(0, "_bad_nonfin_out")

    # Fill OutHeader for Mode 2
    a.ldr_x(24, 27, S_OUT_BUF)
    a.mov_imm64(0, OUT_MAGIC); a.str_w(0, 24, 0)
    a.movz(0, 1); a.str_w(0, 24, 4)
    a.movz(0, 2); a.str_w(0, 24, 8)
    a.str_w(XZR, 24, 12)
    a.ldr_x(0, 27, S_T1); a.ldr_x(1, 27, S_T0); a.sub_reg(0, 0, 1); a.str_x(0, 24, 16)
    a.mrs_cntfrq(0); a.str_x(0, 24, 24)
    a.ldr_x(0, 27, S_N_OBS); a.str_w(0, 24, 32)
    a.lsl_imm(0, 0, 4); a.str_x(0, 24, 48)
    a.b("_write_and_exit")

    # =========================================================================
    # MODE 1: FULL CROSS-HEDGING + BLOCK BOOTSTRAP + SCHWARTZ-SMITH KALMAN MLE
    # =========================================================================
    a.label("_mode_comp")
    # Load & validate dimensions
    a.ldr_w(0, 19, 16); a.cmp_imm(0, 300); a.b_cond("lo", "_bad_dims")
    a.mov_imm64(1, 16384); a.cmp_reg(0, 1); a.b_cond("hi", "_bad_dims")
    a.str_x(0, 27, S_N_OBS)

    a.ldr_w(0, 19, 20); a.cmp_imm(0, 1); a.b_cond("lo", "_bad_dims")
    a.cmp_imm(0, 8); a.b_cond("hi", "_bad_dims")
    a.str_x(0, 27, S_N_ASSETS)

    a.ldr_w(0, 19, 24); a.cmp_imm(0, 16); a.b_cond("lo", "_bad_dims")
    a.mov_imm64(1, 8192); a.cmp_reg(0, 1); a.b_cond("hi", "_bad_dims")
    a.movz(1, 7); a.tst_reg(0, 1); a.b_cond("ne", "_bad_dims")
    a.str_x(0, 27, S_N_BOOT)

    a.ldr_w(0, 19, 28); a.cmp_imm(0, 1); a.b_cond("lo", "_bad_dims")
    a.cmp_imm(0, 64); a.b_cond("hi", "_bad_dims")
    a.str_x(0, 27, S_BLOCK_LEN)

    a.ldr_w(0, 19, 32); a.cmp_imm(0, 64); a.b_cond("lo", "_bad_dims")
    a.mov_imm64(1, 16384); a.cmp_reg(0, 1); a.b_cond("hi", "_bad_dims")
    a.str_x(0, 27, S_N_SS_OBS)

    a.ldr_w(0, 19, 36); a.cmp_imm(0, 4); a.b_cond("ne", "_bad_dims")

    a.ldr_w(0, 19, 40); a.cmp_imm(0, 8); a.b_cond("lo", "_bad_dims")
    a.mov_imm64(1, 16384); a.cmp_reg(0, 1); a.b_cond("hi", "_bad_dims")
    a.movz(1, 7); a.tst_reg(0, 1); a.b_cond("ne", "_bad_dims")
    a.str_x(0, 27, S_N_GRID)

    a.ldr_w(0, 19, 44); a.cmp_imm(0, 1); a.b_cond("lo", "_bad_dims")
    a.cmp_imm(0, 16); a.b_cond("hi", "_bad_dims")
    a.ldr_x(1, 27, S_N_GRID); a.cmp_reg(0, 1); a.b_cond("hi", "_bad_dims")
    a.str_x(0, 27, S_N_STARTS)

    # 1) Verify exact payload size -> 21 (BEFORE finiteness/domain checks!)
    # n_in_d = n_obs*(1+n_assets) + 4 + n_ss_obs*4 + n_grid*8 + (flags==1 ? n_obs : 0)
    a.ldr_x(0, 27, S_N_ASSETS); a.add_imm(0, 0, 1)
    a.ldr_x(1, 27, S_N_OBS); a.mul(2, 0, 1)        # n_obs*(1+n_assets)
    a.add_imm(2, 2, 4)
    a.ldr_x(3, 27, S_N_SS_OBS); a.add_reg(2, 2, 3, lsl=2)  # + n_ss_obs*4 (n_prices!)
    a.mov_reg(21, 2)                               # x21 = n_prices
    a.ldr_x(4, 27, S_N_GRID); a.add_reg(2, 2, 4, lsl=3)    # + n_grid*8
    a.ldr_x(5, 27, S_FLAGS)
    a.cbz(5, "_m1_no_seg_sz")
    a.add_reg(2, 2, 1)                             # + n_obs for seg_ids
    a.label("_m1_no_seg_sz")
    a.mov_reg(22, 2)                               # x22 = n_in_d
    a.lsl_imm(3, 2, 3); a.add_imm(3, 3, 64)
    a.ldr_x(4, 27, S_IN_SIZE)
    a.cmp_reg(3, 4); a.b_cond("ne", "_bad_dims")

    # 2) Finiteness sweep FIRST (ewma_lambda + all payload doubles) -> 22
    a.add_imm(0, 19, 48); a.movz(1, 1); a.bl("_check_finite")
    a.cbnz(0, "_bad_nonfin_in")
    a.add_imm(0, 19, 64); a.mov_reg(1, 22); a.bl("_check_finite")
    a.cbnz(0, "_bad_nonfin_in")

    # 3) Domain checks AFTER finiteness -> 23
    a.ldr_d(0, 19, 48)
    a.ldr_d(1, 28, C_LAM_LO); a.fcmp_d(0, 1); a.b_cond("le", "_bad_domain")
    a.ldr_d(1, 28, C_LAM_HI); a.fcmp_d(0, 1); a.b_cond("ge", "_bad_domain")
    a.str_d(0, 27, S_LAMBDA)
    a.ldr_x(0, 19, 56); a.cbz(0, "_bad_domain")
    a.str_x(0, 27, S_RNG)

    # Check ALL prices & maturities > 0.0 (April 20, 2020 negative WTI fails closed here!)
    a.add_imm(0, 19, 64); a.mov_reg(1, 21)
    a.label("_chk_pos_loop")
    a.cbz(1, "_chk_pos_done")
    a.ldr_d(0, 0, 0); a.add_imm(0, 0, 8)
    a.fcmp_d_zero(0); a.b_cond("le", "_bad_domain")
    a.sub_imm(1, 1, 1); a.b("_chk_pos_loop")
    a.label("_chk_pos_done")

    # Set input payload pointers
    a.add_imm(8, 19, 64); a.str_x(8, 27, S_FUT_P)
    a.ldr_x(9, 27, S_N_OBS); a.add_reg(8, 8, 9, lsl=3); a.str_x(8, 27, S_SPOT_P)
    a.ldr_x(10, 27, S_N_ASSETS); a.mul(10, 10, 9); a.add_reg(8, 8, 10, lsl=3); a.str_x(8, 27, S_SS_MATS)
    a.add_imm(8, 8, 32); a.str_x(8, 27, S_SS_FUT)
    a.ldr_x(11, 27, S_N_SS_OBS); a.add_reg(8, 8, 11, lsl=5); a.str_x(8, 27, S_SS_GRID)
    a.ldr_x(12, 27, S_N_GRID); a.add_reg(8, 8, 12, lsl=6)
    a.ldr_x(13, 27, S_FLAGS); a.cmp_imm(13, 0)
    a.csel(8, 8, XZR, "ne")
    a.str_x(8, 27, S_SEG_IDS)

    # Check ss_grid_params domain: th[0]>0, th[1]>0, th[4]>0, th[7]>0, -0.999 < th[5] < 0.999
    a.ldr_x(0, 27, S_SS_GRID); a.ldr_x(1, 27, S_N_GRID)
    a.ldr_d(4, 28, C_RHO_LO); a.ldr_d(5, 28, C_RHO_HI)
    a.label("_chk_grid_loop")
    a.cbz(1, "_chk_grid_done")
    for off in (0, 8, 32, 56):
        a.ldr_d(0, 0, off); a.fcmp_d_zero(0); a.b_cond("le", "_bad_domain")
    a.ldr_d(0, 0, 40)
    a.fcmp_d(0, 4); a.b_cond("le", "_bad_domain")
    a.fcmp_d(0, 5); a.b_cond("ge", "_bad_domain")
    a.add_imm(0, 0, 64); a.sub_imm(1, 1, 1); a.b("_chk_grid_loop")
    a.label("_chk_grid_done")

    # If flags == 1, verify seg_ids is monotonically non-decreasing and nv21 >= 274
    a.ldr_x(8, 27, S_SEG_IDS); a.cbz(8, "_chk_seg_done")
    a.ldr_x(9, 27, S_N_OBS)
    a.movz(10, 1)
    a.label("_chk_seg_mono")
    a.cmp_reg(10, 9); a.b_cond("hs", "_chk_seg_nv21")
    a.ldr_d_reg(0, 8, 10)
    a.sub_imm(11, 10, 1); a.ldr_d_reg(1, 8, 11)
    a.fcmp_d(0, 1); a.b_cond("lt", "_bad_domain")
    a.add_imm(10, 10, 1); a.b("_chk_seg_mono")
    a.label("_chk_seg_nv21")
    a.sub_imm(11, 9, 21)               # n_obs - 21
    a.movz(10, 0); a.movz(12, 0)       # i = 0, nv21 = 0
    a.label("_chk_seg_cnt")
    a.cmp_reg(10, 11); a.b_cond("hs", "_chk_seg_cnt_end")
    a.add_imm(13, 10, 21)
    a.ldr_d_reg(0, 8, 10); a.ldr_d_reg(1, 8, 13)
    a.fcmp_d(0, 1); a.b_cond("ne", "_chk_seg_cnt_next")
    a.add_imm(12, 12, 1)
    a.label("_chk_seg_cnt_next")
    a.add_imm(10, 10, 1); a.b("_chk_seg_cnt")
    a.label("_chk_seg_cnt_end")
    a.cmp_imm(12, 274); a.b_cond("lo", "_bad_domain")
    a.label("_chk_seg_done")

    # Allocate output buffer & symmetric 4KB page pre-touch (matched with C)
    # n_out_d = n_assets*3*36 + 24 + n_grid + 2*n_ss_obs + n_assets*n_obs
    a.ldr_x(0, 27, S_N_ASSETS)
    a.movz(1, 3 * CH_REC_DOUBLES); a.mul(2, 0, 1)      # n_ch_out
    a.add_imm(2, 2, SS_SUM_DOUBLES)
    a.ldr_x(3, 27, S_N_GRID); a.add_reg(2, 2, 3)
    a.ldr_x(4, 27, S_N_SS_OBS); a.add_reg(2, 2, 4, lsl=1)
    a.ldr_x(5, 27, S_N_OBS); a.madd(2, 0, 5, 2)
    a.str_x(2, 27, S_N_OUT_D)
    a.lsl_imm(2, 2, 3); a.add_imm(2, 2, 64)
    a.str_x(2, 27, S_OUT_TOTAL)

    a.add_imm(1, 2, 4095); a.mov_imm64(3, ~4095); a.and_reg(1, 1, 3)
    a.mov_reg(21, 1)
    a.movz(0, 0); a.movz(2, PROT_RW); a.movz(3, MAP_PRIV_ANON)
    a.mov_imm64(4, -1); a.movz(5, 0)
    a.movz(16, SYS_MMAP); a.svc(0x80)
    a.b_cond("cs", "_write_err")
    a.str_x(0, 27, S_OUT_BUF)
    a.mov_reg(2, 0); a.mov_reg(3, 21)
    a.label("_touch_out")
    a.cbz(3, "_touch_out_done")
    a.str_x(XZR, 2, 0); a.add_imm(2, 2, 1, sh12=1); a.sub_imm(3, 3, 1, sh12=1)
    a.b("_touch_out")
    a.label("_touch_out_done")

    # Partition output pointers
    a.ldr_x(8, 27, S_OUT_BUF); a.add_imm(8, 8, 64); a.str_x(8, 27, S_CH_OUT)
    a.ldr_x(9, 27, S_N_ASSETS); a.movz(10, 3 * CH_REC_DOUBLES); a.mul(10, 9, 10)
    a.add_reg(8, 8, 10, lsl=3); a.str_x(8, 27, S_SS_SUM)
    a.add_imm(8, 8, SS_SUM_DOUBLES * 8); a.str_x(8, 27, S_SS_GLL)
    a.ldr_x(10, 27, S_N_GRID); a.add_reg(8, 8, 10, lsl=3); a.str_x(8, 27, S_CHI_FILT)
    a.ldr_x(10, 27, S_N_SS_OBS); a.add_reg(8, 8, 10, lsl=3); a.str_x(8, 27, S_XI_FILT)
    a.add_reg(8, 8, 10, lsl=3); a.str_x(8, 27, S_EWMA_P)

    # Exact scratch workspace allocation (identical to C, handles N=300, B=8192 safely!)
    # work_doubles = 5*n_obs + 2*(n_obs+128) + max(n_obs,n_boot) + 2*n_boot + 4*n_ss_obs
    # work_bytes   = work_doubles*8 + n_obs*8 + n_boot*max_blocks*4 + 4096
    a.ldr_x(0, 27, S_N_OBS); a.ldr_x(1, 27, S_BLOCK_LEN)
    a.add_reg(2, 0, 1); a.sub_imm(2, 2, 1); a.udiv(2, 2, 1)        # max_blocks
    a.ldr_x(3, 27, S_N_BOOT)
    a.mul(4, 3, 2); a.lsl_imm(4, 4, 2)                             # b_starts bytes
    a.movz(5, 8); a.mul(6, 0, 5); a.add_imm(6, 6, 256)             # 8*n_obs + 256 (5*n_obs + 2*(n_obs+128) + orig_i)
    a.cmp_reg(0, 3); a.csel(7, 0, 3, "hs")                         # sort_len = max(n_obs, n_boot)
    a.add_reg(6, 6, 7)
    a.add_reg(6, 6, 3, lsl=1)                                      # + 2*n_boot
    a.ldr_x(7, 27, S_N_SS_OBS); a.add_reg(6, 6, 7, lsl=2)          # + 4*n_ss_obs
    a.add_reg(4, 4, 6, lsl=3)                                      # * 8 bytes
    a.add_imm(4, 4, 1, sh12=1)                                     # + 4096
    a.add_imm(1, 4, 4095); a.mov_imm64(6, ~4095); a.and_reg(1, 1, 6)
    a.mov_reg(21, 1)                                               # map_work_sz
    a.movz(0, 0); a.movz(2, PROT_RW); a.movz(3, MAP_PRIV_ANON)
    a.mov_imm64(4, -1); a.movz(5, 0)
    a.movz(16, SYS_MMAP); a.svc(0x80)
    a.b_cond("cs", "_write_err")
    a.str_x(0, 27, S_WORK_BUF)
    # Pre-touch work buffer (one store per 4KB page!)
    a.mov_reg(2, 0); a.mov_reg(3, 21)
    a.label("_touch_work")
    a.cbz(3, "_touch_work_done")
    a.str_x(XZR, 2, 0); a.add_imm(2, 2, 1, sh12=1); a.sub_imm(3, 3, 1, sh12=1)
    a.b("_touch_work")
    a.label("_touch_work_done")

    # Partition work buffer
    a.ldr_x(8, 27, S_WORK_BUF)
    a.ldr_x(9, 27, S_N_OBS)
    a.str_x(8, 27, S_LOG_F);   a.add_reg(8, 8, 9, lsl=3)
    a.str_x(8, 27, S_LOG_S);   a.add_reg(8, 8, 9, lsl=3)
    a.add_imm(10, 9, 128)
    a.str_x(8, 27, S_DS_WRAP); a.add_reg(8, 8, 10, lsl=3)
    a.str_x(8, 27, S_DF_WRAP); a.add_reg(8, 8, 10, lsl=3)
    a.str_x(8, 27, S_R_UNH);   a.add_reg(8, 8, 9, lsl=3)
    a.str_x(8, 27, S_R_OLS);   a.add_reg(8, 8, 9, lsl=3)
    a.str_x(8, 27, S_R_EWMA);  a.add_reg(8, 8, 9, lsl=3)
    a.ldr_x(11, 27, S_N_BOOT)
    a.cmp_reg(9, 11); a.csel(10, 9, 11, "hs")
    a.str_x(8, 27, S_SORT_SC); a.add_reg(8, 8, 10, lsl=3)
    a.str_x(8, 27, S_BOOT_B);  a.add_reg(8, 8, 11, lsl=3)
    a.str_x(8, 27, S_BOOT_H);  a.add_reg(8, 8, 11, lsl=3)
    a.ldr_x(12, 27, S_N_SS_OBS)
    a.str_x(8, 27, S_Y_MAT);   a.add_reg(8, 8, 12, lsl=5)
    a.str_x(8, 27, S_ORIG_I);  a.add_reg(8, 8, 9, lsl=3)
    a.str_x(8, 27, S_B_STARTS)

    # ==================== START TIMED COMPUTE REGION ====================
    a.isb(); a.mrs_cntvct(0); a.str_x(0, 27, S_T0)

    # Step A: log_f = _ln_2d(fut_p)
    a.ldr_x(19, 27, S_FUT_P); a.ldr_x(20, 27, S_LOG_F); a.ldr_x(21, 27, S_N_OBS)
    a.movz(22, 0)
    a.label("_logf_vec")
    a.add_imm(8, 22, 2); a.cmp_reg(8, 21); a.b_cond("hi", "_logf_tail")
    a.lsl_imm(9, 22, 3)
    a.add_reg(10, 19, 9); a.ldr_q(0, 10, 0); a.bl("_ln_2d")
    a.add_reg(10, 20, 9); a.str_q(0, 10, 0)
    a.mov_reg(22, 8); a.b("_logf_vec")
    a.label("_logf_tail")
    a.cmp_reg(22, 21); a.b_cond("hs", "_logf_done")
    a.ldr_d_reg(0, 19, 22); a.bl("_ln_d"); a.str_d_reg(0, 20, 22)
    a.label("_logf_done")

    # Step B: Cross-hedging loop over asset a = 0 .. n_assets-1
    a.str_x(XZR, 27, S_ASSET_A)
    a.label("_ch_asset_loop")
    a.ldr_x(0, 27, S_ASSET_A); a.ldr_x(1, 27, S_N_ASSETS)
    a.cmp_reg(0, 1); a.b_cond("hs", "_ch_all_done")

    # log_s = _ln_2d(spot_p + a * n_obs)
    a.ldr_x(21, 27, S_N_OBS)
    a.mul(8, 0, 21); a.ldr_x(19, 27, S_SPOT_P); a.add_reg(19, 19, 8, lsl=3)
    a.ldr_x(20, 27, S_LOG_S)
    a.movz(22, 0)
    a.label("_logs_vec")
    a.add_imm(8, 22, 2); a.cmp_reg(8, 21); a.b_cond("hi", "_logs_tail")
    a.lsl_imm(9, 22, 3)
    a.add_reg(10, 19, 9); a.ldr_q(0, 10, 0); a.bl("_ln_2d")
    a.add_reg(10, 20, 9); a.str_q(0, 10, 0)
    a.mov_reg(22, 8); a.b("_logs_vec")
    a.label("_logs_tail")
    a.cmp_reg(22, 21); a.b_cond("hs", "_logs_done")
    a.ldr_d_reg(0, 19, 22); a.bl("_ln_d"); a.str_d_reg(0, 20, 22)
    a.label("_logs_done")

    # Full-sample cointegrating level regression s_t = alpha + gamma * f_t
    a.ldr_x(19, 27, S_LOG_F); a.ldr_x(20, 27, S_LOG_S); a.ldr_x(21, 27, S_N_OBS)
    for d in range(4):
        a.ldr_d(d, 28, C_ZERO)   # d0..d3 = full (f,s,ff,fs)
    a.movz(8, 0)
    a.label("_coint_loop")
    a.cmp_reg(8, 21); a.b_cond("hs", "_coint_done")
    a.ldr_d_reg(16, 19, 8); a.ldr_d_reg(17, 20, 8)
    a.fadd_d(0, 0, 16); a.fadd_d(1, 1, 17); a.fmadd_d(2, 16, 16, 2); a.fmadd_d(3, 16, 17, 3)
    a.add_imm(8, 8, 1); a.b("_coint_loop")
    a.label("_coint_done")
    a.ucvtf_d_x(18, 21)
    a.fdiv_d(16, 0, 18); a.fdiv_d(17, 1, 18)       # mf_all, ms_all
    a.fmul_d(19, 18, 16); a.fmsub_d(20, 19, 17, 3) # lfs - n*mf*ms
    a.fmsub_d(21, 19, 16, 2)                       # lff - n*mf*mf
    a.fdiv_d(20, 20, 21)                           # ecm_gamma
    a.fmsub_d(21, 20, 16, 17)                      # ecm_alpha
    a.str_d(21, 27, S_ECM_ALP); a.str_d(20, 27, S_ECM_GAM)

    # Horizon loop hi = 0, 1, 2 -> h = 1, 5, 21
    a.str_x(XZR, 27, S_HI_IDX)
    a.label("_ch_h_loop")
    a.ldr_x(0, 27, S_HI_IDX); a.cmp_imm(0, 3); a.b_cond("hs", "_ch_asset_next")
    # Map hi -> h: 0->1, 1->5, 2->21
    a.movz(1, 1)
    a.cmp_imm(0, 1); a.movz(2, 5); a.csel(1, 2, 1, "eq")
    a.cmp_imm(0, 2); a.movz(2, 21); a.csel(1, 2, 1, "eq")
    a.str_x(1, 27, S_H_VAL)

    a.ldr_x(7, 27, S_ASSET_A); a.movz(8, 3); a.madd(7, 7, 8, 0)
    a.movz(8, CH_REC_DOUBLES * 8); a.mul(7, 7, 8)
    a.ldr_x(8, 27, S_CH_OUT); a.add_reg(7, 8, 7); a.str_x(7, 27, S_REC_PTR)

    # Compact valid non-gap returns into ds_wrap, df_wrap, orig_i
    a.ldr_x(19, 27, S_LOG_S); a.ldr_x(20, 27, S_LOG_F)
    a.ldr_x(21, 27, S_DS_WRAP); a.ldr_x(22, 27, S_DF_WRAP)
    a.ldr_x(23, 27, S_ORIG_I); a.ldr_x(24, 27, S_H_VAL)
    a.ldr_x(25, 27, S_N_OBS); a.sub_reg(25, 25, 24)    # x25 = n_raw = n_obs - h
    a.ldr_x(26, 27, S_SEG_IDS)                         # 0 if flags==0 else seg_ids ptr
    a.movz(8, 0)                                       # i = 0
    a.movz(9, 0)                                       # n_ret = 0
    a.label("_ret_loop")
    a.cmp_reg(8, 25); a.b_cond("hs", "_ret_compact_done")
    a.add_reg(10, 8, 24)                               # i + h
    a.cbz(26, "_ret_take")
    a.ldr_d_reg(0, 26, 8); a.ldr_d_reg(1, 26, 10)
    a.fcmp_d(0, 1); a.b_cond("ne", "_ret_skip")
    a.label("_ret_take")
    a.ldr_d_reg(0, 19, 10); a.ldr_d_reg(1, 19, 8); a.fsub_d(0, 0, 1); a.str_d_reg(0, 21, 9)
    a.ldr_d_reg(0, 20, 10); a.ldr_d_reg(1, 20, 8); a.fsub_d(0, 0, 1); a.str_d_reg(0, 22, 9)
    a.str_x_reg(8, 23, 9)                              # orig_i[n_ret] = i
    a.add_imm(9, 9, 1)
    a.label("_ret_skip")
    a.add_imm(8, 8, 1); a.b("_ret_loop")

    a.label("_ret_compact_done")
    a.str_x(9, 27, S_N_RET)
    # Circular wrap tail (block_len <= 64 < n_ret)
    a.ldr_x(25, 27, S_BLOCK_LEN); a.movz(8, 0)
    a.label("_ret_wrap_loop")
    a.cmp_reg(8, 25); a.b_cond("hs", "_ret_done")
    a.add_reg(10, 9, 8)
    a.ldr_d_reg(0, 21, 8); a.str_d_reg(0, 21, 10)
    a.ldr_d_reg(0, 22, 8); a.str_d_reg(0, 22, 10)
    a.add_imm(8, 8, 1); a.b("_ret_wrap_loop")
    a.label("_ret_done")

    # Compute strict causal warm_idx, split, oos_start, n_oos, oos_init_day, n_train
    # x9 = n_ret, x23 = orig_i, x24 = h
    a.ldr_x(11, 23, 251 * 8); a.add_reg(11, 11, 24)    # min_init_day = orig_i[251] + h
    a.movz(12, 252)                                    # warm_idx = 252
    a.label("_warm_idx_loop")
    a.cmp_reg(12, 9); a.b_cond("hs", "_warm_idx_done")
    a.ldr_x_reg(13, 23, 12)
    a.cmp_reg(13, 11); a.b_cond("hs", "_warm_idx_done")
    a.add_imm(12, 12, 1); a.b("_warm_idx_loop")
    a.label("_warm_idx_done")
    a.str_x(12, 27, S_WARM_IDX)

    a.movz(13, 6); a.mul(13, 9, 13); a.movz(14, 10); a.udiv(13, 13, 14)  # split
    a.str_x(13, 27, S_SPLIT)
    a.cmp_reg(13, 12); a.csel(14, 13, 12, "hi")        # oos_start = max(split, warm_idx)
    a.str_x(14, 27, S_OOS_START)
    a.sub_reg(15, 9, 14); a.str_x(15, 27, S_N_OOS)     # n_oos = n_ret - oos_start
    a.ldr_x_reg(15, 23, 14); a.str_x(15, 27, S_OOS_DAY)  # oos_init_day = orig_i[oos_start]

    # n_train: count j < oos_start with orig_i[j] + h <= oos_init_day (ZERO overlap!)
    a.movz(8, 0)
    a.label("_ntrain_loop")
    a.cmp_reg(8, 14); a.b_cond("hs", "_ntrain_done")
    a.ldr_x_reg(10, 23, 8); a.add_reg(10, 10, 24)
    a.cmp_reg(10, 15); a.b_cond("hi", "_ntrain_done")
    a.add_imm(8, 8, 1); a.b("_ntrain_loop")
    a.label("_ntrain_done")
    a.str_x(8, 27, S_N_TRAIN)

    # Training cointegrating level regression strictly on t = 0 .. oos_init_day - 1
    a.ldr_x(19, 27, S_LOG_F); a.ldr_x(20, 27, S_LOG_S)
    a.ldr_x(15, 27, S_OOS_DAY)
    for d in range(4):
        a.ldr_d(d, 28, C_ZERO)
    a.movz(8, 0)
    a.label("_coint_tr_loop")
    a.cmp_reg(8, 15); a.b_cond("hs", "_coint_tr_done")
    a.ldr_d_reg(16, 19, 8); a.ldr_d_reg(17, 20, 8)
    a.fadd_d(0, 0, 16); a.fadd_d(1, 1, 17); a.fmadd_d(2, 16, 16, 2); a.fmadd_d(3, 16, 17, 3)
    a.add_imm(8, 8, 1); a.b("_coint_tr_loop")
    a.label("_coint_tr_done")
    a.ucvtf_d_x(18, 15)
    a.fdiv_d(16, 0, 18); a.fdiv_d(17, 1, 18)
    a.fmul_d(19, 18, 16); a.fmsub_d(20, 19, 17, 3)
    a.fmsub_d(21, 19, 16, 2)
    a.fdiv_d(20, 20, 21)                           # gam_tr
    a.fmsub_d(21, 20, 16, 17)                      # alp_tr
    a.str_d(21, 27, S_ALP_TR); a.str_d(20, 27, S_GAM_TR)

    # 1. OLS full & non-overlapping train (x21=ds_wrap, x22=df_wrap, x23=n_ret, x24=n_train)
    a.ldr_x(21, 27, S_DS_WRAP); a.ldr_x(22, 27, S_DF_WRAP)
    a.ldr_x(23, 27, S_N_RET);   a.ldr_x(24, 27, S_N_TRAIN)
    for d in (0, 1, 2, 3, 4, 5, 6, 7, 16):
        a.ldr_d(d, 28, C_ZERO)  # d0..4=full(s,f,ss,ff,sf), d5..7,16=train(s,f,ff,sf)
    a.movz(8, 0)
    a.label("_ols_loop")
    a.cmp_reg(8, 23); a.b_cond("hs", "_ols_done")
    a.ldr_d_reg(17, 21, 8); a.ldr_d_reg(18, 22, 8)
    a.fadd_d(0, 0, 17); a.fadd_d(1, 1, 18)
    a.fmadd_d(2, 17, 17, 2); a.fmadd_d(3, 18, 18, 3); a.fmadd_d(4, 17, 18, 4)
    a.cmp_reg(8, 24); a.b_cond("hs", "_ols_next")
    a.fadd_d(5, 5, 17); a.fadd_d(6, 6, 18)
    a.fmadd_d(7, 18, 18, 7); a.fmadd_d(16, 17, 18, 16)
    a.label("_ols_next")
    a.add_imm(8, 8, 1); a.b("_ols_loop")
    a.label("_ols_done")

    a.ucvtf_d_x(19, 23)
    a.fdiv_d(0, 0, 19); a.fdiv_d(1, 1, 19)         # ms, mf
    a.str_d(0, 27, S_MS_ALL); a.str_d(1, 27, S_MF_ALL)
    a.fdiv_d(2, 2, 19); a.fmsub_d(2, 0, 0, 2)      # vss
    a.fdiv_d(3, 3, 19); a.fmsub_d(3, 1, 1, 3)      # vff
    a.fdiv_d(4, 4, 19); a.fmsub_d(4, 0, 1, 4)      # vsf
    a.str_d(2, 27, S_VSS_ALL)
    a.fdiv_d(17, 4, 3); a.str_d(17, 27, S_BETA_OLS)
    a.fmul_d(18, 4, 4); a.fmul_d(20, 2, 3); a.fdiv_d(18, 18, 20); a.str_d(18, 27, S_HE_OLS_IS)

    a.ucvtf_d_x(19, 24)
    a.fdiv_d(5, 5, 19); a.fdiv_d(6, 6, 19)         # mtr_s, mtr_f
    a.str_d(5, 27, S_MTR_S); a.str_d(6, 27, S_MTR_F)
    a.fdiv_d(7, 7, 19); a.fmsub_d(7, 6, 6, 7)      # vff_tr
    a.fdiv_d(16, 16, 19); a.fmsub_d(16, 5, 6, 16)  # vsf_tr
    a.fdiv_d(17, 16, 7); a.str_d(17, 27, S_BETA_OTR)

    # 2. ECM (full & non-overlapping train, indexing log_s[orig_i[i]], log_f[orig_i[i]])
    a.ldr_x(19, 27, S_LOG_S); a.ldr_x(20, 27, S_LOG_F)
    a.ldr_x(25, 27, S_ORIG_I)
    a.ldr_d(8, 27, S_ECM_ALP); a.ldr_d(9, 27, S_ECM_GAM)
    a.ldr_d(10, 27, S_ALP_TR); a.ldr_d(11, 27, S_GAM_TR)
    a.ldr_d(0, 28, C_ZERO); a.ldr_d(1, 28, C_ZERO)  # mz, mz_t
    a.movz(8, 0)
    a.label("_ecm_mz_loop")
    a.cmp_reg(8, 23); a.b_cond("hs", "_ecm_mz_done")
    a.ldr_x_reg(10, 25, 8)
    a.ldr_d_reg(2, 19, 10); a.ldr_d_reg(3, 20, 10)
    a.fsub_d(4, 2, 8); a.fmsub_d(4, 9, 3, 4); a.fadd_d(0, 0, 4)
    a.cmp_reg(8, 24); a.b_cond("hs", "_ecm_mz_next")
    a.fsub_d(5, 2, 10); a.fmsub_d(5, 11, 3, 5); a.fadd_d(1, 1, 5)
    a.label("_ecm_mz_next")
    a.add_imm(8, 8, 1); a.b("_ecm_mz_loop")
    a.label("_ecm_mz_done")
    a.ucvtf_d_x(2, 23); a.fdiv_d(12, 0, 2)          # d12 = mz
    a.ucvtf_d_x(2, 24); a.fdiv_d(13, 1, 2)          # d13 = mz_t

    # Accumulate s_ff,s_zz,s_fz,s_fs,s_zs (d0..d4) and t_* (d16..d20)
    for d in (0, 1, 2, 3, 4, 16, 17, 18, 19, 20):
        a.ldr_d(d, 28, C_ZERO)
    a.ldr_d(14, 27, S_MF_ALL); a.ldr_d(15, 27, S_MS_ALL)
    a.ldr_d(21, 27, S_MTR_F);  a.ldr_d(22, 27, S_MTR_S)
    a.movz(8, 0)
    a.label("_ecm_cov_loop")
    a.cmp_reg(8, 23); a.b_cond("hs", "_ecm_cov_done")
    a.ldr_x_reg(10, 25, 8)
    a.ldr_d_reg(5, 22, 8); a.ldr_d_reg(6, 21, 8)    # df, ds
    a.ldr_d_reg(7, 19, 10); a.ldr_d_reg(23, 20, 10) # log_s[orig_i], log_f[orig_i]
    a.fsub_d(24, 5, 14); a.fsub_d(25, 6, 15)        # dfc, dsc
    a.fsub_d(26, 7, 8); a.fmsub_d(26, 9, 23, 26); a.fsub_d(26, 26, 12)  # zc
    a.fmadd_d(0, 24, 24, 0); a.fmadd_d(1, 26, 26, 1); a.fmadd_d(2, 24, 26, 2)
    a.fmadd_d(3, 24, 25, 3); a.fmadd_d(4, 26, 25, 4)
    a.cmp_reg(8, 24); a.b_cond("hs", "_ecm_cov_next")
    a.fsub_d(24, 5, 21); a.fsub_d(25, 6, 22)
    a.fsub_d(26, 7, 10); a.fmsub_d(26, 11, 23, 26); a.fsub_d(26, 26, 13)
    a.fmadd_d(16, 24, 24, 16); a.fmadd_d(17, 26, 26, 17); a.fmadd_d(18, 24, 26, 18)
    a.fmadd_d(19, 24, 25, 19); a.fmadd_d(20, 26, 25, 20)
    a.label("_ecm_cov_next")
    a.add_imm(8, 8, 1); a.b("_ecm_cov_loop")
    a.label("_ecm_cov_done")

    a.fmul_d(5, 0, 1); a.fmsub_d(5, 2, 2, 5)        # det_e
    a.fmul_d(6, 1, 3); a.fmsub_d(6, 2, 4, 6); a.fdiv_d(6, 6, 5)  # beta_ecm
    a.fmul_d(7, 0, 4); a.fmsub_d(7, 2, 3, 7); a.fdiv_d(7, 7, 5)  # ecm_delta
    a.str_d(6, 27, S_BETA_ECM); a.str_d(7, 27, S_ECM_DEL)

    a.fmul_d(5, 16, 17); a.fmsub_d(5, 18, 18, 5)    # det_et
    a.fmul_d(16, 17, 19); a.fmsub_d(16, 18, 20, 16); a.fdiv_d(16, 16, 5)  # beta_ecm_tr
    a.str_d(16, 27, S_BETA_ETR)

    # sse_ecm -> he_ecm_is
    a.ldr_d(0, 28, C_ZERO)
    a.movz(8, 0)
    a.label("_ecm_sse_loop")
    a.cmp_reg(8, 23); a.b_cond("hs", "_ecm_sse_done")
    a.ldr_x_reg(10, 25, 8)
    a.ldr_d_reg(1, 21, 8); a.fsub_d(1, 1, 15)       # dsc
    a.ldr_d_reg(2, 22, 8); a.fsub_d(2, 2, 14)       # dfc
    a.ldr_d_reg(3, 19, 10); a.ldr_d_reg(4, 20, 10)
    a.fsub_d(3, 3, 8); a.fmsub_d(3, 9, 4, 3); a.fsub_d(3, 3, 12)
    a.fmsub_d(1, 6, 2, 1); a.fmsub_d(1, 7, 3, 1)    # res
    a.fmadd_d(0, 1, 1, 0)
    a.add_imm(8, 8, 1); a.b("_ecm_sse_loop")
    a.label("_ecm_sse_done")
    a.ucvtf_d_x(1, 23); a.fdiv_d(0, 0, 1)
    a.ldr_d(2, 27, S_VSS_ALL); a.fdiv_d(0, 0, 2)
    a.ldr_d(3, 28, C_ONE); a.fsub_d(0, 3, 0); a.str_d(0, 27, S_HE_ECM_IS)

    # 3. Strict Causal OOS evaluation: Unhedged, OLS, ECM, Rolling-252d, RiskMetrics EWMA
    # Warm-up window W = 252 (returns 0..251)
    a.ldr_d(0, 28, C_ZERO); a.ldr_d(1, 28, C_ZERO)  # w_s, w_f
    a.ldr_d(2, 28, C_ZERO); a.ldr_d(3, 28, C_ZERO)  # w_ff, w_sf
    a.movz(8, 0)
    a.label("_warm_loop")
    a.cmp_imm(8, 252); a.b_cond("hs", "_warm_done")
    a.ldr_d_reg(4, 21, 8); a.ldr_d_reg(5, 22, 8)
    a.fadd_d(0, 0, 4); a.fadd_d(1, 1, 5)
    a.fmadd_d(2, 5, 5, 2); a.fmadd_d(3, 4, 5, 3)
    a.add_imm(8, 8, 1); a.b("_warm_loop")
    a.label("_warm_done")

    a.ldr_d(6, 28, C_252)                           # d6 = 252.0
    a.fdiv_d(4, 0, 6); a.fdiv_d(5, 1, 6)
    a.fdiv_d(7, 2, 6); a.fmsub_d(7, 5, 5, 7)        # d7 = sig_ff
    a.fdiv_d(8, 3, 6); a.fmsub_d(8, 4, 5, 8)        # d8 = sig_sf
    a.ldr_d(9, 28, C_EPS12)
    a.fcmp_d(7, 9); a.fcsel_d(7, 9, 7, "lt")

    # If hi == 0: initialize ewma_path[a*n_obs + 0..n_obs-1] = b0 = sig_sf / sig_ff
    a.ldr_x(9, 27, S_HI_IDX); a.cbnz(9, "_ewma_init_skip")
    a.fdiv_d(10, 8, 7)
    a.ldr_x(10, 27, S_ASSET_A); a.ldr_x(11, 27, S_N_OBS); a.mul(10, 10, 11)
    a.ldr_x(12, 27, S_EWMA_P); a.add_reg(12, 12, 10, lsl=3)
    a.movz(14, 0)
    a.label("_ewma_fill_w")
    a.cmp_reg(14, 11); a.b_cond("hs", "_ewma_init_skip")
    a.str_d_reg(10, 12, 14); a.add_imm(14, 14, 1); a.b("_ewma_fill_w")
    a.label("_ewma_init_skip")

    # OOS accumulators in d16..d30
    for d in range(16, 31):
        a.ldr_d(d, 28, C_ZERO)
    a.ldr_d(10, 27, S_LAMBDA)                       # d10 = lam
    a.ldr_d(11, 28, C_ONE); a.fsub_d(11, 11, 10)    # d11 = 1 - lam
    a.ldr_d(12, 27, S_BETA_OTR)                     # d12 = beta_ols_tr
    a.ldr_d(13, 27, S_BETA_ETR)                     # d13 = beta_ecm_tr
    # Cache ewma_path base for asset a in x19 (or 0 if hi != 0)
    a.movz(19, 0)
    a.ldr_x(9, 27, S_HI_IDX); a.cbnz(9, "_oos_ep_ready")
    a.ldr_x(10, 27, S_ASSET_A); a.ldr_x(11, 27, S_N_OBS); a.mul(10, 10, 11)
    a.ldr_x(19, 27, S_EWMA_P); a.add_reg(19, 19, 10, lsl=3)
    a.label("_oos_ep_ready")

    a.ldr_x(20, 27, S_R_UNH)
    a.ldr_x(24, 27, S_OOS_START)
    a.ldr_x(25, 27, S_R_OLS)
    a.ldr_x(26, 27, S_R_EWMA)
    a.ldr_x(13, 27, S_H_VAL)                        # x13 = h
    a.ldr_x(14, 27, S_ORIG_I)                       # x14 = orig_i
    a.movz(15, 252)                                 # x15 = upd = W
    a.ldr_x(8, 27, S_WARM_IDX)                      # x8  = v = warm_idx

    a.label("_oos_loop")
    a.cmp_reg(8, 23); a.b_cond("hs", "_oos_done")
    a.ldr_x_reg(10, 14, 8)                          # x10 = cur_day = orig_i[v]

    # Incorporate ONLY returns u with orig_i[u] + h <= cur_day (strict zero look-ahead!)
    a.label("_oos_upd_loop")
    a.cmp_reg(15, 8); a.b_cond("hs", "_oos_upd_done")
    a.ldr_x_reg(11, 14, 15); a.add_reg(11, 11, 13)  # orig_i[upd] + h
    a.cmp_reg(11, 10); a.b_cond("hi", "_oos_upd_done")
    a.ldr_d_reg(4, 21, 15); a.ldr_d_reg(5, 22, 15)  # ds_new, df_new
    a.sub_imm(12, 15, 252)
    a.ldr_d_reg(14, 21, 12); a.ldr_d_reg(15, 22, 12) # ds_old, df_old
    a.fadd_d(0, 0, 4); a.fsub_d(0, 0, 14)
    a.fadd_d(1, 1, 5); a.fsub_d(1, 1, 15)
    a.fmadd_d(2, 5, 5, 2); a.fmsub_d(2, 15, 15, 2)
    a.fmadd_d(3, 4, 5, 3); a.fmsub_d(3, 14, 15, 3)
    a.fmul_d(7, 7, 10); a.fmul_d(14, 5, 5); a.fmadd_d(7, 11, 14, 7)
    a.fmul_d(8, 8, 10); a.fmul_d(14, 4, 5); a.fmadd_d(8, 11, 14, 8)
    a.ldr_d(14, 28, C_EPS12)
    a.fcmp_d(7, 14); a.fcsel_d(7, 14, 7, "lt")
    a.add_imm(15, 15, 1)
    a.b("_oos_upd_loop")

    a.label("_oos_upd_done")
    # b_roll (d14), b_ewma (d15) from strictly causal state
    a.fdiv_d(4, 0, 6); a.fdiv_d(5, 1, 6)
    a.fdiv_d(14, 3, 6); a.fmsub_d(14, 4, 5, 14)
    a.fdiv_d(15, 2, 6); a.fmsub_d(15, 5, 5, 15)
    a.fdiv_d(14, 14, 15)                            # d14 = b_roll
    a.fdiv_d(15, 8, 7)                              # d15 = b_ewma

    a.cbz(19, "_oos_no_ep")
    a.str_d_reg(15, 19, 10)                         # ewma_path[a*n_obs + cur_day] = b_ewma
    a.label("_oos_no_ep")

    a.cmp_reg(8, 24); a.b_cond("lo", "_oos_v_next")
    a.sub_reg(9, 8, 24)                             # oi = v - oos_start
    a.ldr_d_reg(4, 21, 8); a.ldr_d_reg(5, 22, 8)    # d4 = ds, d5 = df
    a.str_d_reg(4, 20, 9)                           # r_unh[oi] = ds
    a.fadd_d(16, 16, 4); a.fmadd_d(17, 4, 4, 17)
    a.fmsub_d(31, 12, 5, 4); a.str_d_reg(31, 25, 9) # ro
    a.fadd_d(18, 18, 31); a.fmadd_d(19, 31, 31, 19)
    a.fmsub_d(31, 13, 5, 4)                         # rec
    a.fadd_d(20, 20, 31); a.fmadd_d(21, 31, 31, 21)
    a.fmsub_d(31, 14, 5, 4)                         # rrl
    a.fadd_d(22, 22, 31); a.fmadd_d(23, 31, 31, 23)
    a.fmsub_d(31, 15, 5, 4); a.str_d_reg(31, 26, 9) # rew
    a.fadd_d(24, 24, 31); a.fmadd_d(25, 31, 31, 25)
    a.fadd_d(26, 26, 14); a.fmadd_d(27, 14, 14, 27)
    a.fadd_d(28, 28, 15); a.fmadd_d(29, 15, 15, 29)
    a.fmov_d(30, 15)

    a.label("_oos_v_next")
    a.add_imm(8, 8, 1); a.b("_oos_loop")

    a.label("_oos_done")
    a.cbz(19, "_oos_ep_last_skip")
    a.ldr_x(9, 27, S_N_OBS); a.sub_imm(9, 9, 1)
    a.str_d_reg(30, 19, 9)
    a.label("_oos_ep_last_skip")
    # Store OOS stats straight into rec = [x27 + S_REC_PTR]
    a.ldr_x(19, 27, S_REC_PTR)
    a.ldr_x(8, 27, S_N_OOS); a.ucvtf_d_x(0, 8)      # d0 = n_oos
    a.ldr_d(1, 28, C_ONE)
    # var_u -> d2
    a.fdiv_d(3, 16, 0); a.fdiv_d(2, 17, 0); a.fmsub_d(2, 3, 3, 2)
    # he_ols_oos -> rec[3]
    a.fdiv_d(3, 18, 0); a.fdiv_d(4, 19, 0); a.fmsub_d(4, 3, 3, 4)
    a.fdiv_d(4, 4, 2); a.fsub_d(4, 1, 4); a.str_d(4, 19, 3 * 8)
    # he_ecm_oos -> rec[9]
    a.fdiv_d(3, 20, 0); a.fdiv_d(4, 21, 0); a.fmsub_d(4, 3, 3, 4)
    a.fdiv_d(4, 4, 2); a.fsub_d(4, 1, 4); a.str_d(4, 19, 9 * 8)
    # he_roll_oos -> rec[10]
    a.fdiv_d(3, 22, 0); a.fdiv_d(4, 23, 0); a.fmsub_d(4, 3, 3, 4)
    a.fdiv_d(4, 4, 2); a.fsub_d(4, 1, 4); a.str_d(4, 19, 10 * 8)
    # he_ewma_oos -> rec[13]
    a.fdiv_d(3, 24, 0); a.fdiv_d(4, 25, 0); a.fmsub_d(4, 3, 3, 4)
    a.fdiv_d(4, 4, 2); a.fsub_d(4, 1, 4); a.str_d(4, 19, 13 * 8)
    # br_mean, br_std -> rec[11], rec[12]
    a.ldr_d(5, 28, C_ZERO)
    a.fdiv_d(3, 26, 0); a.str_d(3, 19, 11 * 8)
    a.fdiv_d(4, 27, 0); a.fmsub_d(4, 3, 3, 4); a.fcmp_d(4, 5); a.fcsel_d(4, 4, 5, "gt")
    a.fsqrt_d(4, 4); a.str_d(4, 19, 12 * 8)
    # be_mean, be_std, be_last -> rec[14], rec[15], rec[16]
    a.fdiv_d(3, 28, 0); a.str_d(3, 19, 14 * 8)
    a.fdiv_d(4, 29, 0); a.fmsub_d(4, 3, 3, 4); a.fcmp_d(4, 5); a.fcsel_d(4, 4, 5, "gt")
    a.fsqrt_d(4, 4); a.str_d(4, 19, 15 * 8)
    a.str_d(30, 19, 16 * 8)

    # Store OLS/ECM scalars into rec
    for dst_i, src_s in [
        (0, S_BETA_OLS), (1, S_HE_OLS_IS), (2, S_BETA_OTR),
        (4, S_ECM_ALP), (5, S_ECM_GAM), (6, S_BETA_ECM), (7, S_ECM_DEL), (8, S_HE_ECM_IS),
    ]:
        a.ldr_d(0, 27, src_s); a.str_d(0, 19, dst_i * 8)

    # 4. VaR & ES metrics (Unhedged, EWMA, OLS)
    a.ldr_x(0, 27, S_R_UNH);  a.ldr_x(1, 27, S_N_OOS); a.ldr_x(2, 27, S_SORT_SC); a.add_imm(3, 27, S_RISK6_U); a.bl("_compute_risk_metrics")
    a.ldr_x(0, 27, S_R_EWMA); a.ldr_x(1, 27, S_N_OOS); a.ldr_x(2, 27, S_SORT_SC); a.add_imm(3, 27, S_RISK6_E); a.bl("_compute_risk_metrics")
    a.ldr_x(0, 27, S_R_OLS);  a.ldr_x(1, 27, S_N_OOS); a.ldr_x(2, 27, S_SORT_SC); a.add_imm(3, 27, S_RISK6_O); a.bl("_compute_risk_metrics")

    a.ldr_x(19, 27, S_REC_PTR)
    for k in range(4):
        a.ldr_d(0, 27, S_RISK6_U + k * 8); a.str_d(0, 19, (17 + k) * 8)
        a.ldr_d(0, 27, S_RISK6_E + k * 8); a.str_d(0, 19, (21 + k) * 8)
    a.ldr_d(0, 27, S_RISK6_U + 32); a.str_d(0, 19, 25 * 8)
    a.ldr_d(0, 27, S_RISK6_E + 32); a.str_d(0, 19, 26 * 8)
    a.ldr_d(0, 27, S_RISK6_U + 40); a.str_d(0, 19, 27 * 8)
    a.ldr_d(0, 27, S_RISK6_E + 40); a.str_d(0, 19, 28 * 8)
    a.ldr_d(0, 27, S_RISK6_O + 0);  a.str_d(0, 19, 34 * 8)
    a.ldr_d(0, 27, S_RISK6_O + 8);  a.str_d(0, 19, 35 * 8)

    # 5. Generate circular block bootstrap starts (xorshift64*) with branchless umulh Barrett remainder!
    a.ldr_x(8, 27, S_N_RET); a.ldr_x(9, 27, S_BLOCK_LEN)
    a.add_reg(10, 8, 9); a.sub_imm(10, 10, 1); a.udiv(10, 10, 9)   # x10 = n_blocks
    a.ldr_x(11, 27, S_N_BOOT); a.mul(12, 11, 10)                   # total starts
    a.ldr_x(13, 27, S_B_STARTS)
    a.ldr_x(14, 27, S_RNG)
    a.mov_imm64(15, 0x2545F4914F6CDD1D)
    a.mov_imm64(5, -1); a.udiv(5, 5, 8)                            # x5 = q0 = (2^64-1) / n_ret
    a.movz(0, 0)
    a.label("_rng_loop")
    a.cmp_reg(0, 12); a.b_cond("hs", "_rng_done")
    a.eor_reg(14, 14, 14, shift_type=1, imm6=12)   # x ^= x >> 12
    a.eor_reg(14, 14, 14, shift_type=0, imm6=25)   # x ^= x << 25
    a.eor_reg(14, 14, 14, shift_type=1, imm6=27)   # x ^= x >> 27
    a.mul(1, 14, 15)                               # r = x * mul
    a.umulh(2, 1, 5)                               # q = umulh(r, q0)
    a.msub(2, 2, 8, 1)                             # rem = r - q * n_ret
    a.sub_reg(3, 2, 8); a.cmp_reg(2, 8); a.csel(2, 3, 2, "hs")
    a.sub_reg(3, 2, 8); a.cmp_reg(2, 8); a.csel(2, 3, 2, "hs")
    a.str_w_reg(2, 13, 0)
    a.add_imm(0, 0, 1); a.b("_rng_loop")
    a.label("_rng_done")
    a.str_x(14, 27, S_RNG)

    # Call _run_block_bootstrap(ds_wrap, df_wrap, n_boot, block_len, starts, n_blocks, boot_b, boot_h)
    a.ldr_x(0, 27, S_DS_WRAP); a.ldr_x(1, 27, S_DF_WRAP)
    a.ldr_x(2, 27, S_N_BOOT);  a.ldr_x(3, 27, S_BLOCK_LEN)
    a.ldr_x(4, 27, S_B_STARTS); a.mov_reg(5, 10)
    a.ldr_x(6, 27, S_BOOT_B);  a.ldr_x(7, 27, S_BOOT_H)
    a.bl("_run_block_bootstrap")

    # Bootstrap SE & 95% CIs
    a.ldr_x(19, 27, S_BOOT_B); a.ldr_x(20, 27, S_N_BOOT)
    a.ldr_d(0, 28, C_ZERO); a.ldr_d(1, 28, C_ZERO)
    a.movz(8, 0)
    a.label("_bse_loop")
    a.cmp_reg(8, 20); a.b_cond("hs", "_bse_done")
    a.ldr_d_reg(2, 19, 8); a.fadd_d(0, 0, 2); a.fmadd_d(1, 2, 2, 1)
    a.add_imm(8, 8, 1); a.b("_bse_loop")
    a.label("_bse_done")
    a.ucvtf_d_x(3, 20); a.fdiv_d(0, 0, 3); a.fdiv_d(1, 1, 3); a.fmsub_d(1, 0, 0, 1)
    a.ldr_d(4, 28, C_ZERO); a.fcmp_d(1, 4); a.fcsel_d(1, 1, 4, "gt"); a.fsqrt_d(1, 1)
    a.ldr_x(21, 27, S_REC_PTR); a.str_d(1, 21, 33 * 8)

    a.ldr_x(0, 27, S_BOOT_B); a.ldr_x(1, 27, S_N_BOOT); a.bl("_heapsort_f64")
    a.ldr_x(0, 27, S_BOOT_H); a.ldr_x(1, 27, S_N_BOOT); a.bl("_heapsort_f64")
    a.ldr_x(20, 27, S_N_BOOT); a.ucvtf_d_x(0, 20)
    a.ldr_d(1, 28, C_P025); a.fmul_d(1, 1, 0); a.fcvtzu_x_d(8, 1)  # ilo
    a.ldr_d(1, 28, C_P975); a.fmul_d(1, 1, 0); a.fcvtzu_x_d(9, 1)  # ihi
    a.sub_imm(10, 20, 1); a.cmp_reg(9, 20); a.csel(9, 10, 9, "hs")
    a.ldr_x(19, 27, S_BOOT_B); a.ldr_x(21, 27, S_REC_PTR)
    a.ldr_d_reg(0, 19, 8); a.str_d(0, 21, 29 * 8)
    a.ldr_d_reg(0, 19, 9); a.str_d(0, 21, 30 * 8)
    a.ldr_x(19, 27, S_BOOT_H)
    a.ldr_d_reg(0, 19, 8); a.str_d(0, 21, 31 * 8)
    a.ldr_d_reg(0, 19, 9); a.str_d(0, 21, 32 * 8)

    # Next horizon
    a.ldr_x(0, 27, S_HI_IDX); a.add_imm(0, 0, 1); a.str_x(0, 27, S_HI_IDX)
    a.b("_ch_h_loop")

    a.label("_ch_asset_next")
    a.ldr_x(0, 27, S_ASSET_A); a.add_imm(0, 0, 1); a.str_x(0, 27, S_ASSET_A)
    a.b("_ch_asset_loop")

    # =========================================================================
    # Step C..F: Schwartz-Smith (2000) Term-Structure Kalman Filter MLE
    # =========================================================================
    a.label("_ch_all_done")
    # Step C: y_mat = _ln_2d(ss_fut) (4 * n_ss_obs doubles — always multiple of 4!)
    a.ldr_x(19, 27, S_SS_FUT); a.ldr_x(20, 27, S_Y_MAT)
    a.ldr_x(21, 27, S_N_SS_OBS); a.lsl_imm(21, 21, 2)
    a.movz(22, 0)
    a.label("_ymat_loop")
    a.cmp_reg(22, 21); a.b_cond("hs", "_ymat_done")
    a.lsl_imm(8, 22, 3)
    a.add_reg(9, 19, 8); a.ldr_q(0, 9, 0); a.bl("_ln_2d")
    a.add_reg(9, 20, 8); a.str_q(0, 9, 0)
    a.add_imm(22, 22, 2); a.b("_ymat_loop")
    a.label("_ymat_done")

    # Step D: Profile-likelihood grid sweep (n_grid points, 4 at a time via HOT KERNEL #2!)
    a.movz(19, 0)                      # g = 0
    a.ldr_x(20, 27, S_N_GRID)
    a.label("_grid_loop")
    a.cmp_reg(19, 20); a.b_cond("hs", "_grid_done")
    a.ldr_x(0, 27, S_Y_MAT)
    a.ldr_x(1, 27, S_N_SS_OBS)
    a.ldr_x(2, 27, S_SS_MATS)
    a.ldr_x(3, 27, S_SS_GRID); a.add_reg(3, 3, 19, lsl=6)   # + g * 64
    a.ldr_x(4, 27, S_SS_GLL);  a.add_reg(4, 4, 19, lsl=3)   # + g * 8
    a.bl("_ss_kalman_ll_4pt")
    a.add_imm(19, 19, 4)
    a.b("_grid_loop")
    a.label("_grid_done")

    # Select top n_opt_starts distinct grid indices into [x27 + S_TOP_IDX]
    a.ldr_x(19, 27, S_N_STARTS); a.ldr_x(20, 27, S_N_GRID); a.ldr_x(21, 27, S_SS_GLL)
    a.movz(22, 0)                      # s = 0
    a.label("_top_s_loop")
    a.cmp_reg(22, 19); a.b_cond("hs", "_top_done")
    a.movz(8, 0)                       # best_g
    a.ldr_d(0, 28, C_NEG1E300)         # best_ll
    a.movz(9, 0)                       # g = 0
    a.label("_top_g_loop")
    a.cmp_reg(9, 20); a.b_cond("hs", "_top_s_store")
    # check if g already in top_idx[0..s-1]
    a.movz(10, 0)
    a.label("_top_chk")
    a.cmp_reg(10, 22); a.b_cond("hs", "_top_unused")
    a.add_imm(11, 27, S_TOP_IDX); a.ldr_x_reg(12, 11, 10)
    a.cmp_reg(12, 9); a.b_cond("eq", "_top_g_next")
    a.add_imm(10, 10, 1); a.b("_top_chk")
    a.label("_top_unused")
    a.ldr_d_reg(1, 21, 9)
    a.fcmp_d(1, 0); a.b_cond("le", "_top_g_next")
    a.fmov_d(0, 1); a.mov_reg(8, 9)
    a.label("_top_g_next")
    a.add_imm(9, 9, 1); a.b("_top_g_loop")
    a.label("_top_s_store")
    a.add_imm(11, 27, S_TOP_IDX); a.str_x_reg(8, 11, 22)
    a.add_imm(22, 22, 1); a.b("_top_s_loop")
    a.label("_top_done")

    a.ldr_x(8, 27, S_TOP_IDX)
    a.ldr_d_reg(0, 21, 8); a.str_d(0, 27, S_LL_GBEST)
    a.ldr_d(0, 28, C_NEG1E300); a.str_d(0, 27, S_LL_BEST)
    # Default best_th = ss_grid[top_idx[0]]
    a.ldr_x(9, 27, S_SS_GRID); a.add_reg(9, 9, 8, lsl=6)
    a.add_imm(10, 27, S_BEST_TH)
    a.ldp_q_off(0, 1, 9, 0);  a.stp_q_off(0, 1, 10, 0)
    a.ldp_q_off(2, 3, 9, 32); a.stp_q_off(2, 3, 10, 32)

    # Step E: Multi-start Nelder-Mead MLE (160 iters, scale=1.0) + 10-round adaptive restarts
    a.movz(22, 0)
    a.label("_mle_s_loop")
    a.ldr_x(19, 27, S_N_STARTS)
    a.cmp_reg(22, 19); a.b_cond("hs", "_mle_restarts")
    a.add_imm(11, 27, S_TOP_IDX); a.ldr_x_reg(8, 11, 22)
    a.ldr_x(0, 27, S_Y_MAT); a.ldr_x(1, 27, S_N_SS_OBS); a.ldr_x(2, 27, S_SS_MATS)
    a.ldr_x(3, 27, S_SS_GRID); a.add_reg(3, 3, 8, lsl=6)
    a.add_imm(4, 27, S_CAND_TH)
    a.movz(5, 160)
    a.ldr_d(0, 28, C_ONE)
    a.bl("_nelder_mead_ss")            # d0 = cand_ll
    a.ldr_d(1, 27, S_LL_BEST)
    a.fcmp_d(0, 1); a.b_cond("le", "_mle_s_next")
    a.str_d(0, 27, S_LL_BEST)
    a.add_imm(9, 27, S_CAND_TH); a.add_imm(10, 27, S_BEST_TH)
    a.ldp_q_off(0, 1, 9, 0);  a.stp_q_off(0, 1, 10, 0)
    a.ldp_q_off(2, 3, 9, 32); a.stp_q_off(2, 3, 10, 32)
    a.label("_mle_s_next")
    a.add_imm(22, 22, 1); a.b("_mle_s_loop")

    # Iterative multi-restart convergence polishing on the winning trajectory (identical to C)
    a.label("_mle_restarts")
    a.ldr_d(0, 28, C_RST_INIT); a.str_d(0, 27, S_RST_SCALE)
    a.movz(22, 0)
    a.label("_mle_r_loop")
    a.cmp_imm(22, 10); a.b_cond("hs", "_mle_done")
    a.ldr_d(0, 27, S_LL_BEST); a.str_d(0, 27, S_PREV_LL)
    a.ldr_x(0, 27, S_Y_MAT); a.ldr_x(1, 27, S_N_SS_OBS); a.ldr_x(2, 27, S_SS_MATS)
    a.add_imm(3, 27, S_BEST_TH)
    a.add_imm(4, 27, S_CAND_TH)
    a.movz(5, 200)
    a.ldr_d(0, 27, S_RST_SCALE)
    a.bl("_nelder_mead_ss")            # d0 = cand_ll
    a.ldr_d(1, 27, S_LL_BEST)
    a.fcmp_d(0, 1); a.b_cond("le", "_mle_r_chk")
    a.str_d(0, 27, S_LL_BEST)
    a.add_imm(9, 27, S_CAND_TH); a.add_imm(10, 27, S_BEST_TH)
    a.ldp_q_off(0, 1, 9, 0);  a.stp_q_off(0, 1, 10, 0)
    a.ldp_q_off(2, 3, 9, 32); a.stp_q_off(2, 3, 10, 32)
    a.label("_mle_r_chk")
    a.ldr_d(0, 27, S_LL_BEST); a.ldr_d(1, 27, S_PREV_LL); a.fsub_d(2, 0, 1)  # gain
    a.ldr_d(3, 27, S_RST_SCALE)
    a.ldr_d(4, 28, C_RST_GAIN); a.fcmp_d(2, 4); a.b_cond("ge", "_mle_r_scale")
    a.ldr_d(5, 28, C_RST_MIN);  a.fcmp_d(3, 5); a.b_cond("le", "_mle_done")
    a.label("_mle_r_scale")
    a.ldr_d(4, 28, C_RST_DEC);  a.fcmp_d(2, 4); a.b_cond("ge", "_mle_r_next")
    a.ldr_d(5, 28, C_EXP_C2);   a.fmul_d(3, 3, 5); a.str_d(3, 27, S_RST_SCALE)
    a.label("_mle_r_next")
    a.add_imm(22, 22, 1); a.b("_mle_r_loop")
    a.label("_mle_done")

    # Step F: Final filtered state path & curve RMSE at MLE
    a.ldr_x(0, 27, S_Y_MAT); a.ldr_x(1, 27, S_N_SS_OBS); a.ldr_x(2, 27, S_SS_MATS)
    a.add_imm(3, 27, S_BEST_TH)
    a.ldr_x(4, 27, S_CHI_FILT); a.ldr_x(5, 27, S_XI_FILT)
    a.add_imm(6, 27, S_RMSE_LOG); a.add_imm(7, 27, S_RMSE_USD)
    a.ldr_x(15, 27, S_SS_FUT)
    a.bl("_ss_kalman_ll_final")        # d0 = ll_final

    # Populate ss_sum[0..23]
    a.ldr_x(19, 27, S_SS_SUM)
    a.add_imm(10, 27, S_BEST_TH)
    a.ldp_q_off(2, 3, 10, 0);  a.stp_q_off(2, 3, 19, 0)
    a.ldp_q_off(4, 5, 10, 32); a.stp_q_off(4, 5, 19, 32)
    a.str_d(0, 19, 8 * 8)              # ll_final
    a.fmov_d(16, 0)                    # save ll_final in d16
    a.ldr_d(1, 27, S_LL_GBEST); a.str_d(1, 19, 9 * 8)
    a.ldr_d(2, 27, S_BEST_TH + 0)      # kappa
    a.ldr_d(3, 28, C_LN2_EXACT); a.fdiv_d(3, 3, 2); a.str_d(3, 19, 10 * 8)  # hl_yr
    a.ldr_d(4, 28, C_252); a.fmul_d(4, 3, 4); a.str_d(4, 19, 11 * 8)        # hl_d
    a.ldr_d(5, 27, S_BEST_TH + 8)      # sig_c
    a.fadd_d(6, 2, 2); a.fsqrt_d(6, 6); a.fdiv_d(5, 5, 6); a.str_d(5, 19, 12 * 8)  # chi_stat_std
    # AIC = -2*ll + 16, BIC = -2*ll + 8*ln(4*n_ss_obs)
    # Keep -2*ll in d8 (callee-saved across _ln_d!)
    a.ldr_d(1, 28, C_NEGTWO); a.fmul_d(8, 16, 1)     # d8 = -2*ll_final
    a.ldr_d(2, 28, C_16); a.fadd_d(2, 8, 2); a.str_d(2, 19, 13 * 8)
    a.ldr_x(8, 27, S_N_SS_OBS); a.lsl_imm(8, 8, 2); a.ucvtf_d_x(0, 8)
    a.bl("_ln_d")
    a.ldr_d(2, 28, C_8); a.fmadd_d(0, 0, 2, 8); a.str_d(0, 19, 14 * 8)
    # rmse_log[0..3], rmse_usd[0..3], rmse_log_overall
    a.ldr_d(1, 28, C_ZERO)
    for m in range(4):
        a.ldr_d(0, 27, S_RMSE_LOG + m * 8); a.str_d(0, 19, (15 + m) * 8)
        a.fmadd_d(1, 0, 0, 1)
        a.ldr_d(2, 27, S_RMSE_USD + m * 8); a.str_d(2, 19, (19 + m) * 8)
    a.ldr_d(2, 28, C_025); a.fmul_d(1, 1, 2); a.fsqrt_d(1, 1); a.str_d(1, 19, 23 * 8)

    # ==================== END TIMED COMPUTE REGION ====================
    a.isb(); a.mrs_cntvct(0); a.str_x(0, 27, S_T1)

    # Post-compute output finiteness guard on EVERY output scalar/array element!
    a.ldr_x(0, 27, S_OUT_BUF); a.add_imm(0, 0, 64)
    a.ldr_x(1, 27, S_N_OUT_D)
    a.bl("_check_finite")
    a.cbnz(0, "_bad_nonfin_out")

    # Fill OutHeader for Mode 1
    a.ldr_x(24, 27, S_OUT_BUF)
    a.mov_imm64(0, OUT_MAGIC); a.str_w(0, 24, 0)
    a.movz(0, 1); a.str_w(0, 24, 4)
    a.movz(0, 1); a.str_w(0, 24, 8)
    a.str_w(XZR, 24, 12)
    a.ldr_x(0, 27, S_T1); a.ldr_x(1, 27, S_T0); a.sub_reg(0, 0, 1); a.str_x(0, 24, 16)
    a.mrs_cntfrq(0); a.str_x(0, 24, 24)
    a.ldr_x(0, 27, S_N_OBS);    a.str_w(0, 24, 32)
    a.ldr_x(0, 27, S_N_ASSETS); a.str_w(0, 24, 36)
    a.ldr_x(0, 27, S_N_SS_OBS); a.str_w(0, 24, 40)
    a.ldr_x(0, 27, S_N_GRID);   a.str_w(0, 24, 44)
    a.ldr_x(0, 27, S_N_OUT_D); a.lsl_imm(0, 0, 3); a.str_x(0, 24, 48)
    a.str_x(XZR, 24, 56)

    # =========================================================================
    # Common Write + ftruncate + close(out_fd) rc check + exit(0)
    # =========================================================================
    a.label("_write_and_exit")
    a.ldr_x(0, 27, S_OUT_FD); a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE); a.svc(0x80)
    a.b_cond("cs", "_write_err")

    a.ldr_x(0, 27, S_OUT_FD); a.ldr_x(1, 27, S_OUT_BUF); a.ldr_x(2, 27, S_OUT_TOTAL)
    a.bl("_write_all")
    a.cbnz(0, "_write_err")

    a.ldr_x(0, 27, S_OUT_FD)
    a.movz(16, SYS_CLOSE); a.svc(0x80)
    a.b_cond("cs", "_close_err")
    a.movz(0, EXIT_OK); a.b("_exit_code")

    a.label("_bad_dims")
    a.movz(0, EXIT_BAD_DIMS); a.b("_exit_code")
    a.label("_bad_nonfin_in")
    a.movz(0, EXIT_NONFINITE_IN); a.b("_exit_code")
    a.label("_bad_domain")
    a.movz(0, EXIT_DOMAIN); a.b("_exit_code")
    a.label("_bad_nonfin_out")
    a.movz(0, EXIT_NONFINITE_OUT); a.b("_exit_code")
    a.label("_write_err")
    a.movz(0, EXIT_IO_WRITE); a.b("_exit_code")
    a.label("_close_err")
    a.movz(0, EXIT_IO_CLOSE); a.b("_exit_code")

    # Pad code to 16-byte boundary before _const_pool so adr(28, "_const_pool") is 16B aligned!
    while (len(a.code) * 4) % 16 != 0:
        a.emit(0xD503201F)  # nop
    a.label("_const_pool")

    text_bytes = a.resolve()
    const_bytes = cp.to_bytes()
    return text_bytes, const_bytes, a.neon_count


def build_adhoc_codesig(code_bytes: bytes, ident: str, exec_seg_limit: int) -> bytes:
    """Emit deterministic Apple Mach-O ad-hoc SHA-256 SuperBlob (reproducible across M1-M5)."""
    page_size = 4096
    page_shift = 12
    code_limit = len(code_bytes)
    n_code_slots = (code_limit + page_size - 1) // page_size
    ident_bytes = ident.encode("utf-8") + b"\x00"
    ident_offset = 88
    hash_offset = ident_offset + len(ident_bytes)
    hashes = bytearray()
    for p in range(n_code_slots):
        chunk = code_bytes[p * page_size : min((p + 1) * page_size, code_limit)]
        hashes.extend(hashlib.sha256(chunk).digest())
    cd_len = hash_offset + len(hashes)
    cd_hdr = struct.pack(
        ">IIIIIIIIIBBBBIIIIQQQQ",
        0xFADE0C02,     # CSMAGIC_CODEDIRECTORY
        cd_len,
        0x00020400,     # version 2.4 (execSeg)
        0x00020002,     # CS_ADHOC | CS_LINKER_SIGNED
        hash_offset,
        ident_offset,
        0,              # nSpecialSlots
        n_code_slots,
        code_limit,
        32,             # hashSize (SHA-256)
        2,              # hashType (CS_HASHTYPE_SHA256)
        0,              # platform
        page_shift,     # log2(4096)
        0, 0, 0, 0,     # spare2, scatterOffset, teamOffset, spare3
        0,              # codeLimit64
        0,              # execSegBase
        exec_seg_limit, # execSegLimit
        1,              # execSegFlags (CS_EXECSEG_MAIN_BINARY)
    )
    assert len(cd_hdr) == 88
    cd_blob = cd_hdr + ident_bytes + bytes(hashes)
    sb_len = 20 + len(cd_blob)
    return struct.pack(">IIIII", 0xFADE0CC0, sb_len, 1, 0, 20) + cd_blob


def emit_macho(text_bytes: bytes, const_bytes: bytes, out_path: Path) -> int:
    """Emit standalone zero-dylib ARM64 Mach-O with deterministic inline SHA-256 LC_CODE_SIGNATURE."""
    PAGE = 0x4000
    VM_BASE = 0x100000000
    text_off = 0x1000
    const_off = text_off + len(text_bytes)
    assert const_off % 16 == 0, "const_off must be 16-byte aligned"
    end_off = const_off + len(const_bytes)
    text_seg_size = ((end_off + PAGE - 1) // PAGE) * PAGE

    # Deterministic signature size (depends solely on text_seg_size and identifier)
    dummy_sig = build_adhoc_codesig(bytes(text_seg_size), "oilhedge_arm64", text_seg_size)
    sig_size = (len(dummy_sig) + 15) & ~15
    le_vmsize = ((sig_size + PAGE - 1) // PAGE) * PAGE

    # Load commands (9 total, including inline LC_CODE_SIGNATURE = 0x1D)
    lc_pz = struct.pack("<II16sQQQQIIII", 0x19, 72, b"__PAGEZERO", 0, VM_BASE, 0, 0, 0, 0, 0, 0)
    lc_text = struct.pack("<II16sQQQQIIII", 0x19, 72 + 2 * 80, b"__TEXT",
                          VM_BASE, text_seg_size, 0, text_seg_size, 5, 5, 2, 0)
    sec_text = struct.pack("<16s16sQQIIIIIIII", b"__text", b"__TEXT",
                           VM_BASE + text_off, len(text_bytes), text_off, 4, 0, 0, 0x80000400, 0, 0, 0)
    sec_const = struct.pack("<16s16sQQIIIIIIII", b"__const", b"__TEXT",
                            VM_BASE + const_off, len(const_bytes), const_off, 4, 0, 0, 0, 0, 0, 0)
    lc_le = struct.pack("<II16sQQQQIIII", 0x19, 72, b"__LINKEDIT",
                        VM_BASE + text_seg_size, le_vmsize, text_seg_size, sig_size, 1, 1, 0, 0)
    dylinker_str = b"/usr/lib/dyld\x00"
    dylinker_sz = (12 + len(dylinker_str) + 7) & ~7
    lc_dylinker = struct.pack("<III", 0x0E, dylinker_sz, 12) + dylinker_str.ljust(dylinker_sz - 12, b"\x00")
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, text_off, 0)
    lc_bv = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    lc_sym = struct.pack("<IIIIII", 0x02, 24, 0, 0, 0, 0)
    lc_dsym = struct.pack("<20I", 0x0B, 80, *([0] * 18))
    lc_cs = struct.pack("<IIII", 0x1D, 16, text_seg_size, sig_size)

    cmds = lc_pz + lc_text + sec_text + sec_const + lc_le + lc_dylinker + lc_main + lc_bv + lc_sym + lc_dsym + lc_cs
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 9, len(cmds), 0x00200085, 0)
    assert len(hdr) + len(cmds) <= text_off

    img = bytearray(text_seg_size)
    img[0 : len(hdr)] = hdr
    img[len(hdr) : len(hdr) + len(cmds)] = cmds
    img[text_off : text_off + len(text_bytes)] = text_bytes
    img[const_off : const_off + len(const_bytes)] = const_bytes

    real_sig = build_adhoc_codesig(bytes(img), "oilhedge_arm64", text_seg_size).ljust(sig_size, b"\x00")
    full_img = bytes(img) + real_sig

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(full_img)
    os.chmod(out_path, 0o755)
    return len(full_img)


def audit_disassembly(dis: str) -> tuple[int, int, int]:
    """Operand-aware ARM64 disassembly audit: zero x18/w18/udf, valid sp/xzr/wzr,
    non-overlapping 32-byte stp q stack saves. Returns (total_insns, vec_alu_insns, total_neon_insns)."""
    if re.search(r"(?<![0-9a-fA-Fx])(?:x18|w18)\b|\budf\b", dis):
        raise RuntimeError("Disassembly hygiene failure: found x18/w18/udf in otool -tV!")

    total_insns = 0
    vec_alu_insns = 0
    total_neon_insns = 0
    # Track consecutive stp q..., [sp, #off] saves within a prologue to detect <32B overlaps
    sp_q_offsets: list[int] = []
    for line in dis.splitlines():
        m = re.match(r"^[0-9a-fA-F]{16}\s+([a-zA-Z0-9_.]+)(?:\s+(.*))?$", line.strip())
        if not m:
            continue
        total_insns += 1
        op = m.group(1).lower()
        args = (m.group(2) or "").strip()

        # Count genuine NEON/SIMD instructions (vector ALU/perm .2d/.16b/.d[ + 128-bit Q load/store)
        is_vec_alu = (
            bool(re.search(r"\.(?:2d|16b|4s|2s|8h|4h|8b|1d)\b", op))
            or ".d[" in args
            or op == "faddp"
        )
        is_q_mem = op in ("ldr", "str", "ldp", "stp") and bool(re.search(r"\bq\d+\b", args))
        if is_vec_alu:
            vec_alu_insns += 1
            total_neon_insns += 1
        elif is_q_mem:
            total_neon_insns += 1

        # Operand-aware sp / xzr / wzr legality checks
        if re.search(r"\bsp\b", args):
            # SP is only legal as base in load/store [sp...] or as Rn/Rd in add/sub/mov (add sp, #0)
            if op in ("add", "sub", "mov"):
                pass
            elif op in ("ldr", "str", "ldp", "stp", "ldrh", "strh", "ldrb", "strb"):
                if "[sp" not in args:
                    raise RuntimeError(f"Illegal SP operand outside base address: {line}")
            else:
                raise RuntimeError(f"Unexpected SP operand in instruction: {line}")

        if re.search(r"\b[xw]zr\b", args):
            # XZR/WZR must never appear as memory base register [xzr...]
            if re.search(r"\[\s*[xw]zr\b", args):
                raise RuntimeError(f"Illegal zero-register base address: {line}")

        # Check Q-register pair stack save spacing (must be >= 32 bytes apart!)
        mq_pre = re.match(r"q\d+,\s*q\d+,\s*\[sp,\s*#-(\d+)\]!", args)
        mq_off = re.match(r"q\d+,\s*q\d+,\s*\[sp(?:,\s*#(\d+))?\]$", args)
        if op == "stp" and mq_pre:
            frame_sz = int(mq_pre.group(1))
            sp_q_offsets = [0]
            if frame_sz < 32:
                raise RuntimeError(f"Q-pair pre-index frame too small ({frame_sz}B): {line}")
        elif op == "stp" and mq_off and sp_q_offsets:
            off = int(mq_off.group(1) or "0")
            for prev in sp_q_offsets:
                if abs(off - prev) < 32:
                    raise RuntimeError(f"Overlapping 32-byte stp q stack saves ({prev} vs {off}): {line}")
            sp_q_offsets.append(off)
        else:
            sp_q_offsets = []

    return total_insns, vec_alu_insns, total_neon_insns


def main() -> int:
    text_bytes, const_bytes, neon_count = build_kernel()
    total_size = emit_macho(text_bytes, const_bytes, OUT_BIN)
    sha = hashlib.sha256(OUT_BIN.read_bytes()).hexdigest()
    if total_size > 65536:
        raise RuntimeError(f"Binary size {total_size} exceeds 65,536 B ceiling!")

    dis = subprocess.check_output(["otool", "-tV", str(OUT_BIN)], text=True)
    total_insns, vec_alu, dis_neon = audit_disassembly(dis)

    ot_l = subprocess.check_output(["otool", "-L", str(OUT_BIN)], text=True).strip().splitlines()
    if len(ot_l) != 1:
        raise RuntimeError(f"Expected zero linked dylibs, got: {ot_l}")
    nm_res = subprocess.run(["nm", "-u", str(OUT_BIN)], capture_output=True, text=True)
    if nm_res.returncode != 0 or nm_res.stdout.strip():
        raise RuntimeError(f"Expected empty nm -u rc=0, got rc={nm_res.returncode} out={nm_res.stdout!r}")
    subprocess.check_call(["codesign", "-vvv", str(OUT_BIN)], stderr=subprocess.DEVNULL)
    print(f"[build_asm] emitted {OUT_BIN.relative_to(REPO_ROOT)}: {total_size} bytes "
          f"(sha256={sha}, __text={len(text_bytes)} B, __const={len(const_bytes)} B, "
          f"insns={total_insns}, NEON={dis_neon} [{vec_alu} vector ALU/perm + {dis_neon - vec_alu} Q-mem, emitter={neon_count}])")
    print("[build_asm] OK: <= 65,536 B, deterministic inline SHA-256 LC_CODE_SIGNATURE, "
          "otool -L empty, nm -u empty (rc=0), codesign -vvv valid, operand-aware disassembly clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
