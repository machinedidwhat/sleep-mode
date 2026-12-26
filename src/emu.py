# The NES CPU (2A03) and a UNROM cartridge (mapper 2): a 16 KB window at $8000, the last 16 KB always at $C000, tiles in cartridge RAM, only 2 KB of work RAM. Cycle counts are exact.
import numpy as np, numba as nb
from asm6502 import M

OPS = sorted({n for n in M})
OI = {n: i for i, n in enumerate(OPS)}
MD = ["n", "A", "i", "z", "zx", "zy", "a", "ax", "ay", "ind", "ix", "iy", "r"]
op = np.zeros(256, np.int64) - 1
mode = np.zeros(256, np.int64)
cyc = np.zeros(256, np.int64)
px = np.zeros(256, np.int64)
RMW = {"ASL", "ROL", "LSR", "ROR", "INC", "DEC"}
ST = {"STA", "STX", "STY"}
for n, t in M.items():
    for m, c in t.items():
        op[c] = OI[n]
        mode[c] = MD.index(m)
        k = dict(n=2, A=2, i=2, z=3, zx=4, zy=4, a=4, ax=4, ay=4, ind=5, ix=6, iy=5, r=2)[m]
        if n in RMW and m != "A":
            k = dict(z=5, zx=6, a=6, ax=7)[m]
        if n in ST:
            k = dict(z=3, zx=4, zy=4, a=4, ax=5, ay=5, ix=6, iy=6)[m]
        elif m in ("ax", "ay", "iy") and n not in RMW:
            px[c] = 1
        if n == "JMP" and m == "a":
            k = 3
        k = dict(JSR=6, RTS=6, RTI=6, BRK=7, PHA=3, PHP=3, PLA=4, PLP=4).get(n, k)
        cyc[c] = k
for n, i in OI.items():
    globals()["O_" + n] = i
VR, EX, OA = 65536, 65536 + 0x4000, 65536 + 0x4400  # video memory, ExRAM and sprites live at the end of the cartridge memory array


@nb.njit(cache=True)
def rdm(a, ram, wr, rom, rg):
    if a < 0x2000:
        return ram[a & 0x7FF]
    if a >= 0x8000:
        b = rg[0x14 + ((a >> 13) & 3)]
        s = (a >> 13) & 3
        if s < 3 and not b & 0x80:
            return wr[(b & 7) * 8192 + (a & 0x1FFF)]
        return rom[((b & 0x7F) * 8192 + (a & 0x1FFF)) % rom.shape[0]]
    if a >= 0x6000:
        return a >> 8
    if a == 0x5205:
        return (rg[0x50] * rg[0x51]) & 255
    if a == 0x5206:
        return (rg[0x50] * rg[0x51]) >> 8
    if a == 0x5204:
        return 0x40
    if a == 0x2002:
        v = rg[0x60]
        rg[0x60] = 0
        rg[0x67] = 0
        return v
    if a == 0x4016:
        v = rg[0x71] & 1
        rg[0x71] >>= 1
        return v
    return 0


@nb.njit(cache=True)
def wrm(a, v, ram, wr, rg, log, cy, rom):
    if a < 0x2000:
        ram[a & 0x7FF] = v
    elif a >= 0x8000:
        s = (a >> 13) & 3
        v &= rom[
            ((rg[0x14 + s] & 0x7F) * 8192 + (a & 0x1FFF)) % rom.shape[0]
        ]  # on a real board the ROM itself fights the write: only the AND of the two values gets through
        rg[0x14] = 0x80 | (v * 2)
        rg[0x15] = 0x80 | (v * 2 + 1)
    elif a >= 0x6000:
        pass
    elif 0x5113 <= a <= 0x5117:
        rg[a - 0x5100] = v
    elif a == 0x5205:
        rg[0x50] = v
    elif a == 0x5206:
        rg[0x51] = v
    elif a == 0x2000:
        rg[0x61] = v
    elif a == 0x2001:
        rg[0x64] = v
    elif a == 0x2005:
        rg[0x65 + rg[0x67]] = v
        rg[0x67] ^= 1
    elif a == 0x2006:
        rg[0x62] = (rg[0x62] << 8 | v) & 0x3FFF  # video memory address: two writes, a byte each
    elif a == 0x2007:
        wr[VR + (rg[0x62] & 0x3FFF)] = v
        rg[0x62] = (rg[0x62] + (32 if rg[0x61] & 4 else 1)) & 0x3FFF
        if rg[0x64] & 0x18 and cy - rg[0x68] > rg[0x69]:
            rg[0x69] = cy - rg[0x68]  # the latest write after the start of vblank
    elif 0x5C00 <= a < 0x6000:
        wr[EX + a - 0x5C00] = v
    elif a == 0x4014:
        wr[OA : OA + 256] = ram[v * 256 & 0x7FF : (v * 256 & 0x7FF) + 256]
        rg[0x63] = 1
    elif 0x4000 <= a < 0x4018 and a != 0x4016:
        n = log[0, 1]
        m = log.shape[0] - 1 - n  # sound is logged from the end: cycle, register*256+value
        if m > log[0, 0] + 2:
            log[m, 0] = (a - 0x4000) << 8 | v
            log[m, 1] = cy
            log[0, 1] = n + 1
    elif a == 0x4016:
        rg[0x71] = rg[0x70]
    elif a == 0x401E or a == 0x401F:  # debug port: time stamps and values (on a real NES a write here does nothing)
        n = log[0, 0]
        if n + 1 < log.shape[0]:
            log[n + 1, 0] = v if a == 0x401E else v + 256
            log[n + 1, 1] = cy
            log[0, 0] = n + 1


@nb.njit(cache=True)
def run(st, ram, wr, rom, rg, log, maxc, stop, op, mode, cyc, px):
    """st: A X Y S P PC cycles next_frame. Runs for maxc cycles or until address stop"""
    A, X, Y, SP, P, PC, cy, nf = st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]
    end = cy + maxc
    while cy < end:
        if PC == stop:
            break
        if cy >= nf:
            nf += 29781
            rg[0x60] |= 0x80
            rg[0x68] = cy
            if rg[0x61] & 0x80:
                for v in (PC >> 8, PC & 255, P | 0x20):
                    ram[0x100 + SP] = v
                    SP = (SP - 1) & 255
                P |= 4
                PC = rdm(0xFFFA, ram, wr, rom, rg) | rdm(0xFFFB, ram, wr, rom, rg) << 8
                cy += 7
        if rg[0x63]:
            rg[0x63] = 0
            cy += 513
        c = rdm(PC, ram, wr, rom, rg)
        o = op[c]
        m = mode[c]
        cy += cyc[c]
        PC += 1
        if o < 0:
            st[8] = 1
            PC -= 1
            break
        ea = -1
        if m < 2:
            pass
        elif m == 2 or m == 12:
            ea = PC
            PC += 1
        elif m == 3:
            ea = rdm(PC, ram, wr, rom, rg)
            PC += 1
        elif m == 4:
            ea = (rdm(PC, ram, wr, rom, rg) + X) & 255
            PC += 1
        elif m == 5:
            ea = (rdm(PC, ram, wr, rom, rg) + Y) & 255
            PC += 1
        elif m <= 9:
            ea = rdm(PC, ram, wr, rom, rg) | rdm(PC + 1, ram, wr, rom, rg) << 8
            PC += 2
            if m == 7 or m == 8:
                e2 = (ea + (X if m == 7 else Y)) & 65535
                if px[c] and (e2 ^ ea) & 0xFF00:
                    cy += 1
                ea = e2
            elif m == 9:
                ea = rdm(ea, ram, wr, rom, rg) | rdm((ea & 0xFF00) | ((ea + 1) & 255), ram, wr, rom, rg) << 8
        elif m == 10:
            z = (rdm(PC, ram, wr, rom, rg) + X) & 255
            PC += 1
            ea = ram[z] | ram[(z + 1) & 255] << 8
        elif m == 11:
            z = rdm(PC, ram, wr, rom, rg)
            PC += 1
            e1 = ram[z] | ram[(z + 1) & 255] << 8
            ea = (e1 + Y) & 65535
            if px[c] and (e1 ^ ea) & 0xFF00:
                cy += 1
        r = -1
        if o == O_LDA:
            A = rdm(ea, ram, wr, rom, rg)
            r = A
        elif o == O_STA:
            wrm(ea, A, ram, wr, rg, log, cy, rom)
        elif o == O_ADC or o == O_SBC:
            v = rdm(ea, ram, wr, rom, rg)
            if o == O_SBC:
                v ^= 255
            t = A + v + (P & 1)
            P = (P & ~0x41) | (1 if t > 255 else 0) | (0x40 if (~(A ^ v) & (A ^ t)) & 0x80 else 0)
            A = t & 255
            r = A
        elif o == O_LDX:
            X = rdm(ea, ram, wr, rom, rg)
            r = X
        elif o == O_LDY:
            Y = rdm(ea, ram, wr, rom, rg)
            r = Y
        elif m == 12:
            t = False
            if o == O_BCC:
                t = not P & 1
            elif o == O_BCS:
                t = bool(P & 1)
            elif o == O_BNE:
                t = not P & 2
            elif o == O_BEQ:
                t = bool(P & 2)
            elif o == O_BPL:
                t = not P & 0x80
            elif o == O_BMI:
                t = bool(P & 0x80)
            elif o == O_BVC:
                t = not P & 0x40
            elif o == O_BVS:
                t = bool(P & 0x40)
            if t:
                d = rdm(ea, ram, wr, rom, rg)
                n = (PC + (d - 256 if d > 127 else d)) & 65535
                cy += 2 if (n ^ PC) & 0xFF00 else 1
                PC = n
        elif o == O_STX:
            wrm(ea, X, ram, wr, rg, log, cy, rom)
        elif o == O_STY:
            wrm(ea, Y, ram, wr, rg, log, cy, rom)
        elif o == O_CLC:
            P &= ~1
        elif o == O_SEC:
            P |= 1
        elif o == O_INC:
            r = (rdm(ea, ram, wr, rom, rg) + 1) & 255
            wrm(ea, r, ram, wr, rg, log, cy, rom)
        elif o == O_DEC:
            r = (rdm(ea, ram, wr, rom, rg) - 1) & 255
            wrm(ea, r, ram, wr, rg, log, cy, rom)
        elif o == O_AND:
            A &= rdm(ea, ram, wr, rom, rg)
            r = A
        elif o == O_ORA:
            A |= rdm(ea, ram, wr, rom, rg)
            r = A
        elif o == O_EOR:
            A ^= rdm(ea, ram, wr, rom, rg)
            r = A
        elif o == O_CMP or o == O_CPX or o == O_CPY:
            v = rdm(ea, ram, wr, rom, rg)
            b = A if o == O_CMP else X if o == O_CPX else Y
            P = (P & ~1) | (1 if b >= v else 0)
            r = (b - v) & 255
        elif o == O_ASL or o == O_ROL or o == O_LSR or o == O_ROR:
            v = A if m == 1 else rdm(ea, ram, wr, rom, rg)
            ci = P & 1
            if o == O_ASL:
                n = v << 1
                co = v >> 7
            elif o == O_ROL:
                n = v << 1 | ci
                co = v >> 7
            elif o == O_LSR:
                n = v >> 1
                co = v & 1
            else:
                n = v >> 1 | ci << 7
                co = v & 1
            r = n & 255
            P = (P & ~1) | co
            if m == 1:
                A = r
            else:
                wrm(ea, r, ram, wr, rg, log, cy, rom)
        elif o == O_INX:
            X = (X + 1) & 255
            r = X
        elif o == O_INY:
            Y = (Y + 1) & 255
            r = Y
        elif o == O_DEX:
            X = (X - 1) & 255
            r = X
        elif o == O_DEY:
            Y = (Y - 1) & 255
            r = Y
        elif o == O_TAX:
            X = A
            r = A
        elif o == O_TAY:
            Y = A
            r = A
        elif o == O_TXA:
            A = X
            r = A
        elif o == O_TYA:
            A = Y
            r = A
        elif o == O_TSX:
            X = SP
            r = X
        elif o == O_TXS:
            SP = X
        elif o == O_JMP:
            PC = ea
        elif o == O_JSR:
            n = PC - 1
            ram[0x100 + SP] = n >> 8
            SP = (SP - 1) & 255
            ram[0x100 + SP] = n & 255
            SP = (SP - 1) & 255
            PC = ea
        elif o == O_RTS:
            SP = (SP + 1) & 255
            lo = ram[0x100 + SP]
            SP = (SP + 1) & 255
            PC = ((lo | ram[0x100 + SP] << 8) + 1) & 65535
        elif o == O_RTI:
            SP = (SP + 1) & 255
            P = ram[0x100 + SP] | 0x20
            SP = (SP + 1) & 255
            lo = ram[0x100 + SP]
            SP = (SP + 1) & 255
            PC = lo | ram[0x100 + SP] << 8
        elif o == O_PHA:
            ram[0x100 + SP] = A
            SP = (SP - 1) & 255
        elif o == O_PLA:
            SP = (SP + 1) & 255
            A = ram[0x100 + SP]
            r = A
        elif o == O_PHP:
            ram[0x100 + SP] = P | 0x30
            SP = (SP - 1) & 255
        elif o == O_PLP:
            SP = (SP + 1) & 255
            P = ram[0x100 + SP] | 0x20
        elif o == O_BIT:
            v = rdm(ea, ram, wr, rom, rg)
            P = (P & ~0xC2) | (v & 0xC0) | (0 if A & v else 2)
        elif o == O_SEI:
            P |= 4
        elif o == O_CLI:
            P &= ~4
        elif o == O_CLD:
            P &= ~8
        if r >= 0:
            P = (P & ~0x82) | (r & 0x80) | (2 if r == 0 else 0)
    st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7] = A, X, Y, SP, P, PC, cy, nf


class Emu:
    def __init__(s, rom):
        s.rom = np.frombuffer(bytes(rom), np.uint8).astype(np.int64)
        s.ram = np.zeros(2048, np.int64)
        s.wr = np.zeros(65536 + 0x4000 + 1024 + 256, np.int64)
        s.rg = np.zeros(128, np.int64)
        n = len(s.rom) // 8192
        s.rg[0x14:0x18] = [0x80, 0x81, 0x80 | (n - 2), 0x80 | (n - 1)]
        s.log = np.zeros((200000, 2), np.int64)
        s.st = np.zeros(9, np.int64)
        s.st[3] = 0xFD
        s.st[4] = 0x24
        s.st[7] = 29781
        n = len(s.rom)
        s.st[5] = s.rom[n - 4] | s.rom[n - 3] << 8

    def go(s, maxc, stop=-1):
        run(s.st, s.ram, s.wr, s.rom, s.rg, s.log, maxc, stop, op, mode, cyc, px)
        assert not s.st[8], f"unknown opcode at {s.st[5]:04X}"
        return int(s.st[5])

    def sound(s):
        n = int(s.log[0, 1])
        m = len(s.log) - 1
        L = s.log[m - n + 1 : m + 1][::-1]
        return L[:, 1].copy(), (L[:, 0] >> 8).copy(), (L[:, 0] & 255).copy()

    def snap(s):
        return np.concatenate(
            [s.wr[VR + 0x2000 : VR + 0x2800], s.wr[VR + 0x3F00 : VR + 0x3F20], s.wr[OA : OA + 256], s.rg[[0x61, 0x64, 0x65, 0x66]]]
        ).astype(
            np.uint8
        )  # two tile maps, 32 colors, 64 sprites, mode, mask, scroll

    def call(s, a, maxc=10**8):
        for v in (0xFF, 0xFE):
            s.ram[0x100 + s.st[3]] = v
            s.st[3] = (s.st[3] - 1) & 255  # returns to $FFFF
        s.st[5] = a
        c = s.st[6]
        s.go(maxc, 0xFFFF)
        assert s.st[5] == 0xFFFF, f"did not return, stuck at {s.st[5]:04X}"
        return int(s.st[6] - c)
