# A small 6502 assembler: text -> 8 KB banks. Addresses and labels are shared by all banks; zero page addressing is picked when the value is already known.
import re

M = {}  # mnemonic -> {mode: opcode}


def _o(nm, **k):
    M[nm] = k


for n, b in (("ORA", 0), ("AND", 0x20), ("EOR", 0x40), ("ADC", 0x60), ("STA", 0x80), ("LDA", 0xA0), ("CMP", 0xC0), ("SBC", 0xE0)):
    _o(n, ix=b | 1, z=b | 5, i=b | 9, a=b | 0xD, iy=b | 0x11, zx=b | 0x15, ay=b | 0x19, ax=b | 0x1D)
del M["STA"]["i"]
for n, b in (("ASL", 0), ("ROL", 0x20), ("LSR", 0x40), ("ROR", 0x60)):
    _o(n, z=b | 6, A=b | 0xA, a=b | 0xE, zx=b | 0x16, ax=b | 0x1E)
_o("DEC", z=0xC6, a=0xCE, zx=0xD6, ax=0xDE)
_o("INC", z=0xE6, a=0xEE, zx=0xF6, ax=0xFE)
_o("BIT", z=0x24, a=0x2C)
_o("JMP", a=0x4C, ind=0x6C)
_o("JSR", a=0x20)
_o("LDX", i=0xA2, z=0xA6, a=0xAE, zy=0xB6, ay=0xBE)
_o("LDY", i=0xA0, z=0xA4, a=0xAC, zx=0xB4, ax=0xBC)
_o("STX", z=0x86, a=0x8E, zy=0x96)
_o("STY", z=0x84, a=0x8C, zx=0x94)
_o("CPX", i=0xE0, z=0xE4, a=0xEC)
_o("CPY", i=0xC0, z=0xC4, a=0xCC)
for n, c in dict(
    BRK=0,
    PHP=8,
    CLC=0x18,
    PLP=0x28,
    SEC=0x38,
    RTI=0x40,
    PHA=0x48,
    CLI=0x58,
    RTS=0x60,
    PLA=0x68,
    SEI=0x78,
    DEY=0x88,
    TXA=0x8A,
    TYA=0x98,
    TXS=0x9A,
    TAY=0xA8,
    TAX=0xAA,
    CLV=0xB8,
    TSX=0xBA,
    INY=0xC8,
    DEX=0xCA,
    CLD=0xD8,
    INX=0xE8,
    NOP=0xEA,
    SED=0xF8,
).items():
    _o(n, n=c)
for n, c in dict(BPL=0x10, BMI=0x30, BVC=0x50, BVS=0x70, BCC=0x90, BCS=0xB0, BNE=0xD0, BEQ=0xF0).items():
    _o(n, r=c)
SZ = dict(n=1, A=1, i=2, z=2, zx=2, zy=2, ix=2, iy=2, r=2, a=3, ax=3, ay=3, ind=3)


class Asm:
    def __init__(s):
        s.sym = {}
        s.items = []
        s.seg = None
        s.scope = ""

    def at(s, bank, org):
        s.items.append(("seg", bank, org))

    def eq(s, **k):
        s.sym.update(k)

    def raw(s, b):
        s.items.append(("raw", bytes(b)))

    def src(s, text):
        for ln in text.split("\n"):
            ln = re.sub(r";.*", "", ln).strip()
            while ln:
                m = re.match(r"([A-Za-z_@][\w@]*):\s*", ln)
                if m:
                    s.items.append(("lab", m[1]))
                    ln = ln[m.end() :]
                    continue
                if ln.startswith("."):
                    d, _, r = ln.partition(" ")
                    s.items.append((d[1:], [x.strip() for x in s._split(r)]))
                else:
                    op, _, r = ln.partition(" ")
                    s.items.append(("op", op.upper(), r.strip(), ln))
                break

    def _split(s, t):
        o, d, c = [], 0, ""
        for ch in t:
            if ch in "([":
                d += 1
            if ch in ")]":
                d -= 1
            if ch == "," and d == 0:
                o.append(c)
                c = ""
            else:
                c += ch
        return o + [c] if c.strip() else o

    def ev(s, e, final):
        e = re.sub(r"\$([0-9A-Fa-f]+)", r"0x\1", e)
        e = re.sub(r"(^|[^\w.])\.(?=[+-])", r"\1_pc", e)
        e = re.sub(r"@(\w+)", lambda m: f'_L("{m[1]}")', e)
        g = dict(s.sym)
        g["lo"] = lambda v: v & 255
        g["hi"] = lambda v: v >> 8 & 255
        g["_L"] = lambda n: s.sym[s.scope + "@" + n]
        g["bank"] = lambda n: s.bk[n]
        g["_pc"] = s.pc
        g["__builtins__"] = {}
        try:
            return int(eval(e, g))
        except (NameError, KeyError):
            if final:
                raise Exception("unknown: " + e)
            return None

    def build(s):
        L = [i[1] for i in s.items if i[0] == "lab" and i[1][0] != "@"]
        dup = {x for x in L if x in s.sym} | ({x for x in L if L.count(x) > 1} if len(set(L)) < len(L) else set())
        if dup:
            raise Exception(f"name defined twice: {sorted(dup)}")
        s.bk = {}
        sizes = {}
        far = set()
        for ps in range(16):
            banks = {}
            pc = 0
            b = None
            s.scope = ""
            ch = False
            final = ps > 0
            for n, it in enumerate(s.items):
                k = it[0]
                if k == "seg":
                    b, pc = it[1], it[2]
                    org = pc
                    base = banks.setdefault(b, {})
                    continue
                if k == "lab":
                    nm = it[1]
                    if nm[0] == "@":
                        nm = s.scope + nm
                    else:
                        s.scope = nm
                        s.bk[nm] = b
                    if s.sym.get(nm) != pc:
                        s.sym[nm] = pc
                        ch = True
                    continue
                s.pc = pc
                if k == "raw":
                    o = it[1]
                elif k == "byte":
                    o = bytes((s.ev(x, final) or 0) & 255 for x in it[1])
                elif k == "word":
                    o = b"".join(((s.ev(x, final) or 0) & 65535).to_bytes(2, "little") for x in it[1])
                elif k == "res":
                    o = bytes(s.ev(it[1][0], True))
                elif k == "align":
                    a = s.ev(it[1][0], True)
                    o = bytes(-pc % a)
                elif k == "op":
                    op, ar, ln = it[1], it[2], it[3]
                    t = M[op]
                    u = ar.upper()
                    if not ar:
                        md = "A" if "A" in t else "n"
                        v = 0
                    elif u == "A":
                        md = "A"
                        v = 0
                    elif ar[0] == "#":
                        md = "i"
                        v = s.ev(ar[1:], final)
                    elif "r" in t:
                        md = "r"
                        v = s.ev(ar, final)
                        v = 0 if v is None else v - pc - 2
                    elif ar[0] == "(" and u.endswith(",Y"):
                        md = "iy"
                        v = s.ev(ar[: ar.rindex(",")], final)
                    elif ar[0] == "(" and u.endswith(",X)"):
                        md = "ix"
                        v = s.ev(ar[1:-3], final)
                    elif op == "JMP" and ar[0] == "(":
                        md = "ind"
                        v = s.ev(ar, final)
                    else:
                        ix = u[-1].lower() if re.search(r",\s*[XY]$", u) else ""
                        v = s.ev(ar[: ar.rindex(",")] if ix else ar, final)
                        zm, am = "z" + ix, "a" + ix
                        if n not in sizes or sizes[n]:
                            md = zm if (v is not None and v < 256 and zm in t) else am
                            sizes[n] = md == zm
                        else:
                            md = am
                    if md not in t:
                        raise Exception("no such mode: " + ln)
                    v = v or 0
                    if md == "r" and (n in far or final and ps > 1 and not -128 <= v < 128):  # too far: the opposite branch over a JMP
                        if n not in far:
                            far.add(n)
                            ch = True
                        w = (v + pc + 2) & 65535
                        o = bytes([t["r"] ^ 0x20, 3, 0x4C, w & 255, w >> 8])
                        md = None
                    if (
                        md
                        and final
                        and ps > 2
                        and ((md == "r" and not -128 <= v < 128) or (md in ("i", "z", "zx", "zy", "ix", "iy") and not -128 <= v < 256))
                    ):
                        raise Exception(f"{v} does not fit: {ln} @{pc:04X} bank {b}")
                    if md:
                        o = bytes([t[md]]) + (
                            b"" if SZ[md] == 1 else (v & 255).to_bytes(1, "little") if SZ[md] == 2 else (v & 65535).to_bytes(2, "little")
                        )
                for x in o:
                    p = pc & 0x1FFF
                    if p in base and ps > 2:
                        raise Exception(f"overlap: bank {b} address {pc:04X}")
                    base[p] = x
                    pc += 1
                if pc - (org & ~0x1FFF) > 0x2000:
                    raise Exception(f"bank {b} is full: {pc:04X}")
            if not ch and ps > 2:
                break
        else:
            raise Exception("addresses did not settle")
        s.far = len(far)
        s.used = {b: len(d) for b, d in banks.items()}
        N = max(banks) + 1
        R = bytearray(b"\xff" * (N * 8192))
        for b, d in banks.items():
            for p, x in d.items():
                R[b * 8192 + p] = x
        return R
