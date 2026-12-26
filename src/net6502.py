# The network on a 6502: how the tables are laid out in banks, and the math itself. No multiplication, only add, compare, pick.
# 16 KB banks: 0-6 "what the picture was" (a bank per moment), 7-20 "what it becomes" (two per moment), 21-27 the pieces of the pictures.
import numpy as np
from net import N, K
from quant import one, two, noise, SDK, SDB

W = 8
OLD, NEW, PIC = 0, 7, 21
TEMP = (0.35, 0.75, 1.2)  # noise: standing still, a normal dream, a hot one


def tables(a, Q):
    """a: the assembler; Q: the network in whole numbers"""
    H = Q["H"]
    assert H == 96
    for k in range(K):
        b = one(Q["U"][k]).reshape(128, 96).tobytes()
        a.at(2 * (OLD + k), 0x8000)
        a.raw(b[:8192])
        a.at(2 * (OLD + k) + 1, 0xA000)
        a.raw(b[8192:])
        a.at(2 * (OLD + k) + 1, 0xB000)
        a.raw(one(Q["A"][k]).tobytes())
        a.at(2 * (OLD + k) + 1, 0xB200)
        a.raw(Q["VK"][k].astype(np.uint8).tobytes())
        for h in (0, 1):  # half of the words in one bank, half in the other: a single bank switch in the middle of a picture
            v = np.zeros((24, 256), np.uint8)
            for j in range(8):
                for g in range(12):
                    v[(g >> 2) * 8 + j, (g & 3) * 64 : (g & 3) * 64 + 64] = Q["V"][k, h * 8 + j, g * 8 : g * 8 + 8].reshape(-1)
            m = v.tobytes() + two(Q["R"][k, h * 8 : h * 8 + 8]).reshape(64, 96).tobytes() + (two(Q["R0"][k]).tobytes() if h == 0 else b"")
            a.at(2 * (NEW + 2 * k + h), 0x8000)
            a.raw(m[:8192])
            a.at(2 * (NEW + 2 * k + h) + 1, 0xA000)
            a.raw(m[8192:])


def mul(a):
    """multiplying by 96, as a ready-made table"""
    m = [0x8000 + i * 96 for i in range(128)]
    r = [0x9800 + i * 96 for i in range(64)]
    by = lambda q: " .byte " + ",".join(str(x) for x in q)
    a.src(
        "\n".join(
            [
                "m96l:",
                by(x & 255 for x in m),
                "m96h:",
                by(x >> 8 for x in m),
                "r96h:",
                by(x >> 8 for x in r),
                "a96l:",
                by((0xB000 + i * 96) & 255 for i in range(5)),
                "a96h:",
                by((0xB000 + i * 96) >> 8 for i in range(5)),
            ]
        )
    )


def noises(a, T=TEMP):
    a.src(" .align 256\nnois:")
    a.raw(b"".join(noise(t, 12, i + 1).tobytes() for i, t in enumerate(T)))


RND = """; a random number: xorshift 7-9-8, low byte
rnd: LDA rh
 LSR A
 LDA rl
 ROR A
 EOR rh
 STA rh
 ROR A
 EOR rl
 STA rl
 EOR rh
 STA rh
 LDA rl
 RTS
"""


def win():
    """one winner stays in every group of eight neurons; q gets the address of its row right away"""
    o = "win:\n"
    for g in range(12):
        b = (g & 3) * 64
        o += f" LDX #{b}\n LDA h+{g*8}\n"
        for j in range(1, 8):
            o += f" CMP h+{g*8+j}\n BPL w{g}_{j}\n LDA h+{g*8+j}\n LDX #{b+j*8}\nw{g}_{j}:\n"
        o += f" STX q+{g*2}\n"
    return o + " RTS\n"


def out(n):
    """eight sums over the twelve winners' rows, random noise on top of each; the largest one stays"""
    s = lambda a: " CLC\n LDA (q+%d),Y\n" % (a * 2) + "".join(f" ADC (q+{(a+i)*2}),Y\n" for i in range(1, 6))
    return f"""out{n}: JSR rnd
 TAX
 LDY #7
 LDA #0
 STA best
o{n}l:
{s(0)} STA tt
{s(6)} ADC tt
 ROR A
 CLC
 ADC nois+{n*256},X
 INX
 CMP best
 BCC o{n}s
 STA best
 STY arg
o{n}s: DEY
 BPL o{n}l
 RTS
"""


def engine():
    ptr = "".join(f" LDX z+{i+1}\n LDA m96l+{8*i},X\n STA p+{2*i}\n LDA m96h+{8*i},X\n STA p+{2*i+1}\n" for i in range(N - 1))
    from net import ORD

    return f"""; -- one frame of the dream: z (17 words) and act (the button) -> new z. hot: 0 a normal dream, 1 a hot one; calm: 1 the previous picture stood still
dream: LDA z
 JSR setb
{ptr} LDX act
 LDA a96l,X
 STA p+32
 LDA a96h,X
 STA p+33
 LDY #95
dr1: CLC
 LDA (p),Y
{''.join(f' ADC (p+{2*i}),Y{chr(10)}' for i in range(1,17))} STA h,Y
 DEY
 BPL dr1
 JSR win
 LDX #11
dr2: LDA qk,X
 STA tt
 TXA
 ASL A
 TAY
 LDA tt
 STA q+1,Y
 DEX
 BPL dr2
 JSR out0
 LDA arg
 STA z
 CMP #7
 BNE dr3
 RTS
dr3: TAX
 LDY hot
 INY
; a sign or a door ahead: a calmer dream, a hot one loses the exit halfway
 LDA sgn
 ORA near
 BNE dr30
; standing still: calmer too, otherwise the walls boil
 CPX #0
 BNE dr31
 LDA calm
 BEQ dr31
dr30: LDY #0
dr31: STY tmpr
; the words that show the exit are held by the cartridge, the network dreams up the rest around them (hold.py says why). pin: a row of the pnw table, 255: nothing to hold
 LDY mold
 LDA near
 BEQ dr30a
; a door right in front: you stepped back to read the sign and the door stays where it was
 CPY #4
 BCS dr30a
 CPX #4
 BCS dr30a
 STX tt
 TYA
 ASL A
 ASL A
 ORA tt
 TAY
 LDA sdb,Y
 TAY
 JMP dr40
dr30a: CPX #4
 BCS dr36
 CPX #0
 BNE dr32
 CPY #4
 BCS dr36
 CPY #3
 BNE dr39
; there was a sign three cells ahead and you are walking towards it
dr32: LDA sgn
 AND #4
 BEQ dr34
 CPX #3
 BNE dr33
 CPY #0
 BEQ dr39
dr33: TXA
 ASL A
 ASL A
 ASL A
 ASL A
 TAY
 JMP dr40
; stepping past a door on a side wall: it slides off the edge of the frame
dr34: LDA sid
 AND #3
 BEQ dr39
 STA tt
 CPX #3
 BEQ dr39
 CPX #0
 BEQ dr39
 DEX
 STX jj
 INX
 CPY jj
 BNE dr39
 TYA
 ASL A
 ASL A
 ORA tt
 TAY
 LDA sdw-1,Y
 TAY
 JMP dr40
; turning to a door that was on the side: it slides in from the edge
dr36: CPY #0
 BEQ dr39
 LDA sid
 AND #12
 BEQ dr39
 CPX #0
 BNE dr37
 AND sdk,Y
 BNE dr39
 LDY #64
 BNE dr40
dr37: CMP #8
 LDA sdl-4,X
 BCC dr38
 LDA sdr-4,X
dr38: TAY
 JMP dr40
dr39: LDY #255
dr40: STY pin
 INY
 BEQ dr41
 LDY #0
 STY tmpr
dr41:
 TXA
 ASL A
 ADC #{NEW}
 JSR setb
 LDA #0
 STA p+24
 LDA #$B0
 STA p+25
 LDY #0
 JSR addb
 LDA #0
 STA jj
; -- sixteen words one at a time: each sees the ones already picked
dr4: LDA jj
 AND #7
 BNE dr6
 LDA jj
 BEQ dr5
 LDX bk
 INX
 TXA
 JSR setb
dr5: LDA #$80
 STA q+1
 STA q+3
 STA q+5
 STA q+7
 LDA #$88
 STA q+9
 STA q+11
 STA q+13
 STA q+15
 LDA #$90
 STA q+17
 STA q+19
 STA q+21
 STA q+23
dr6: JSR win
 LDX tmpr
 BEQ dr60
 DEX
 BEQ dr61
 JSR out2
 JMP dr8
dr60: JSR out0
 JMP dr8
dr61: JSR out1
dr8: LDY jj
 LDA pin
 CMP #255
 BEQ dr80
 ORA jj
 TAX
 LDA pnw,X
 BMI dr80
 STA arg
dr80: LDX ordt,Y
 LDA arg
 STA z,X
 TYA
 AND #7
 ASL A
 ASL A
 ASL A
 ORA arg
 TAX
 LDA m96l,X
 STA p+24
 LDA r96h,X
 STA p+25
 LDY #0
 JSR addb
{''.join(f' INC q+{2*g+1}{chr(10)}' for g in range(12))} INC jj
 LDA jj
 CMP #16
 BEQ dr9
 JMP dr4
dr9: RTS
addb: 
{''.join(f' LDA (p+24),Y{chr(10)} CLC{chr(10)} ADC h+{i}{chr(10)} STA h+{i}{chr(10)} INY{chr(10)}' for i in range(96))} RTS
qk: .byte {','.join(str(0xB2+(g>>2)) for g in range(12))}
ordt: .byte {','.join(map(str,ORD[1:]))}
pnw: .byte {','.join(str(x) for x in np.load('../data/hold.npz')['W'].reshape(-1))}
; what is left of sid when a turn has started (by the new moment) or ended (by the previous one): moments 4, 5, 6 go right, 6, 5, 4 go left
sdk: .byte {','.join(map(str,SDK))}
; rows of pnw: a step past (quarter, half: left, right, both) and a turn (moments 4, 5, 6)
sdw: .byte 144,176,144,255,160,192,160
sdl: .byte 96,80,255
sdb: .byte {','.join(str(x*16&255) if x>=0 else '255' for x in SDB)}
sdr: .byte 255,112,128
{win()}{out(0)}{out(1)}{out(2)}"""
