# The SLEEP MODE cartridge: mapper 2 (UNROM), 512 KB, only the console's own 2 KB of RAM, no chip on the cartridge that helps with the math. python rom.py net_name -> ../sleep.nes
# 16 KB banks: 0-20 the network, 21-27 the pieces of the pictures (their tails hold wall distances and small things), 28-29 tiles, 30 rules, texts and sound, 31 the program, always visible.
import sys, numpy as np, torch
from asm6502 import Asm
import net6502 as E6, art, sound, rules as PR, quant
from net6502 import PIC
from creature import Z as SZ, spot, feet, F

BUF = 0x300
GB = 30
TOP = art.TOP
UI = art.UI
ZP = "act best arg tt jj hot bk rl rh up ucol nt oamp fr msk ctl scx scy pdirty odirty noppu pad padp tap tapc prs nh sp:2 op:2 oy t0 t1 t2 t3 dli dcn mold last lastfr end age con cf cl seen sx siz dst rule fk flk mood sgn near calm tmpr pin ep:2 sbusy ssl scn mta mtp mdt hyo wdep paus plc mon hum hin hct"
P2 = "palr:32 dep:16 vq:44 em:3 el:3 eh:3 ew:3 mpl:2 mph:2 mdu:2 mno:2 mag:2 mhi:2 nst:1 wasr doors top hist ctr:4 zx zy zl cnt cxx cyy lin dro drc drn"
RM = "tmr tm2 txt loff hx phs gsh fks tdir gss gd dbuf psh frz tries sid sn ask arm asn"  # zeroed at the start of every room
SIG = 0x5F0
B = lambda q: " .byte " + ",".join(str(int(x) & 255) for x in q) + "\n"


def upload(n, c0, cn):
    """dream columns to video memory: 20 tiles per column, no loop counters"""
    o = c0 * 20
    body = "".join(f" LDA buf+{o+r},X\n STA $2007\n" for r in range(20))
    return f""" LDX #0
 LDY #{TOP*32+c0}
ul{n}: LDA nh
 STA $2006
 STY $2006
 INY
{body} TXA
 CLC
 ADC #20
 TAX
 CPX #{cn*20}
 BNE ul{n}
"""


def nmi():
    part = lambda n, c0, cn: f"up{n}:\n{upload(n,c0,cn)} LDA #{c0+cn}\n STA ucol\n INC up\n JMP nmpal\n"
    fc = "".join(f""" LDA nh
 ORA #{(25+r)>>3}
 STA $2006
 LDA #{((25+r)&7)*32+14}
 STA $2006
""" + "".join(f" LDA facet+{r*4+k},X\n STA $2007\n" for k in range(4)) for r in range(4))
    return f"""nmi: PHA
 TXA
 PHA
 TYA
 PHA
 LDA noppu
 BEQ nm1
 JMP nmsnd
nm1: LDA up
 BNE nm2
 JMP nmid
nm2: LDA #$A4
 STA $2000
 LDA nt
 EOR #1
 ASL A
 ASL A
 ORA #$20
 STA nh
 LDA up
 CMP #2
 BEQ up2
 BCC up1
 CMP #3
 BEQ up3
 JMP up4
{part(1,0,9)}{part(2,9,9)}{part(3,18,9)}up4: JSR dma
{upload(4,27,5)}; the face and the door counter go to the hidden page, then the pages swap
 LDA #$A0
 STA $2000
 LDA mood
 ASL A
 ASL A
 ASL A
 ASL A
 TAX
{fc} LDA nh
 ORA #3
 TAY
 LDA d10
 STY $2006
 LDX #60
 STX $2006
 ASL A
 TAX
 LDA digt,X
 STA $2007
 LDA d01
 ASL A
 TAX
 LDA digt,X
 STA $2007
 STY $2006
 LDX #92
 STX $2006
 LDA d10
 ASL A
 TAX
 LDA digt+1,X
 STA $2007
 LDA d01
 ASL A
 TAX
 LDA digt+1,X
 STA $2007
 LDA nt
 EOR #1
 STA nt
 LDA #0
 STA up
 JMP nmfin
nmid: LDA odirty
 BEQ nmi3
 JSR dma
 LDA #0
 STA odirty
nmi3: LDA vq
 BEQ nmpal
 JSR vput
nmpal: LDA pdirty
 BEQ nmfin
 JSR pals
nmfin: BIT $2002
 LDA scx
 STA $2005
 LDA scy
 STA $2005
 LDA nt
 ORA ctl
 STA $2000
 LDA msk
 STA $2001
nmsnd: INC fr
 JSR pads
 LDY #{GB}
 TYA
 STA bkt,Y
 JSR sound
 LDY bk
 TYA
 STA bkt,Y
 PLA
 TAY
 PLA
 TAX
 PLA
irq: RTI
dma: LDA #0
 STA $2003
 LDA oamp
 EOR #1
 STA oamp
 STA $4014
 RTS
pals: LDA #$A0
 STA $2000
 LDA #$3F
 STA $2006
 LDA #0
 STA $2006
 STA pdirty
{''.join(f' LDA palr+{i}{chr(10)} STA $2007{chr(10)}' for i in range(32))} RTS
vput: LDA #$A0
 STA $2000
 LDX #0
vp1: LDY vq,X
 BEQ vp9
 INX
 LDA vq,X
 STA $2006
 INX
 LDA vq,X
 STA $2006
 INX
vp2: LDA vq,X
 STA $2007
 INX
 DEY
 BNE vp2
 BEQ vp1
vp9: STY vq
 RTS
pads: LDA #1
 STA $4016
 LDA #0
 STA $4016
 LDX #8
pd1: LDA $4016
 LSR A
 ROL pad
 DEX
 BNE pd1
 LDA padp
 EOR #$FF
 AND pad
 PHA
 AND #$EF
 BEQ pd2
 INC prs
pd2: PLA
 ORA tap
 STA tap
 LDA pad
 STA padp
 RTS
"""


def paint():
    """two layers of pieces; a slice is redrawn only after its previous look has reached the screen"""
    o = f"""paint: LDA z
 CMP #7
 BNE pn0
pz0: LDA up
 BNE pz0
 TAX
pz1: STA buf,X
 STA buf+256,X
 STA buf+384,X
 INX
 BNE pz1
 RTS
pn0: CLC
 ADC #{PIC}
 JSR setb
"""
    for g in range(8):
        o += f"""pw{g}: LDA up
 BEQ pg{g}
 LDA ucol
 CMP #{4*g+4}
 BCC pw{g}
pg{g}: LDX z+{1+2*g}
 LDA m80l+{16*g},X
 STA p+26
 LDA m80h+{16*g},X
 STA p+27
 LDX z+{2+2*g}
 LDA m80l+{16*g+8},X
 STA p+28
 LDA m80h+{16*g+8},X
 STA p+29
 LDY #79
pa{g}: LDA (p+28),Y
 BNE pb{g}
 LDA (p+26),Y
pb{g}: STA buf+{80*g},Y
 DEY
 BPL pa{g}
"""
    return o + " RTS\n"


def depth():
    """from the words of the picture: how far the wall is in each of the 16 strips, is there a sign, is there a door on a side wall"""
    S = np.load("../data/hold.npz")["S"].tolist()
    o = f"""depth: LDA z
 CMP #7
 BCS de9
 ADC #{PIC}
 JSR setb
; no exit for the first seconds: the dream is put together, but the doors are erased from it (erase.py says why)
 LDA age
 LDX rule
 CMP amin,X
 BCS dpe
"""
    for g in range(8):
        o += f""" LDX z+{2+2*g}
 LDA x8,X
 ORA z+{1+2*g}
 TAX
 LDA $AA00+{64*g},X
 TAX
 AND #7
 STA z+{1+2*g}
 TXA
 LSR A
 LSR A
 LSR A
 STA z+{2+2*g}
"""
    o += "dpe:\n"
    for g in range(8):
        o += f""" LDX z+{2+2*g}
 LDA x8,X
 ORA z+{1+2*g}
 TAX
{f' STA t{g-3}' + chr(10) if g in (3,4) else f' STA t{2+S.index(g)}' + chr(10) if g in S else ''} LDA $A800+{64*g},X
 TAY
 AND #15
 STA dep+{2*g}
 TYA
 LSR A
 LSR A
 LSR A
 LSR A
 STA dep+{2*g+1}
"""
    return o + """ LDX t0
 LDA sgt,X
 LDX t1
 AND sgu,X
 STA t0
; a door on a side wall: one step towards it and it is past the edge of the frame, while the network remembers only what it sees. sid remembers it instead:
; 1 left, 2 right: one cell ahead; 4, 8: next to you; 16, 32: one cell behind (you walked past it); 128: the step was started backwards
 LDY mold
 LDX z
 BEQ dp0
 CPY #0
 BNE de9
 LDA sid
 CPX #4
 BCS dp1
 AND #$7F
 CPX #3
 BNE dp2
 ORA #$80
 BNE dp2
dp1: AND sdk,X
dp2: STA sid
de9: RTS
dp0: LDA t0
 AND #5
 STA sgn
 LDA t0
 AND #2
 STA near
 LDA sid
 CPY #4
 BCS dp4
 CPY #3
 BEQ dp3
 CPY #1
 BNE dp5
; a step back is over: everything behind is next to you again; changed your mind halfway: nothing has changed
 ASL A
 LDA sid
 BCC dp5
 LSR A
 LSR A
 AND #$0C
 BPL dp6
dp3: ASL A
 BCS dp31
 ASL A
 AND #$3C
 BPL dp6
dp31: LDA sid
 BCS dp5
; a turn is over: finished it and the door is in front, turned back and it is still on the side
dp4: AND sdk,Y
dp5: AND #$3C
dp6: STA sid
 LDX t2
 LDA sbl,X
 AND #1
 ORA sid
 STA sid
 LDX t3
 LDA sbl,X
 AND #2
 ORA sid
 STA sid
 RTS
"""


FIX = r"""
reset: SEI
 CLD
 LDX #$40
 STX $4017
 LDX #$FF
 TXS
 INX
 STX $2000
 STX $2001
 STX $4010
 STX $4015
 BIT $2002
rs1: BIT $2002
 BPL rs1
; the signature in memory is intact: this was RESET, not power on
 LDY #1
 LDX #3
rs2: LDA sig,X
 CMP sigt,X
 BEQ rs3
 LDY #0
rs3: DEX
 BPL rs2
 INX
 TXA
rs4: STA $00,X
 STA $100,X
 STA $200,X
 STA $300,X
 STA $400,X
 STA $600,X
 STA $700,X
 CPX #$F0
 BCS rs5
 STA $500,X
rs5: INX
 BNE rs4
 STY wasr
rs6: BIT $2002
 BPL rs6
 LDA #$5A
 STA rl
 LDA #$C3
 STA rh
 LDA #6
 STA oamp
 LDA #$A0
 STA ctl
 LDA #$0F
 STA $4015
 LDA #8
 STA $400F
 LDA #1
 STA noppu
 JSR muz0
 LDX #31
rs7: LDA pal0,X
 STA palr,X
 DEX
 BPL rs7
 LDX #3
 LDA #100
rs8: STA ctr,X
 DEX
 BPL rs8
 LDA #$A0
 STA $2000
 LDA wasr
 BEQ cold
 LDA sig+4
 STA rule
 LDA sig+5
 STA doors
 LDA sig+6
 STA top
 LDA sig+7
 STA rl
; every press of RESET brings it a step closer, two at most
 LDX sig+8
 CPX #2
 BCS rs9
 INC sig+8
rs9: JSR dec2
 LDA #RSTC
 JSR cardx
 JMP game
cold: LDA #0
 STA sig+8
 LDX #3
cl1: LDA sigt,X
 STA sig,X
 DEX
 BPL cl1
 LDA #GB
 JSR setb
 JSR title
 LDA #INTRO
 JSR cardx
 LDA #START
 STA rule
; -- the card with the rule, the room, the door, and so on until you get caught
game: LDA rule
 JSR cardx
roomx: JSR save
 JSR room
 LDA end
 CMP #3
 BEQ gm1
 CMP #1
 BNE lost
 INC doors
 LDA doors
 CMP #100
 BCC gm1
 LDA #99
 STA doors
gm1: JSR dec2
 LDX rule
 INX
 CPX #NR
 BCC gm2
 LDX #0
gm2: STX rule
 JMP game
lost: LDA #GB
 JSR setb
 JSR scare
 LDA doors
 CMP top
 BCC lo1
 STA top
lo1: JSR woke
 LDA #0
 STA doors
 STA sig+8
 JSR dec2
 JMP game
save: LDA rule
 STA sig+4
 LDA doors
 STA sig+5
 LDA top
 STA sig+6
 LDA rl
 STA sig+7
 RTS
cardx: PHA
 LDA #GB
 JSR setb
 PLA
 JMP card
; doors to decimal
dec2: LDA doors
decx: LDX #0
de1: CMP #10
 BCC de2
 SBC #10
 INX
 BNE de1
de2: STX d10
 STA d01
 RTS
room: JSR soff
 LDX #J_dream
 JSR job
 LDX #J_spr
 JSR job
 LDX #J_nt0
 JSR job
 LDX #J_nt1
 JSR job
 LDX #J_exA
 LDA rule
 CMP #8
 BCC rm1
 LDX #J_exB
 CMP #9
 BEQ rm1
 LDX #J_exC
rm1: JSR job
 LDA #GB
 JSR setb
 LDX #15
rm2: LDA pal0+4,X
 STA palr+4,X
 LDA pal0+16,X
 STA palr+16,X
 DEX
 BPL rm2
 JSR rinit
 JSR roam
 LDA #$1E
 JSR son
 LDA fr
 STA lastfr
; -- one picture: button -> network -> rule -> collage -> sprites; 15 times a second
rl0_: LDA tap
 STA tapc
 EOR #$FF
 AND tap
 STA tap
; SELECT jumps to the next room without counting it: for looking around and filming
 LDA tapc
 AND #$20
 BEQ rl0a_
 LDA #3
 STA end
 RTS
rl0a_: LDA tapc
 AND #$10
 BEQ rl1_
 LDA age
 CMP #12
 BCC rl1_
 LDA #GB
 JSR setb
 JSR pause
 LDA end
 BNE rl9_
rl1_: JSR input
 JSR legs
 LDA #0
 STA calm
 LDA z
 STA mold
 BNE rl11_
 LDA age
 CMP #12
 BCC rl11_
 INC calm
 LDA act
 BNE rl11_
; you stand and look at the exit: the dream freezes, otherwise the sign melts while you read it
 LDA sid
 AND #3
 ORA sgn
 ORA near
 BNE rl12_
rl11_: JSR dream
; there can be no exit yet, but the network walked into a door anyway: the dream falls apart and puts itself together again
 LDA z
 CMP #7
 BNE rl12_
 LDA age
 LDX rule
 CMP amin,X
 BCS rl12_
 LDA #GB
 JSR setb
 JSR seedz
rl12_: JSR depth
 LDA #GB
 JSR setb
 JSR rtick
 LDA end
 CMP #2
 BEQ rl9_
 JSR paint
 LDA #GB
 JSR setb
 JSR roam
rl2_: LDA up
 BNE rl2_
rl3_: LDA fr
 SEC
 SBC lastfr
 CMP #4
 BCC rl3_
 LDA fr
 STA lastfr
 INC pics
 LDA #0
 STA ucol
 LDA #1
 STA up
 LDA end
 BEQ rl0_
; went through the door: darkness
 LDX #56
rl8_: JSR wfr
 DEX
 BNE rl8_
rl9_: RTS
; buttons -> action. A short press is remembered until the step is over, a step that has started is always finished
input: LDA tapc
 AND #$0F
 BEQ in1
 STA dbuf
in1: LDA z
 BEQ in4
 CMP #4
 BCS in3
 LDA pad
 AND #$0C
 BNE in7
 LDA last
 CMP #3
 BCC in2
 LDA #1
in2: STA act
 RTS
in3: LDA pad
 AND #3
 BNE in7
 LDA last
 CMP #3
 BCS in2
 LDA #4
 BNE in2
in4: LDA dbuf
 BNE in5
 LDA pad
 AND #$0F
in5: LDX #0
 STX dbuf
in7: TAX
 LDA dirt,X
 STA act
 STA last
 RTS
; bits: 8 up, 4 down, 2 left, 1 right; a turn beats a step
dirt: .byte 0,4,3,3,2,4,3,3,1,4,3,3,1,4,3,3
; legs: they do not walk while it is appearing, but you can turn, otherwise a fast player presses turn for nothing; the invisible one standing right in front does not let you forward (psh: how many pictures you have been pushing against it)
legs: LDA age
 CMP #12
 BCS lg0
; the room is still coming together
 LDA #0
 STA act
 STA dbuf
 RTS
lg0: LDA z
 BNE lg9
 LDA frz
 BEQ lg1
 DEC frz
 LDA act
 CMP #3
 BCS lg1
 LDA #0
 STA act
lg1: LDX #0
 LDA con
 BEQ lg8
 LDA rule
 BEQ lg2
 CMP #5
 BNE lg8
lg2: LDA cl
 BNE lg8
 LDA cf
 CMP #1
 BNE lg8
 LDA act
 CMP #1
 BNE lg8
 LDX psh
 INX
 LDA #0
 STA act
lg8: STX psh
lg9: RTS
; -- loading tiles while the screen is off
soff: LDA up
 BNE soff
 LDA #0
 STA msk
 JSR wfr
 LDA #1
 STA noppu
 LDA #0
 STA scx
 STA scy
 STA nt
 STA txt
 STA vq
 STA odirty
 LDA #$A0
 STA ctl
 LDX #0
 LDA #$F8
so1: STA $600,X
 STA $700,X
 INX
 BNE so1
 LDA oamp
 STA $4014
 RTS
; the screen goes on; A: what to show
son: PHA
 JSR pals
 LDA ctl
 STA $2000
 PLA
 STA msk
 LDA #1
 STA odirty
 LDA #0
 STA noppu
wfr: LDA fr
wf1: CMP fr
 BEQ wf1
 RTS
; X is a job: bank, source page, target page, number of pages
job: LDA bk
 PHA
 LDA jobs,X
 JSR setb
 LDA #$A0
 STA $2000
 BIT $2002
 LDA jobs+2,X
 STA $2006
 LDA #0
 STA $2006
 STA sp
 LDA jobs+1,X
 STA sp+1
 LDA jobs+3,X
 TAX
 LDY #0
jb1: LDA (sp),Y
 STA $2007
 INY
 BNE jb1
 INC sp+1
 DEX
 BNE jb1
; bring the bank back: jobs are also given by code that lives in a switchable bank itself
 PLA
setb: STA bk
 TAY
 STA bkt,Y
 RTS
"""
SOUND = r"""
; -- sound, every frame. Three effect tracks on top of the music; the music is two music boxes, a heart and the hum of the lamps
play: TAY
 LDX efs,Y
 LDA #0
 STA em,X
 LDA efl,Y
 STA el,X
 LDA efh,Y
 STA eh,X
 LDA #1
 STA ew,X
 LDA efm,Y
 STA em,X
 RTS
muz0: LDX #1
mz1: LDA trl,X
 STA mpl,X
 LDA trh,X
 STA mph,X
 LDA #1
 STA mdu,X
 LDA #0
 STA mno,X
 LDA #255
 STA mhi,X
 DEX
 BPL mz1
 LDA #16
 STA mtp
 LDA #0
 STA mdt
 STA mta
 RTS
sound: LDA hin
 BEQ sn1
 INC hct
 LDA hct
 CMP hin
 BCC sn1
 LDA #0
 STA hct
 LDA #S_heart
 JSR play
sn1: LDA #0
 STA sbusy
 LDX #2
sf1: LDA em,X
 BEQ sf9
 ORA sbusy
 STA sbusy
 DEC ew,X
 BNE sf9
 LDA el,X
 STA ep
 LDA eh,X
 STA ep+1
 STX ssl
 LDY #0
 LDA (ep),Y
 INY
 STA scn
sf2: LDA scn
 BEQ sf3
 LDA (ep),Y
 TAX
 INY
 LDA (ep),Y
 STA $4000,X
 INY
 DEC scn
 JMP sf2
sf3: LDA (ep),Y
 INY
 LDX ssl
 STA ew,X
 CMP #0
 BEQ sf5
 TYA
 CLC
 ADC ep
 STA el,X
 LDA ep+1
 ADC #0
 STA eh,X
sf9: DEX
 BPL sf1
 JMP mus
sf5: STA em,X
 LDA #255
 STA mhi
 STA mhi+1
 BNE sf9
mus: LDA sbusy
 AND #8
 BNE mu0
; the hum: noise in short mode, 120 times a second
 LDA hum
 ORA #$30
 STA $400C
 LDA #$87
 STA $400E
mu0: LDA mon
 BNE mu1
 LDX #1
mu01: LDA sbusy
 AND chb,X
 BNE mu02
 LDY chr,X
 LDA #$30
 STA $4000,Y
mu02: DEX
 BPL mu01
 RTS
mu1: LDA mta
 CLC
 ADC mtp
 STA mta
 BCC mu5
 LDX #1
mu2: DEC mdu,X
 BNE mu4
mu3: LDA mpl,X
 STA ep
 LDA mph,X
 STA ep+1
 LDY #0
 LDA (ep),Y
 CMP #255
 BNE mu31
 LDA trl,X
 STA mpl,X
 LDA trh,X
 STA mph,X
 JMP mu3
mu31: STA mno,X
 INY
 LDA (ep),Y
 STA mdu,X
 LDA mpl,X
 CLC
 ADC #2
 STA mpl,X
 LDA mph,X
 ADC #0
 STA mph,X
 LDA dro
 BEQ mu32
; in the rooms the music box plays quieter
 LDA #6
mu32: STA mag,X
 LDA #255
 STA mhi,X
mu4: DEX
 BPL mu2
mu5: LDX #1
mu6: LDA sbusy
 AND chb,X
 BNE mu9
 CPX #1
 BNE mu61
 LDA dro
 BEQ mu61
 JSR drone
 JMP mu9
mu61: LDY mno,X
 BEQ mu8
 STY scn
 LDA mag,X
 CMP #54
 BCS mu7
 INC mag,X
mu7: LSR A
 CPX #1
 BCC mu71
 ADC #27
mu71: TAY
 LDA env,Y
mu72: LDY chr,X
 ORA chd,X
 STA $4000,Y
; pitch: the period plus the detune, close up it also drifts
 LDA fr
 LSR A
 LSR A
 LSR A
 AND #7
 TAY
 LDA mdt
 CMP #4
 BCC mu73
 ADC wob,Y
mu73: LDY scn
 CLC
 ADC nol,Y
 PHA
 LDA noh,Y
 ADC #0
 LDY chr,X
 CMP mhi,X
 BEQ mu74
 STA mhi,X
 ORA #8
 STA $4003,Y
mu74: PLA
 STA $4002,Y
mu9: DEX
 BPL mu6
 RTS
mu8: LDA #0
 BEQ mu72
; the low voice of the rooms: its volume breathes, close up it is louder and creeps upwards while the music box slides down
drone: INC drc
 BNE dn1
 INC drn
dn1: LDA drc
 BPL dn2
 EOR #$FF
dn2: LSR A
 LSR A
 LSR A
 LSR A
 LDY dst
 CPY #4
 BCC dn3
 LSR A
dn3: CLC
 ADC dvl,Y
 ORA #$70
 STA $4004
 LDA drc
 LSR A
 LSR A
 LSR A
 AND #7
 TAY
 LDA wob,Y
 LDY dst
 SEC
 SBC dup,Y
 STA scn
 LDA drn
 AND #7
 TAY
 LDA scn
 BPL dn4
 CLC
 ADC drl,Y
 STA $4006
 LDA drh,Y
 ADC #255
 JMP dn5
dn4: CLC
 ADC drl,Y
 STA $4006
 LDA drh,Y
 ADC #0
dn5: CMP mhi+1
 BEQ dn6
 STA mhi+1
 ORA #8
 STA $4007
dn6: RTS
dvl: .byte 5,5,4,3,2,2,1,1,1
dup: .byte 125,110,90,70,45,20,0,0,0
chb: .byte 1,2
chr: .byte 0,4
chd: .byte $B0,$70
wob: .byte 0,1,3,4,4,3,1,0
; the scream: a sampled voice in the fifth channel
howl: LDA #$0F
 STA $4015
 STA $4010
 LDA #(howls-$C000)//64
 STA $4012
 LDA #hsl
 STA $4013
 LDA #$1F
 STA $4015
 RTS
"""
SCREENS = r"""
; -- title screen
title: JSR soff
 LDX #J_title
 JSR job
 LDX #J_spr
 JSR job
 LDX #J_ntt
 JSR job
 LDA #GB
 JSR setb
 LDX #15
ti1: LDA paltt,X
 STA palr,X
 DEX
 BPL ti1
 JSR muz0
 LDA #1
 STA mon
 LDA #78
 STA zx
 LDA #128
 STA zy
 LDA #$1E
 JSR son
 LDA #0
 STA tap
 STA cnt
 STA seen
ti2: INC cnt
; PRESS START blinks
 LDA cnt
 AND #31
 BNE ti3
 LDA palr+9
 EOR #$3F
 STA palr+9
 STA palr+10
 STA palr+11
 LDA #1
 STA pdirty
; the mouth: breathing in and out
ti3: LDA cnt
 AND #63
 BNE ti5
 LDX #0
 LDA cnt
 AND #64
 BEQ ti4
 LDA #S_snore
 JSR play
 LDX #1
ti4: JSR mouth
; someone is watching from the dark
ti5: LDA cnt
 BNE ti6
 JSR rnd
 AND #3
 TAX
 LDA peex,X
 STA sx
 LDA peey,X
 STA cyy
 LDA #1
 STA seen
ti6: LDA cnt
 CMP #70
 BCC ti7
 LDA #0
 STA seen
ti7: JSR obeg
 LDA seen
 BEQ ti8
 LDA cnt
 CMP #40
 BEQ ti8
 CMP #41
 BEQ ti8
 LDA #2
 STA siz
 LDA cyy
 STA hyo
 LDA #0
 STA wdep
 STA t2
 STY oy
 JSR lste
 LDY oy
 JSR drawc
 LDA #1
 STA seen
ti8: JSR zzz
 JSR oend
 LDA #1
 STA odirty
 JSR wfr
 JSR rnd
 LDA tap
 AND #$10
 BEQ ti2
 LDA #0
 STA tap
 LDA #S_start
 JSR play
 LDX #24
ti9: JSR wfr
 DEX
 BNE ti9
 RTS
peex: .byte 28,226,36,220
peey: .byte 70,96,150,30
; the mouth on the title screen and on the cards: X is the number of a ready-made list of writes
mouth: LDA mol,X
 STA op
 LDA moh,X
 STA op+1
 LDY #0
 LDA (op),Y
 PHA
mo1: INY
 LDA (op),Y
 STA vq,Y
 CPY #MOLEN
 BNE mo1
 PLA
 STA vq
 RTS
; -- a card, letter by letter. A is its number
card: STA cnt
 JSR soff
 LDX #J_card
 JSR job
 LDA #GB
 JSR setb
 BIT $2002
 LDA #$20
 STA $2006
 LDA #0
 STA $2006
 LDX #3
 TAY
ca1: STA $2007
 INY
 BNE ca1
 DEX
 BNE ca1
ca2: STA $2007
 INY
 CPY #$C0
 BNE ca2
 LDX cnt
 LDA cal,X
 STA sp
 LDA cah,X
 STA sp+1
 LDY #0
ca3: LDA (sp),Y
 STA $2007
 INY
 CPY #64
 BNE ca3
 LDX #0
ca4: LDA cfr,X
 BEQ ca5
 STA $2006
 INX
 LDA cfr,X
 STA $2006
 INX
 LDY #4
ca41: LDA cfr,X
 STA $2007
 INX
 DEY
 BNE ca41
 BEQ ca4
ca5: LDX #15
ca6: LDA palc,X
 STA palr,X
 DEX
 BPL ca6
 LDA #1
 STA mon
 LDA #0
 STA dro
 STA hum
 STA hin
 STA tap
 LDA #16
 STA mtp
 LDA #0
 STA mdt
 LDA #$0A
 JSR son
 LDX #16
ca7: JSR wfr
 DEX
 BNE ca7
 LDY #64
; two letters every six frames
ca8: LDA (sp),Y
 CMP #255
 BEQ cb1
 CMP #254
 BNE ca9
 INY
 LDA (sp),Y
 STA cyy
 INY
 LDA (sp),Y
 STA cxx
 INY
 JSR wfr
 JSR wfr
 JSR wfr
 JSR wfr
 BNE ca8
ca9: INY
 STY lin
 TAX
 BEQ cb0
 LDA cyy
 STA vq+1
 STA vq+6
 LDA cxx
 STA vq+2
 ORA #32
 STA vq+7
 LDA gl0,X
 STA vq+3
 LDA gl1,X
 STA vq+4
 LDA gl2,X
 STA vq+8
 LDA gl3,X
 STA vq+9
 LDA #2
 STA vq+5
 LDA #0
 STA vq+10
 LDA #2
 STA vq
 LDA #S_tick
 JSR play
 JSR wfr
 JSR wfr
; it talks in its sleep
 LDA lin
 LSR A
 LDA #2
 ADC #0
 TAX
 JSR mouth
cb0: INC cxx
 INC cxx
 JSR wfr
 LDY lin
 LDA tap
 AND #$90
 BNE ca8
 JSR wfr
 JMP ca8
cb1: LDX #2
 JSR mouth
 LDA #0
 STA tap
 LDX #HOLD
cb2: JSR wfr
 LDA tap
 AND #$9F
 BNE cb3
 DEX
 BNE cb2
cb3: RTS
; -- the scare: silence and darkness, a grin from far away, then a full screen scream
scare: JSR soff
 LDA #S_off
 JSR play
 LDX #J_s1
 JSR job
 LDX #J_s2
 JSR job
 LDX #J_nts1
 JSR job
 LDX #J_nts2
 JSR job
 LDA #GB
 JSR setb
 LDA #0
 JSR spal
 LDX #26
sc1: JSR wfr
 DEX
 BNE sc1
 LDA #$0A
 JSR son
 LDA #S_type
 JSR play
 LDX #15
sc2: JSR wfr
 DEX
 BNE sc2
 LDA #1
 STA nt
 LDA #$B0
 STA ctl
 LDA #S_scream
 JSR play
 JSR howl
 LDA #0
 STA cnt
sc3: JSR wfr
 INC cnt
 LDA cnt
 CMP #64
 BCS sc6
 JSR rnd
 AND #7
 LDX cnt
 CPX #44
 BCC sc4
 LSR A
sc4: STA scy
 JSR rnd
 AND #7
 STA scx
 LDA cnt
 LSR A
 LSR A
 TAX
 LDA flash,X
 JSR spal
 LDA #1
 STA pdirty
 JMP sc3
sc6: LDA #0
 STA msk
 STA scx
 STA scy
 LDX #34
sc7: JSR wfr
 DEX
 BNE sc7
 RTS
flash: .byte 1,0,1,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0
; scare colors into all four palettes
spal: ASL A
 ASL A
 STA t0
 LDX #15
sp_1: TXA
 AND #3
 ORA t0
 TAY
 LDA pals2,Y
 STA palr,X
 DEX
 BPL sp_1
 RTS
; -- it woke up
woke: JSR soff
 LDX #J_wake
 JSR job
 LDX #J_ntw
 JSR job
 LDA #GB
 JSR setb
 LDA doors
 JSR decx
 LDX #$22
 LDY #$32
 JSR wnum
 LDA top
 JSR decx
 LDX #$22
 LDY #$B2
 JSR wnum
 LDX #15
wo1: LDA palw,X
 STA palr,X
 DEX
 BPL wo1
 LDA #S_gasp
 JSR play
 LDA #28
 STA hin
 LDA #0
 STA tap
 STA cnt
 LDA #$0A
 JSR son
wo2: JSR wfr
 INC cnt
 LDA cnt
 CMP #200
 BCS wo4
 CMP #90
 BCS wo3
 LSR A
 LSR A
 AND #1
 STA scx
 JMP wo2
wo3: LDA #44
 STA hin
 LDA #0
 STA scx
 LDA tap
 AND #$9F
 BEQ wo2
wo4: LDA #0
 STA hin
 STA scx
 RTS
; the number d10 d01 in big digits: X, Y is the address
wnum: STX t0
 STY t1
 LDA d10
 JSR wn1
 INC t1
 INC t1
 LDA d01
wn1: ASL A
 ASL A
 TAX
 LDA t0
 STA $2006
 LDA t1
 STA $2006
 LDA wdg,X
 STA $2007
 LDA wdg+1,X
 STA $2007
 LDA t0
 STA $2006
 LDA t1
 CLC
 ADC #32
 STA $2006
 LDA wdg+2,X
 STA $2007
 LDA wdg+3,X
 STA $2007
 RTS
"""


def words():
    """cards: 64 bytes of colors, then lines of [254, address, letters...], 255 ends it"""
    out = []
    for c in PR.CARDS:
        a = np.ones((15, 16), int)
        b = bytearray()
        y0 = 6 - len(c)  # one empty cell between the lines, above the face
        for i, t in enumerate(c):
            x, y = (16 - len(t)) // 2, y0 + i * 2
            o = 0x2000 + y * 64 + x * 2
            b += bytes([254, o >> 8, o & 255])
            k = 0
            for w in t.split(" "):
                if w in PR.RED:
                    a[y, x + k : x + k + len(w)] = 2
                k += len(w) + 1
            b += bytes(art.GL.index(ch) + 1 if ch != " " else 0 for ch in t)
        a[11:13] = 3
        q = np.vstack([a, np.ones((1, 16), int)])
        out.append(
            bytes(
                int(q[r * 2, k * 2] | q[r * 2, k * 2 + 1] << 2 | q[r * 2 + 1, k * 2] << 4 | q[r * 2 + 1, k * 2 + 1] << 6)
                for r in range(8)
                for k in range(8)
            )
            + bytes(b)
            + b"\xff"
        )
        assert len(out[-1]) < 256
    return out


def build(Q, start=0, hold=170, name="collage"):
    G = art.make(name)
    a = Asm()
    D = np.load("../data/depth.npz")
    a.eq(
        h=0,
        p=0x60,
        q=0x60,
        z=0x82,
        buf=BUF,
        sig=SIG,
        GB=GB,
        NR=PR.NR,
        INTRO=PR.INTRO,
        RSTC=PR.RSTC,
        START=start,
        HOLD=hold,
        pics=0x5E0,
        d10=0x5E1,
        d01=0x5E2,
    )
    v = 0x93
    for k in ZP.split():
        n, _, c = k.partition(":")
        a.eq(**{n: v})
        v += int(c or 1)
    assert v <= 256, f"zero page is full: {v}"
    v = 0x200
    for k in P2.split():
        n, _, c = k.partition(":")
        a.eq(**{n: v})
        v += int(c or 1)
    a.eq(room0=v, ROOM0=len(RM.split()))
    for k in RM.split():
        a.eq(**{k: v})
        v += 1
    assert v <= 0x300
    # the network and the pieces
    a.eq(**PR.HARD)
    ER = np.load("../data/erase.npz")["E"]
    E6.tables(a, Q)
    R = G["R"]
    dn = np.minimum(D["N"], 15)
    for k in range(7):
        m = b"".join(bytes(x.tobytes()) for g in range(8) for x in R[k, g])
        assert len(m) == 10240
        m += bytes((int(dn[k, g, i, 0]) | int(dn[k, g, i, 1]) << 4) for g in range(8) for i in range(64)) + ER[k].tobytes()
        a.at(2 * (PIC + k), 0x8000)
        a.raw(m[:8192])
        a.at(2 * (PIC + k) + 1, 0xA000)
        a.raw(m[8192:])
    # tiles
    J = {}
    jb = bytearray()

    def job(nm, bank, src, dst, n):
        J["J_" + nm] = len(jb)
        jb.extend((bank, src >> 8, dst >> 8, n))

    def put(bank, adr, d):
        a.at(2 * bank + (adr >= 0xA000), adr)
        a.raw(d)

    ext = lambda s, c: b"".join(art.spr16(art.inked(ch, c)) for ch in s).ljust(256, b"\0")
    LA, LB = "PAUSERT", "ITWROEHA"
    ex = 120
    assert G["ext"] <= ex
    spr = b"".join(G["pairs"]).ljust(4096, b"\0")
    for nm, bank, src, dst, d in (
        ("dream", 28, 0x8000, 0, G["dream"]),
        ("spr", 28, 0x9000, 0x1000, spr),
        ("card", 28, 0xA000, 0, G["card"]),
        ("title", 28, 0xB000, 0, G["title"]),
        ("s1", 29, 0x8000, 0, G["scare"]),
        ("s2", 29, 0x9000, 0x1000, G["scare2"]),
        ("wake", 29, 0xA000, 0, G["wake"]),
        ("nt0", 29, 0xB000, 0x2000, bytes(G["nt"])),
        ("ntt", 29, 0xB400, 0x2000, bytes(G["nt_title"])),
        ("ntw", 29, 0xB800, 0x2000, bytes(G["nt_wake"])),
        ("nts1", 29, 0xBC00, 0x2000, bytes(G["nt_s1"])),
        ("nts2", 27, 0xB000, 0x2400, bytes(G["nt_s2"])),
        ("exA", 27, 0xB400, 0x1000 + ex * 32, ext(LA, 1)),
        ("exB", 27, 0xB500, 0x1000 + ex * 32, ext(LB, 2)),
        ("exC", 27, 0xB600, 0x1000 + ex * 32, ext(LA, 2)),
    ):  # in the red rooms the letters are white
        job(nm, bank, src, dst, len(d) // 256)
        put(bank, src, d)
    job("nt1", 29, 0xB000, 0x2400, 4)
    a.eq(**J)
    # sound
    S = sound.sounds()
    names = list(S)
    a.eq(**{"S_" + k: i for i, k in enumerate(names)})
    per, tr = sound.notes()
    hw = sound.dmc(sound.scream_wave())
    # the bank with the rules
    T = lambda i: (G["base"][i] * 2) | 1
    L = lambda ch, s: ((ex + s.index(ch)) * 2) | 1
    CL = G["CL"]
    txt = lambda lines, s: B(x for y, x0, st, w in lines for i, ch in enumerate(w) if ch != " " for x in (y, x0 + i * st, L(ch, s))) + B(
        [0]
    )
    lists = [[(dy + TOP * 8 - 1, dx, p * 2 + 1) for dy, dx, p in q] for q in CL]
    eyes = []
    ey = []
    wh = lambda p: sum(
        bin(~x & y & 255).count("1") for t in (0, 16) for x, y in zip(G["pairs"][p][t : t + 8], G["pairs"][p][t + 8 : t + 16])
    )  # one light is out: the line has room for one piece of its eyes, and the first one in the list gets it, so let it be the whitest one and not an empty rim
    for i, q in enumerate(CL):
        i = 0 if i == 1 else i  # the sprites that contain the eyes: they must sit on the same lines
        h = F * 0.94 / SZ[i]
        y0 = int(round(feet(i))) - int(round(h))
        e0, e1 = y0 + h * (0.072 - 0.033), y0 + h * (0.072 + 0.033)
        e = [s for s in q if s[0] < e1 - 0.5 and s[0] + 16 > e0 + 0.5]
        k = [s[0] for s in e]
        b = max(set(k), key=k.count)
        e = sorted([s for s in e if s[0] == b], key=lambda s: -wh(s[2]))
        eyes.append([(dy + TOP * 8 - 1, dx, p * 2 + 1) for dy, dx, p in e])
        ey.append(b + TOP * 8 - 1)
    lst = lambda nm, q: f"{nm}:" + B([len(q)] + [x for s in q for x in s])
    tab = (
        lambda n0, n1, ns: f"{n0}: .byte " + ",".join(f"lo({n})" for n in ns) + f"\n{n1}: .byte " + ",".join(f"hi({n})" for n in ns) + "\n"
    )
    sp = ""
    for m in range(7):
        q = [spot(m, f, l) for f in range(-1, 6) for l in range(-3, 4)]
        q = [s if s and 0 <= round(s[0]) <= 255 else None for s in q]
        sp += f"spt{m}:" + B([int(round(s[0])) if s else 0 for s in q]) + B([s[1] if s else 255 for s in q])
    W = words()
    gl = [[0] * 4] + [G["glyph"][ch] for ch in art.GL]

    def mth(cells):
        return [
            x
            for r in sorted({r for r, _, _ in cells})
            for x in (lambda q: [len(q), 0x20 + (r * 32 + q[0][0] >> 8), (r * 32 + q[0][0]) & 255] + [t for _, t in q])(
                [(c, t) for rr, c, t in cells if rr == r]
            )
        ] + [0]

    T1, T2 = [G[k][:960].reshape(30, 32) for k in ("nt_title", "nt_title2")]
    rs, cs = np.nonzero(T1 != T2)
    mt = [mth([(r, c, int(t[r, c])) for r in range(rs.min(), rs.max() + 1) for c in range(cs.min(), cs.max() + 1)]) for t in (T1, T2)]
    cc = [mth([(22 + r, 14 + k, G["cface"][m][r * 4 + k]) for r in (1, 2, 3) for k in range(4)]) for m in ("in", "out")]
    n = max(map(len, mt + cc))
    assert n <= 44
    mt = [q + [0] * (n - len(q)) for q in mt + cc]
    a.eq(MOLEN=n - 1)
    a.eq(T_ar=T("ar"), T_z0=T("z0"), T_z1=T("z1"), HUDY=231 - int(round(feet(6))) - TOP * 8, EYEH=212 - ey[3], GREYX=PR.NR * 8)
    pal = lambda q: B(x for c in q for x in c)
    W4 = (0x0F, 0x30, 0x30, 0x30)
    RD = (0x0F, 0x16, 0x16, 0x16)
    UIp = art.PAL["ui"]
    a.at(2 * GB, 0x8000)
    a.src(
        PR.CODE
        + SCREENS
        + tab("sptl", "spth", [f"spt{m}" for m in range(7)])
        + sp
        + tab("crl", "crh", [f"cr{i}" for i in range(9)])
        + tab("cel", "ceh", [f"ce{i}" for i in range(9)])
        + "".join(lst(f"cr{i}", q) for i, q in enumerate(lists))
        + "".join(lst(f"ce{i}", q) for i, q in enumerate(eyes))
        + "eyey:"
        + B(ey)
        + tab("sgl", "sgh", [f"sg{fk}_{q}" for fk in (0, 1) for q in range(3, 11)])
        + "".join(lst(f"sg{fk}_{q}", [(y + TOP * 8 - 1, x, T(n)) for y, x, n in G["SL"][q, fk]]) for fk in (0, 1) for q in range(3, 11))
    )
    a.at(2 * GB + 1, 0xA000)
    a.src(
        "rpal:"
        + pal(x for q in PR.PALS for x in q)
        + pal([PR.GREY, (0x0F, 0x06, 0x16, 0x26)])
        + "lord:"
        + B((6, 4, 2, 0, 1, 3, 5, 7))
        + "litx:"
        + B((12, 44, 76, 108, 140, 172, 204, 236))
        + "litt:"
        + B(T(f"l{i}") for i in range(4))
        + tab("txl", "txh", ["tx_0", "tx_1", "tx_2"])
        + "tx_0:"
        + txt([(17, 103, 10, "PAUSE")], LA)
        + "tx_1:"
        + txt([(17, 94, 10, "PRESS")], LA)
        + "askt:"
        + B([L("A", LA), T("al"), T("al"), T("au")])
        + "tx_2:"
        + txt([(17, 89, 10, "IT WROTE"), (33, 109, 10, "THAT")], LB)
        + "paltt:"
        + pal([RD, UIp, W4, W4])
        + "palc:"
        + pal([W4, W4, RD, UIp])
        + "palw:"
        + pal([W4, UIp, W4, W4])
        + "pals2:"
        + pal([(0x0F, 0x30, 0x00, 0x16), (0x16, 0x0F, 0x06, 0x30)])
        + "wdg:"
        + B(x for q in G["wdigit"] for x in q)
        + "".join(f"gl{i}:" + B(q[i] for q in gl) for i in range(4))
        + "cfr:"
        + B(
            x
            for r in range(4)
            for x in [0x20 + ((22 + r) * 32 + 14 >> 8), ((22 + r) * 32 + 14) & 255] + G["cface"]["in"][r * 4 : r * 4 + 4]
        )
        + B([0])
        + tab("mol", "moh", [f"mo_{i}" for i in range(4)])
        + "".join(f"mo_{i}:" + B(q) for i, q in enumerate(mt))
        + tab("cal", "cah", [f"card{i}" for i in range(len(W))])
        + "".join(f"card{i}:" + B(w) for i, w in enumerate(W))
        + "nol:"
        + B(x & 255 for x in per)
        + "noh:"
        + B(x >> 8 for x in per)
        + "drl:"
        + B(x & 255 for x in sound.drone())
        + "drh:"
        + B(x >> 8 for x in sound.drone())
        + "env:"
        + B(sound.ENV)
        + B(sound.EN2)
        + "trk0:"
        + B(tr[0])
        + "trk1:"
        + B(tr[1])
        + "".join(f"sfx_{k}:" + B(S[k][1]) for k in names)
    )
    # the program
    m80 = [0x8000 + i * 80 for i in range(128)]
    sgt, sgu = [[int(D["sign"][j][i]) | 2 * int(D["door"][j][i]) | 4 * int(D["sign3"][j][i]) for i in range(64)] for j in (0, 1)]
    P = art.PAL
    a.at(62, 0xC000)
    a.src(E6.engine() + E6.RND + paint() + depth())
    E6.mul(a)
    a.src(
        "m80l:"
        + B(x & 255 for x in m80)
        + "m80h:"
        + B(x >> 8 for x in m80)
        + "sgt:"
        + B(sgt)
        + "sgu:"
        + B(sgu)
        + "sbl:"
        + B(np.load("../data/hold.npz")["B"])
        + "amin:"
        + B(PR.AMIN)
        + "x8:"
        + B(range(0, 64, 8))
        + "bkt:"
        + B(range(32))
    )
    E6.noises(a)
    a.at(63, 0xE000)
    a.src(
        nmi()
        + FIX
        + SOUND
        + "facet:"
        + B(x for m in art.MOOD[:3] for x in G["face"][m])
        + "digt:"
        + B(x for d in G["digit"] for x in d)
        + "jobs:"
        + B(jb)
        + "pal0:"
        + pal([(0x0F,) * 4, P["ui"], P["led"], P["ui"]])
        + pal(P["sp"])
        + "sigt:"
        + B(b"DRM3")
        + tab("trl", "trh", ["trk0", "trk1"])
        + tab("efl", "efh", ["sfx_" + k for k in names])
        + "efs:"
        + B(S[k][0] for k in names)
        + "efm:"
        + B(S[k][2] for k in names)
        + " .align 64\nhowls:\n"
    )
    a.raw(hw)
    a.eq(hsl=(len(hw) - 1) // 16)
    a.src("howle:")
    a.at(63, 0xFFFA)
    a.src(" .word nmi,reset,irq")
    R = a.build()
    return R, a, G


def nes(R):
    return b"NES\x1a" + bytes([len(R) // 16384, 0, 0x21, 0] + [0] * 8) + bytes(R)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    nm = sys.argv[1]
    Q = quant.ready(nm)
    out = next(
        (x for x in sys.argv[2:] if x.endswith(".nes")), "../sleep.nes"
    )  # to try another difficulty: python rom.py q96 ../data/x.nes S4=9 AMIN=75,90,...
    for x in sys.argv[2:]:
        k, _, y = x.partition("=")
        if k == "AMIN":
            PR.AMIN = tuple(map(int, y.split(",")))
        elif y:
            assert k in PR.HARD, k
            PR.HARD[k] = int(y)
    R, a, G = build(Q)
    print("rules bank", a.used[60], a.used[61], "program", a.used[62], a.used[63], "long branches", a.far, "size", len(R) // 1024, "KB")
    open(out, "wb").write(nes(R))
    import json

    json.dump({k: int(v) for k, v in a.sym.items()}, open(out.replace(".nes", ".sym"), "w"))
