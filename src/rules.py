# The rooms and their rules: texts and code. Lives in its own cartridge bank (30). The one talking is the sleeping console: I is the console, IT is the creature, YOU is the player.
# The network knows nothing about the rules: it only dreams the rooms. The creature is ordinary code; its place is kept in cells relative to the player (cf: ahead, cl: to the right).
CARDS = [
    ("PAUSE", "TO SEE IT.", "IT MOVES ONLY", "IN PAUSE."),
    ("IT HEARS", "YOUR BUTTONS.", "HOLD.", "DON'T TAP."),
    ("SOME EXITS", "ARE FAKE.", "IT CAN'T SPELL."),
    ("IT KNOWS", "WHICH WAY", "YOU WILL TURN."),
    ("WHAT YOU", "DON'T SEE", "DOESN'T EXIST."),
    ("I CAN DRAW", "ONLY 8 LIGHTS.", "IT IS THE 9TH.", "A: PUT ONE OUT"),
    ("IT GOT OUT", "OF THE DREAM.", "HURRY."),
    ("WALK ONLY", "WHILE I SNORE."),
    ("DO NOT PRESS", "WHAT IT ASKS."),
    ("THIS ROOM", "IS SAFE."),
    ("I AM ASLEEP.", "IT IS IN", "MY DREAM.", "FIND THE EXIT."),
    ("RESET", "WON'T WAKE ME.", "IT IS CLOSER."),
]
INTRO, RSTC = 10, 11
NR = 10
# All of the difficulty is here. Counted in pictures, 15 per second. Tuned with player.py: a player with human reactions loses two attempts out of five but gets through every room.
AMIN = (75, 90, 90, 80, 80, 70, 60, 90, 80, 115)  # how long a room has no exit: without this a third of the wins is luck at the start
# fmt: off
HARD=dict(
 P0A=14,P0B=10,                                                                            # 1: on pause, before its first step and between steps (4 frames each)
 F1=8,                                                                                     # 2: how close behind you it stays, in cells
 FAKE=128,T3=80,S3=21,                                                                     # 3: share of fakes out of 256; when it shows up behind you and how long between its steps
 G3=5,                                                                                     # 4: it never backs off further than this many cells; it starts one cell closer
 S4A=5,S4=4,W4=10,                                                                         # 5: before its first step, between steps, how long it stays away
 L5=13,P5=9,S5=6,                                                                          # 6: how long a light stays out, before its first step, between steps
 H6=6,V6=2,                                                                                # 7: how many dots of the way it has already covered; pictures per dot, one more every other time
 Q7=16,GR7=5,S7=10,                                                                        # 8: the shortest silence, how much of its start is forgiven, between its steps in silence
 WA8=8,AC8=14,W8=6,                                                                        # 9: how long the request blinks, how long it is in force, the shortest break
 T9=80,A9=20,S9=12)                                                                        # 10: when it confesses, before its first step, between steps
# fmt: on
RED = {"IT", "8", "NOT", "FAKE.", "A.", "A:", "PAUSE.", "PAUSE", "EXIT.", "RESET", "HURRY."}
# a room: normal colors and the colors when the lamps flicker
PALS = [
    ((0x0F, 0x18, 0x28, 0x38), (0x0F, 0x0F, 0x08, 0x18)),
    ((0x0F, 0x0A, 0x1A, 0x3A), (0x0F, 0x0F, 0x0A, 0x1A)),
    ((0x0F, 0x17, 0x27, 0x37), (0x0F, 0x0F, 0x07, 0x17)),
    ((0x0F, 0x13, 0x23, 0x33), (0x0F, 0x0F, 0x03, 0x13)),
    ((0x0F, 0x00, 0x10, 0x30), (0x0F, 0x0F, 0x00, 0x10)),
    ((0x0F, 0x0F, 0x08, 0x18), (0x0F, 0x0F, 0x0F, 0x08)),
    ((0x0F, 0x18, 0x28, 0x38), (0x0F, 0x0F, 0x08, 0x18)),
    ((0x0F, 0x02, 0x12, 0x32), (0x0F, 0x0F, 0x02, 0x12)),
    ((0x0F, 0x06, 0x16, 0x36), (0x0F, 0x0F, 0x06, 0x16)),
    ((0x0F, 0x15, 0x25, 0x35), (0x0F, 0x0F, 0x06, 0x16)),
]
GREY = (0x0F, 0x0F, 0x00, 0x10)
CODE = r"""
; -- start of a room: the dream puts itself together from random words, in about ten pictures
rinit: LDX #ROOM0-1
 LDA #0
ri1: STA room0,X
 DEX
 BPL ri1
 STA end
 STA age
 STA con
 STA fk
 STA prs
 STA tap
 STA flk
 STA mood
 STA paus
 STA sgn
 STA near
 STA act
 STA last
 STA hot
 JSR seedz
 LDA doors
 CMP #10
 BCC ri3
 INC hot
ri3: LDA #1
 STA mon
 STA dro
 STA hum
 LDA #255
 STA plc
 LDA #104
 STA zx
 LDA #204
 STA zy
 LDA #0
 JSR setpal
 LDX rule
 LDA itmr,X
 STA tmr
 LDA itm2,X
 STA tm2
 LDA #0
 STA cl
 LDA icf,X
 STA cf
 BEQ ri4
 INC con
; after RESET it is closer
 LDY sig+8
 BEQ ri4
ri41: JSR chase
 DEY
 BNE ri41
ri4: LDA rule
 CMP #5
 BNE ri5
 LDA #0
 STA hum
ri5: CMP #3
 BNE ri6
 LDA #G3-1
 SEC
 SBC sig+8
 STA gd
ri6: CMP #6
 BNE ri7
 LDA sig+8
 ASL A
 ASL A
 ASL A
 ASL A
 ADC #H6
 STA hx
ri7: RTS
seedz: LDX #16
ri2: JSR rnd
 AND #7
 STA z,X
 DEX
 BPL ri2
 LDA #0
 STA z
 RTS
itmr: .byte 30,0,T3,0,30,0,0,20,30,T9
itm2: .byte 0,0,0,0,0,45,V6,20,0,0
icf: .byte 0,1-F1,0,0,0,0,0,-4,0,0
; room colors: A is 0 normal, 1 lamps flicker, 2 pause, 3 scary
setpal: CMP plc
 BEQ sp9
 STA plc
 TAY
 CPY #2
 BCS sp2
 LDA rule
 ASL A
 ASL A
 ASL A
 CPY #1
 BNE sp1
 ORA #4
sp1: TAX
 JMP sp3
sp2: LDX #GREYX
 CPY #3
 BNE sp3
 LDX #GREYX+4
sp3: LDA rpal,X
 STA palr
 LDA rpal+1,X
 STA palr+1
 LDA rpal+2,X
 STA palr+2
 LDA rpal+3,X
 STA palr+3
; the creature's rim: invisible in the dark but visible on pause, that is what the pause is for
 LDA kro,Y
 STA palr+19
 LDA #1
 STA pdirty
sp9: RTS
kro: .byte $07,$0F,$10,$0F
; -- every picture: where the creature is, what the rule is doing
rtick: INC age
 BNE rt0
 DEC age
; the longer you are here, the wilder the dream, and doors come up more often too
rt0: LDA age
 CMP #150
 BCC rt01
 LDA #1
 STA hot
rt01: JSR track
 JSR back
; turned or backed off: the sign ahead is not the same one any more
 LDA z
 CMP #4
 BCS rt02
 CMP #3
 BNE rt03
 LDA mold
 BNE rt03
rt02: LDA #0
 STA sgn
rt03:
 LDA z
 CMP #7
 BNE rt1
 LDA fk
 CMP #1
 BNE rt00
 JMP caught
rt00: LDA #1
 STA end
 LDA #0
 STA mon
 STA hin
 LDA #S_door
 JMP play
rt1: LDA age
 CMP #12
 BCC rt12
 BNE rt11
; the dream started with a door or a wall in your face: let it dream something else
 LDA tries
 CMP #4
 BCS rt11
 LDA sid
 AND #3
 ORA sgn
 ORA near
 BNE rt10
 LDA dep+7
 CMP #5
 BCS rt11
rt10: INC tries
 JSR seedz
 LDA #0
 STA age
rt12: LDA #0
 STA prs
 STA tap
 JMP rt9
rt11: LDA con
 BEQ rt3
 LDA cl
 BNE rt3
 LDA cf
 BEQ rt2
 CMP #1
 BNE rt3
 LDA z
 CMP #2
 BCC rt3
 CMP #4
 BCS rt3
rt2: JMP caught
rt3: JSR rgo
rt9: JSR dists
 JSR lamps
; the player's steps
 LDA z
 CMP mold
 BEQ rt99
 CMP #1
 BEQ rt98
 CMP #3
 BNE rt99
rt98: LDA em+1
 BNE rt99
 LDA #S_step
 JSR play
rt99: RTS
rgo: LDA rule
 ASL A
 TAX
 LDA rtab+1,X
 PHA
 LDA rtab,X
 PHA
 RTS
rtab: .word r0-1,r1-1,r2-1,r3-1,r4-1,r5-1,r6-1,r7-1,r8-1,r9-1
; the creature stands still and the player moves: a step is over and it is closer, a turn is over and it is on the side
track: LDA con
 BEQ tr9
 LDA mold
 CMP #3
 BNE tr1
 LDA z
 BNE tr9
 DEC cf
 RTS
tr1: CMP #6
 BNE tr2
 LDA z
 BNE tr9
 LDA cf
 EOR #$FF
 CLC
 ADC #1
 PHA
 LDA cl
 STA cf
 PLA
 STA cl
 RTS
tr2: CMP #0
 BNE tr9
 LDA z
 CMP #3
 BNE tr3
 INC cf
 RTS
tr3: CMP #6
 BNE tr9
 LDA cl
 EOR #$FF
 CLC
 ADC #1
 PHA
 LDA cf
 STA cl
 PLA
 STA cf
tr9: RTS
; in the rooms where it chases you: it is ahead but not visible, so a wall covers it. Then it is not inside the wall but behind you, at the same distance. Without this it caught people from inside a wall, unseen, on the way to the door
; this can only be judged from a picture where the player stood still: there the creature's place and what is drawn agree
back: LDX rule
 LDA bkr,X
 BEQ bk9
 LDA con
 BEQ bk9
 LDA mold
 BNE bk9
 LDA z
 CMP #2
 BCS bk9
 LDA cl
 ORA seen
 BNE bk9
 LDA cf
 BMI bk9
 EOR #$FF
 CLC
 ADC #1
 STA cf
bk9: RTS
bkr: .byte 0,1,1,0,0,0,0,1,0,1
; put the creature ahead, as far as there is light: C=1 means it worked
place: LDA dep+7
 CMP dep+8
 BCC pl1
 LDA dep+8
pl1: LDX #4
 CMP #9
 BCS pl2
 DEX
 CMP #7
 BCS pl2
 RTS
pl2: TXA
 SEC
 SBC sig+8
 CMP #2
 BCS pl3
 LDA #2
pl3: STA cf
 LDA #0
 STA cl
 LDA #1
 STA con
 SEC
 RTS
meet: JSR place
 BCC me9
 LDA #6
 STA frz
 LDA #14
 STA tm2
 LDA #S_sting
 JMP play
me9: RTS
absf: LDA cf
 BPL ab1
 EOR #$FF
 CLC
 ADC #1
ab1: STA t0
 LDA cl
 BPL ab2
 EOR #$FF
 CLC
 ADC #1
ab2: STA t1
 RTS
far: JSR absf
 CLC
 ADC t0
 CMP #7
 RTS
; one step of the creature towards the player
chase: JSR absf
 BEQ ch2
 CMP t0
 BCC ch2
 LDA cl
 BMI ch1
 DEC cl
 RTS
ch1: INC cl
 RTS
ch2: LDA cf
 BEQ ch4
 BMI ch3
 DEC cf
 RTS
ch3: INC cf
ch4: RTS
; a step with a sound; it got to you: the end
stalk: JSR chase
 LDA #S_hstep
 JSR play
 LDA cf
 ORA cl
 BNE st9
 JMP caught
st9: RTS
; the chase: A is pictures between steps. It shows up behind you, four cells away; run far and it meets you from the front. Where signs are being read it only stays behind your back
hunt: PHA
 LDA con
 BNE hu2
 PLA
 DEC tmr
 BNE hu9
 LDA #1
 STA con
 JSR hu0
 LDA #25
 STA tm2
 LDA #S_sting
 JMP play
hu0: LDA #-4
 STA cf
 LDA #0
 STA cl
 RTS
hu2: JSR far
 BCC hu3
 PLA
 LDA rule
 CMP #2
 BEQ hu0
 LDA z
 BNE hu9
 JMP meet
hu3: PLA
 DEC tm2
 BNE hu9
 STA tm2
 JMP stalk
hu9: RTS
vanish: LDA #0
 STA con
 STA frz
 LDA #S_gone
 JMP play
caught: LDA #2
 STA end
 LDA #0
 STA mon
 STA hum
 STA hin
 RTS
; -- 0. visible and moving only on pause
r0: JSR push
 LDA con
 BNE r01
 LDA tmr
 BEQ r00
 DEC tmr
 RTS
r00: LDA z
 BNE r09
 JMP place
r01: JSR far
 BCC r09
 LDA #0
 STA con
 LDA #10
 STA tmr
r09: RTS
; walked into the invisible one: a bump, breath in your face; did not step back and it has you
push: LDA psh
 BEQ pq8
 CMP #1
 BNE pq1
 LDA #2
 STA scy
 LDA #S_bump
 JMP play
pq1: CMP #18
 BCC pq7
 JMP caught
pq7: LDA #0
pq8: STA scy
 RTS
; -- 1. takes a step on every press. While you walk it keeps up: a margin of four cells, enough for several presses in a row
r1: LDA prs
 BEQ r11
 DEC prs
 JSR stalk
 LDA end
 BEQ r1
r19: RTS
r11: LDA mold
 CMP #3
 BNE r19
 LDA z
 BNE r19
 JSR absf
 CLC
 ADC t0
 CMP #F1
 BCC r19
 JMP chase
; -- 2. some of the exits are fake: the letters on the sign are swapped. Right up close you cannot see the letters: step back and read
r2: JSR r2s
 LDA #S3
 JMP hunt
r2s: LDA z
 BNE r22
 LDA sgn
 ORA near
 BEQ r23
 LDA fk
 BNE r29
 LDX #2
 JSR rnd
 CMP #FAKE
 BCS r20
 DEX
r20: STX fk
r29: RTS
r22: CMP #4
 BCC r29
r23: LDA #0
 STA fk
 RTS
; -- 3. guesses your turn; remembers the player's habits until power off
r3: LDA gsh
 BEQ r30
 DEC gsh
r30: LDA mold
 BNE r32
 LDX #0
 LDA z
 CMP #4
 BEQ r31
 INX
 CMP #6
 BNE r39
r31: STX tdir
r39: RTS
r32: LDA z
 BNE r39
 LDA mold
 LDX tdir
 CMP tend,X
 BNE r39
 LDX hist
 LDA ctr,X
 ASL A
 LDA #0
 ROL A
 STA gss
 LDY tdir
 BNE r33
 LDA ctr,X
 SBC #48
 BCS r34
 LDA #0
 BEQ r34
r33: LDA ctr,X
 CLC
 ADC #48
 BCC r34
 LDA #255
r34: STA ctr,X
 LDA hist
 ASL A
 ORA tdir
 AND #3
 STA hist
 LDA #22
 STA gsh
 LDA gss
 CMP tdir
 BNE r36
 DEC gd
 BNE r35
 JMP caught
r35: LDA gd
 STA cf
 LDA #0
 STA cl
 LDA #1
 STA con
 LDA #8
 STA frz
 LDA #S_knew
 JMP play
; guessed wrong: it backs off a step. It does not start from the farthest place: the margin has to be won first
r36: LDA #0
 STA con
 LDA gd
 CMP #G3
 BCS r37
 INC gd
r37: LDA #S_wrong
 JMP play
tend: .byte 6,4
; -- 4. you turned away and it is gone. So is the exit
r4: LDA con
 BNE r42
 LDA tmr
 BEQ r41
 DEC tmr
 RTS
r41: LDA z
 BNE r49
 JSR place
 BCC r49
 JSR near3
 LDA #S4A
 STA tm2
; it gets to you in less than a second, and your legs do not go forward all that time: otherwise you would step into it before you understood what you see
 LDA #S4A+S4+S4
 STA frz
 LDA #S_sting
 JMP play
r42: LDA z
 CMP #5
 BEQ r44
; a wall covered it: not visible means gone. Skip the first picture: it has not been drawn yet
 LDA tm2
 CMP #S4A
 BCS r43
 LDA seen
 BNE r43
r44: JSR vanish
 JSR rnd
 AND #15
 ADC #W4
 STA tmr
r49: RTS
r43: DEC tm2
 BNE r49
 LDA #S4
 JSR fast
 JMP stalk
; -- 5. eight lights, the ninth is it
r5: JSR push
 LDA tapc
 AND #$80
 BEQ r51
 LDA loff
 CMP #8
 BCS r51
 INC loff
 LDA #L5
 STA tmr
 LDA #S_puff
 JSR play
 JSR r5p
r51: LDA loff
 BEQ r52
 DEC tmr
 BNE r59
 LDA #0
 STA loff
; they light up and it takes a step at once
 LDA #2
 STA tm2
 JSR r5p
 LDA #S_relit
 JMP play
; half of the lights are out: the room is gone, only its eyes are left
r5p: LDA loff
 CMP #4
 LDA #0
 ROL A
 JMP setpal
; put it only where its eyes can be seen: in the corridor in front of the player
r52: LDA con
 BEQ r54
 JSR far
 BCC r53
; it is not there for the first three seconds: otherwise it catches you before you work out what button A is for
r54: LDA age
 CMP #45
 BCC r59
 LDA z
 BNE r59
 JSR place
 BCC r59
 LDA #P5
 STA tm2
; no further than three cells: the eyes must be noticeable
near3: LDA cf
 CMP #4
 BCC r55
 DEC cf
r55: RTS
r53: DEC tm2
 BNE r59
 LDA #S5
 JSR fast
 JMP stalk
r59: RTS
; -- 6. it got out of the dream and walks to the sleeping face
r6: DEC tm2
 BNE r69
 LDA hx
 AND #1
 LDX doors
 CPX #10
 BCS r60
 ADC #2
r60: ADC #V6-2
 STA tm2
 INC hx
 LDA hx
 CMP #98
 BCS r61
 AND #7
 BNE r69
 LDA #S_hstep
 JMP play
r61: JMP caught
r69: RTS
; -- 7. you can walk while the console snores. One, two or three snores: there is no way to know in advance; the start of the silence is forgiven
r7: DEC tmr
 BNE r71
 LDA phs
 BEQ r70
 DEC sn
 BNE r72
 LDA #0
 STA phs
 LDA #GR7
 STA sn
 JSR rnd
 AND #15
 ADC #Q7
 STA tmr
 RTS
r70: JSR rnd
 AND #3
 BNE r7a
 LDA #1
r7a: STA sn
 LDA #1
 STA phs
r72: LDA #17
 STA tmr
 LDA #S_snore
 JMP play
r71: LDA phs
 BNE r79
; quiet: now it walks
 LDA #S7
 JSR hunt
 LDA end
 BNE r79
 LDA sn
 BEQ r73
 DEC sn
 RTS
r73: LDA mold
 BNE r79
 LDA z
 BEQ r79
 LDA con
 BNE r75
 JSR place
 BCS r74
 LDX #3
 JSR pl2
r74: LDA #8
 STA frz
 LDA #S_sting
 JMP play
r75: JMP stalk
r79: RTS
; -- 8. it asks you to press: first A, then the buttons you cannot do without. While the request blinks, let go; once it stops blinking, a pressed button gets you caught
; you do not need A to walk, so there is no grace for it: it asked, you pressed, you are caught. When it does not ask, press as much as you like
r8: LDX ask
 BEQ r80
 DEX
 BNE r8a
 LDA tapc
 AND #$80
 BNE r8k
r8a: LDX ask
 JMP r82
r80:
 DEC tmr
 BNE r89
 JSR rnd
 AND #7
 LDX asn
 BNE r81
 LDA #0
r81: TAX
 LDA askr,X
 STA ask
 INC asn
 LDA #0
 STA arm
 LDA #WA8
 STA tmr
 JSR place
 LDA #S_sting
 JMP play
r82: LDA arm
 BEQ r83
 LDA pad
 ORA tapc
 AND askm-1,X
 BNE r8k
r83: DEC tmr
 BNE r89
 LDA arm
 BNE r84
 INC arm
 LDA #AC8
 STA tmr
r89: RTS
r84: LDA #0
 STA ask
 JSR rnd
 AND #15
 ADC #W8
 STA tmr
 LDA con
 BEQ r89
 JMP vanish
r8k: JMP caught
; what it asks for: 1 A, 2 left, 3 right, 4 forward
askr: .byte 1,2,3,4,4,4,2,4
askm: .byte $80,2,1,8
aska: .byte 2,2,$42,2
; -- 9. "this room is safe" was written by it
r9: LDA txt
 BEQ r90
 DEC txt
r90: LDA con
 BNE r92
 DEC tmr
 BNE r99
 LDA #1
 STA con
 STA hot
 LDA #-4
 CLC
 ADC sig+8
 STA cf
 LDA #0
 STA cl
 LDA #50
 STA txt
 LDA #A9
 STA tm2
 LDA #10
 STA frz
 LDA #3
 JSR setpal
 LDA #S_dread
 JMP play
r92: JSR far
 BCC r93
 LDA z
 BNE r99
 JMP meet
r93: DEC tm2
 BNE r99
 LDA #S9
 JSR fast
 JMP stalk
r99: RTS
; the more doors behind you, the faster it is
fast: LDX doors
 CPX #10
 BCC fa1
 SBC #1
fa1: STA tm2
 RTS
; -- distance -> heart, tempo and detune of the lullaby, the sleeper's face
dists: LDX #8
 LDA rule
 CMP #3
 BNE di1
 LDX gd
 BNE di4
di1: CMP #6
 BNE di2
 LDA hx
 LSR A
 LSR A
 LSR A
 LSR A
 EOR #7
 TAX
 JMP di4
di2: LDA con
 BEQ di4
 JSR far
 LDX #8
 CMP #8
 BCS di4
 TAX
di4: STX dst
 LDA dhin,X
 STA hin
 LDA dtmp,X
 STA mtp
 LDA ddet,X
 STA mdt
 LDY #0
 LDA rule
 CMP #7
 BNE di5
 LDY phs
di5: CPX #3
 BCS di6
 LDY #2
di6: STY mood
 CPX #2
 BCS di7
 LDA em+1
 BNE di7
 LDA #S_breath
 JMP play
di7: RTS
dhin: .byte 16,20,27,36,48,64,0,0,0
dtmp: .byte 5,6,7,8,9,10,11,11,11
ddet: .byte 10,8,6,4,2,1,0,0,0
; the lamps flicker now and then
lamps: LDA em+1
 BNE lb9
; once in a while, a sound from far away
 JSR rnd
 BNE lb9
 JSR rnd
 AND #3
 TAX
 LDA ambs,X
 JSR play
lb9: LDA rule
 CMP #5
 BEQ la9
 CMP #9
 BNE la0
 LDA con
 BNE la9
la0: LDA flk
 BNE la1
 JSR rnd
 CMP #2
 BCS la9
 LDA #5
 STA flk
 LDA em+2
 BNE la1
 LDA #S_lamp
 JSR play
la1: DEC flk
 LDA flk
 AND #1
 JMP setpal
la9: RTS
ambs: .byte S_knock,S_creak,S_whisper,S_knock
; -- pause. In the first room this is the only time it walks
pause: LDA up
 BNE pause
 LDA #0
 STA tap
 LDA #1
 STA paus
 LDA #2
 JSR setpal
 LDA #0
 STA mon
 STA hum
 LDA #S_pause
 JSR play
 LDA #P0A
 STA tm2
pu1: JSR roam
 LDA #1
 STA odirty
 LDX #4
pu2: JSR wfr
 DEX
 BNE pu2
 LDA rule
 BNE pu5
 LDA con
 BEQ pu5
 DEC tm2
 BNE pu5
 LDA #P0B
 STA tm2
 JSR stalk
 JSR dists
 LDA end
 BNE pu9
pu5: LDA tap
 AND #$10
 BEQ pu1
 LDA #S_resume
 JSR play
 LDA #1
 STA mon
 STA hum
 LDA #0
 LDX rule
 CPX #9
 BNE pu7
 LDX con
 BEQ pu7
 LDA #3
pu7: JSR setpal
pu9: LDA #0
 STA paus
 STA tap
 STA prs
 LDA fr
 STA lastfr
 RTS
; -- sprites: letters, lights, the creature, the dream
sput: LDA t0
 STA (op),Y
 INY
 LDA t1
 STA (op),Y
 INY
 LDA t2
 STA (op),Y
 INY
 LDA t3
 STA (op),Y
 INY
 RTS
obeg: LDY #0
 STY op
 LDA oamp
 EOR #1
 STA op+1
 RTS
oend: LDA #$F8
oe1: STA (op),Y
 INY
 INY
 INY
 INY
 BNE oe1
 RTS
; where the creature is on the screen: C=1 means in view
spot: LDA cf
 CLC
 ADC #1
 CMP #7
 BCS so9
 TAX
 LDA cl
 CLC
 ADC #3
 CMP #7
 BCS so9
 ADC mul7,X
 STA t0
 LDA z
 CMP #7
 BCS so9
 TAX
 LDA sptl,X
 STA sp
 LDA spth,X
 STA sp+1
 LDY t0
 LDA (sp),Y
 STA sx
 TYA
 ADC #49
 TAY
 LDA (sp),Y
 BMI so9
 STA siz
 SEC
 RTS
so9: CLC
 RTS
mul7: .byte 0,7,14,21,28,35,42
; draw from the list (sp): hyo is the shift down, wdep says whether to hide it behind walls
drawc: STY oy
 LDY #0
 LDA (sp),Y
 STA dcn
 INY
dc1: LDA (sp),Y
 INY
 CLC
 ADC hyo
 STA t0
 LDA (sp),Y
 INY
 BIT t2
 BVC dc2
 EOR #$FF
 SEC
 SBC #7
dc2: STA t3
 LDA (sp),Y
 INY
 STA t1
 STY dli
 LDA t3
 BMI dc3
 CLC
 ADC sx
 BCS dc8
 BCC dc4
dc3: CLC
 ADC sx
 BCC dc8
dc4: CMP #249
 BCS dc8
 STA t3
 LDX wdep
 BEQ dc5
 ADC #4
 LSR A
 LSR A
 LSR A
 LSR A
 TAX
 LDA siz
 CMP dep,X
 BCS dc8
dc5: INC seen
 LDY oy
 JSR sput
 STY oy
dc8: LDY dli
 DEC dcn
 BNE dc1
 LDY oy
 RTS
lstc: LDX siz
 LDA crl,X
 STA sp
 LDA crh,X
 STA sp+1
 RTS
lste: LDX siz
 LDA cel,X
 STA sp
 LDA ceh,X
 STA sp+1
 RTS
; a text made of sprites: X is its number
text: LDA txl,X
 STA sp
 LDA txh,X
 STA sp+1
 STY oy
 LDY #0
tx1: LDA (sp),Y
 BEQ tx9
 STA t0
 INY
 LDA (sp),Y
 STA t3
 INY
 LDA (sp),Y
 STA t1
 INY
 STY dli
 LDY oy
 LDA #2
 STA t2
 JSR sput
 STY oy
 LDY dli
 BNE tx1
tx9: LDY oy
 RTS
roam: JSR obeg
 LDA #0
 STA hyo
 STA seen
 LDA paus
 BEQ ro1
 LDA rule
 CMP #9
 BEQ ro3
 LDX #0
 JSR text
 JMP ro3
ro1: LDA rule
 CMP #8
 BNE ro2
 LDX ask
 BEQ ro3
 LDA arm
 BNE ro11
 LDA fr
 AND #4
 BNE ro3
ro11: LDA askt-1,X
 STA t1
 LDA aska-1,X
 STA t2
 LDA #17
 STA t0
 LDA #154
 STA t3
 JSR sput
 LDX #1
 JSR text
 JMP ro3
ro2: LDA txt
 BEQ ro3
 LDX #2
 JSR text
ro3: LDA rule
 CMP #5
 BNE ro4
 JSR exits
 JMP rolit
ro4: LDA con
 BEQ ro7
 LDA rule
 BNE ro5
 LDA paus
 BEQ ro7
ro5: STY oy
 JSR spot
 LDY oy
 BCC ro7
 STY oy
 JSR lstc
 LDY oy
 LDA #0
 STA t2
 LDX #1
; in the fourth room it stands right in front of your eyes. In the first one the pause shows it even through a wall: the promise is "pause to see it", but it used to stand in a doorway and the pause showed nobody
 LDA rule
 BEQ ro61
 CMP #3
 BNE ro6
ro61: DEX
ro6: STX wdep
 JSR drawc
ro7: JSR exits
 JMP rohud
; letters on the sign ahead: 10 quarters of a cell to the wall, or 6, minus what you have already walked
exits: LDA sgn
 BEQ ex9
 LDA age
 CMP #12
 BCC ex9
 LDX #3
 LDA sgn
 AND #1
 BNE ex1
 LDX #7
ex1: TXA
 SEC
 SBC z
 LDX fk
 CPX #1
 BNE ex2
 ORA #8
ex2: TAX
 LDA sgl,X
 STA sp
 LDA sgh,X
 STA sp+1
 LDA seen
 PHA
 LDA #128
 STA sx
 LDA #2
 STA t2
 LDA #0
 STA wdep
 STA hyo
 JSR drawc
 PLA
 STA seen
ex9: RTS
; the lights hang exactly on the lines of its eyes: the console draws no more than eight sprites per line, and the eyes are the ninth
rolit: STY oy
 LDA con
 BEQ rl0
 JSR spot
 BCC rl0
 INC seen
 LDX siz
 LDA eyey,X
 BNE rl1
rl0: LDA #62
rl1: STA t0
 LDY oy
 LDX #7
rl2: LDA lord,X
 CMP loff
 BCC rl3
 LDA litx,X
 STA t3
 TXA
 ASL A
 ASL A
 ASL A
 ADC fr
 LSR A
 LSR A
 LSR A
 AND #3
 STX dli
 TAX
 LDA litt,X
 STA t1
 LDX dli
 LDA #1
 STA t2
 JSR sput
rl3: DEX
 BPL rl2
 LDA seen
 BEQ rohud
 LDA #0
 STA seen
 STA t2
 STY oy
 JSR lste
 LDY oy
 LDX #1
; right up close the eyes are always visible: it blocks the way, and in a doorway there is no other way to tell
 LDA cl
 BNE rl4
 LDA cf
 CMP #1
 BNE rl4
 DEX
rl4: STX wdep
 JSR drawc
rohud: LDA rule
 CMP #6
 BNE rh2
; it walks along the bottom strip; a step is a mirror image
 LDA hx
 CLC
 ADC #6
 STA sx
 LDX #2
 LDA hx
 AND #8
 BEQ rh1
 LDX #$42
rh1: STX t2
 LDA #6
 STA siz
 LDA #HUDY
 STA hyo
 LDA #0
 STA wdep
 STY oy
 JSR lstc
 LDY oy
 JSR drawc
rh2: LDA rule
 CMP #3
 BNE rh4
 LDA gsh
 BEQ rh4
; what it guessed
 LDA #208
 STA t0
 LDA #T_ar
 STA t1
 LDX #44
 LDA gss
 BNE rh3
 LDX #84
 LDA #$42
 BNE rh31
rh3: LDA #2
rh31: STA t2
 STX t3
 JSR sput
 LDA #64
 STA sx
 LDA #3
 STA siz
 LDA #EYEH
 STA hyo
 LDA #0
 STA wdep
 LDA #2
 STA t2
 STY oy
 JSR lste
 LDY oy
 JSR drawc
rh4: LDA rule
 CMP #7
 BNE rh5
 LDA phs
 BEQ rh9
rh5: JSR zzz
rh9: JMP oend
; the letters of the dream rise from the face
zzz: LDX #1
zz1: TXA
 LSR A
 ROR A
 LSR A
 STA t0
 LDA fr
 LSR A
 CLC
 ADC t0
 AND #127
 STA t1
 LSR A
 LSR A
 LSR A
 STA t0
 LDA zx
 SEC
 SBC t0
 STA t3
 LDA zy
 SBC t0
 STA t0
 LDA #T_z0
 BIT t1
 BVC zz2
 LDA #T_z1
zz2: STA t1
 LDA #3
 STA t2
 JSR sput
 DEX
 BPL zz1
 RTS
"""
