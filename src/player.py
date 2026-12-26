# A test player that the difficulty was tuned with. It has no eyes, so it "looks" at the screen through the console's memory, but takes only what a person could see or hear,
# and with a human delay. One tick is one console frame, the answer is which buttons to hold. Nobody scripts the defeats: they come from the delay, haste and bad luck.
# python player.py seed -> a run in my emulator; python player.py seed --pipe -> playing in another one (console memory comes in as base64 lines, buttons go out as JSON lines)
import sys, json, collections
import numpy as np

A_, B_, SEL, ST, UP, DN, LT, RT = 1, 2, 4, 8, 16, 32, 64, 128


class Player:
    def __init__(s, S, seed):
        s.S = S
        s.g = np.random.default_rng(seed)
        s.h = collections.deque(maxlen=64)
        s.n = 0
        s.log = []
        s.scr = 0
        s.sc = None
        s.known = set()
        s.title = True
        s.in_room = False
        s.lost = False
        s.done = False
        s.menu_n = 0
        s.at = 999
        s.mk = A_
        s.turns = s.flips = 0
        s.fresh = True
        s.sidd = [0, 0, 0]

    def v(s, k, lag=0):
        h = s.h
        return int(h[max(0, len(h) - 1 - lag)][s.S[k]])

    def sv(s, k, lag=0):
        x = s.v(k, lag)
        return x - 256 if x > 127 else x

    def dep(s, i):
        return int(s.h[-1][s.S["dep"] + i])

    def rnd(s, a, b):
        return int(s.g.integers(a, b + 1))

    def say(s, t):
        s.log.append((s.n, t))

    def tick(s, ram):
        s.h.append(np.array(ram, np.uint8))
        s.n += 1
        sc = (s.v("msk"), s.v("noppu"))
        s.scr = s.scr + 1 if sc == s.sc else 0
        s.sc = sc
        e = s.v("end")
        if s.in_room and e:
            s.in_room = False
            s.lost = e == 2
            s.menu_n = 0
            s.say(f'{"door" if e==1 else "caught"} {s.r}')
            s.done |= e == 1 and s.r == 9
        if sc == (0x0A, 0):
            s.title = False
        return s.room() if sc == (0x1E, 0) and not e and not s.title else s.menu()

    # -- title, cards, scream, waking up. Reads a new rule to the end, skips through a familiar one
    def menu(s):
        if s.sc not in ((0x0A, 0), (0x1E, 0)) or s.sc[0] == 0x1E and not s.title:
            return 0
        if s.scr == 0:
            s.menu_n += 1
            s.mk = A_
            if s.title:
                s.at = s.rnd(190, 230)
                s.mk = ST
            elif s.lost and s.menu_n < 3:
                s.at = 9999 if s.menu_n == 1 else s.rnd(105, 150)  # the scream cannot be skipped; then the console wakes up
            else:
                s.at = s.rnd(75, 115) if s.v("rule") in s.known else s.rnd(240, 290)
        return s.mk if s.at <= s.scr < s.at + 6 else 0

    # -- the room
    def room(s):
        r = s.v("rule")
        if (
            s.v("age") < 13
        ):  # two frames in a row: at 255 the cartridge adds one and takes it away, and for a moment there is a zero in memory in between
            s.fresh |= s.v("age", 1) < 13
            return 0
        if s.fresh:
            s.start(r)
        s.t += 1
        k = s.lights() if r == 5 else 0
        if (
            s.v("con") and s.v("seen") and s.sv("cl") == 0 and s.sv("cf") > 0
        ):  # it showed up ahead: it takes a person almost half a second to understand what they see, and longer when startled
            if s.vis == 0:
                s.rd = max(15, int(26 * np.exp(s.g.normal(0, 0.3))))
            s.vis += 1
            s.nov = 0
        else:
            s.nov += 1
            if s.nov > 3:
                s.vis = 0
        if s.v("paus"):
            return s.look()
        if r == 0 and s.stt > 0 and s.lookt < 0:
            s.stt = 0  # the pause is already off: the finger has left the button
        if r == 0 and s.pausing():
            return s.press()
        return k | s.legs(r)

    def start(s, r):
        s.fresh = False
        s.in_room = True
        s.r = r
        s.known.add(r)
        s.t = 0
        s.go = False
        s.tap = 0
        s.key = 0
        s.wait = s.rnd(12, 36)
        s.tw = -1
        s.side = 0
        s.fwd = 0
        s.lz = 0
        s.plan = s.rnd(3, 7)
        s.sign = s.read = 0
        s.nerve = s.rnd(2, 4)
        s.stt = 0
        s.lookt = 0
        s.T = 50
        s.nextp = s.rnd(130, 220)
        s.calm = 0
        s.mem = False
        s.a = 0
        s.aw = s.rnd(50, 90)
        s.hs = 0
        s.tmax = 90
        s.hurry = s.g.random() < 0.2
        s.dk = s.dv = s.dt = 0
        s.dw = False
        s.qt = -99
        s.rt = 0
        s.vis = s.nov = 0
        s.rd = 26
        s.say(f"room {r}")

    # the first room: the pause shows where it is. Pauses after walking into thin air, and now and then just to check
    def pausing(s):
        if s.stt > 0:
            return True
        s.nextp -= 1
        s.calm -= 1
        if s.calm < 0 and s.v("psh", 9) > 0 and s.v("psh") > 0 or s.nextp <= 0 and s.v("z") == 0 and s.tap == 0:
            s.stt = 26
            s.calm = 60
            s.nextp = s.rnd(330, 520)
            s.tap = 0
            s.tw = -1
            s.go = False
            s.lookt = 0
            return True
        return False

    def press(s):
        s.stt -= 1
        return ST if s.stt > 20 else 0  # holds for five frames, then waits for the pause to kick in: a second press would cancel it

    def look(s):
        if s.lookt >= 0:
            s.lookt += 1
        if s.lookt == 1:
            s.T = s.rnd(38, 58)
            s.stt = 0
            s.eye = False
        if s.stt > 0:
            return s.press()
        if s.lookt > 0 and not s.eye and s.v("seen", 12) > 0 and s.lookt > 12:
            s.eye = s.mem = True
            s.T = s.lookt + int(28 * np.exp(s.g.normal(0, 0.4)))  # usually half a second, but a startled person can take twice as long
        if s.lookt > s.T:
            s.stt = 26
            s.wait = s.rnd(4, 12)
            s.lookt = -1
            s.calm = 60
            s.go = False
        return 0

    # the sixth: all eight are lit, puts one out again, on the move
    def lights(s):
        if s.a > 0:
            s.a -= 1
            return A_ if s.a > 1 else 0
        if s.v("loff", 10) == 0 and s.t > 60:
            s.aw = min(s.aw, s.rnd(8, 26))
        s.aw -= 1
        if s.aw <= 0:
            s.a = 7
            s.aw = s.rnd(70, 130)
        return 0

    def turn(s):
        g = s.g
        L, R = (np.mean([s.dep(i) for i in q]) for q in (range(4), range(12, 16)))
        if s.r != 3 and s.side and s.fwd == 0:
            d = s.side  # still a wall: keeps turning the same way
        elif s.r != 3 and abs(L - R) > 1 and g.random() < 0.8:
            d = LT if L > R else RT  # towards the side with more room
        else:
            d = LT if g.random() < 0.5 else RT
        s.turns += 1
        s.flips += s.side != 0 and d != s.side and s.fwd == 0
        s.side = d
        s.fwd = 0
        s.key = d
        s.tap = s.rnd(5, 8)
        s.tw = 0
        s.plan = s.rnd(3, 7) if s.r != 6 else s.rnd(4, 9)
        s.go = False

    # a door on a side wall is visible only on approach: noticed it, pressed turn a quarter of a second later. Too late, walked past it: goes back a step
    def aside(s, z, sd, r):
        a, b, c = (1, 4, 16) if s.dv == LT else (2, 8, 32)
        back = sd & 128
        if z == 0 and sd & b or 0 < z < 4 and sd & (c if back else a):
            s.key = s.dv
            s.tap = s.rnd(5, 8)
            s.tw = 0
            s.side = s.dv
            s.fwd = 0
            s.go = False
            s.dv = 0
            s.dw = True
            s.sidd[0] += 1
            return s.key
        if z == 0 and sd & a:
            s.go = True
            return UP
        if z == 0 and sd & c and r != 1:
            s.go = False
            s.sidd[2] += 1
            return DN
        if 0 < z < 4:
            return DN if back else 0
        s.dv = 0
        return 0

    def legs(s, r):
        v = s.v
        z, m = v("z"), v("mold")
        up = UP if r == 1 else 0
        sd = v("sid")
        if s.dt > 0:
            s.dt -= 1
            if s.dt == 0:
                s.dv = s.dk
        elif z == 0 and sd & 3 and not s.dv:
            s.dk = LT if sd & 1 else RT
            s.dt = s.rnd(9, 17)
        if r == 7:  # walking is fine while it snores. Each snore lasts a bit over a second, and nobody knows if there will be another
            new = v("phs", 12) > 0 and v("tmr", 12) == 17 and v("tmr", 13) != 17
            s.hs = 1 if new else s.hs + 1 if s.hs else 0
            if new:
                s.tmax = int(s.g.normal(50, 9))
        ex = (v("sgn") or v("near")) and (v("sgn", 5) or v("near", 5) or z)
        if r == 2 and ex and v("sgn") and s.sign in (0, 2):
            s.sign = 1
            s.read = s.rnd(20, 46)
            s.say(("EIXT" if v("fk") == 1 else "EXIT") + (", reads it on the move" if s.hurry else ""))
        if r == 2 and ex and not v("sgn") and v("near") and s.sign == 0 and z == 0:
            s.sign = 3 if s.hurry else 2
            s.say("door up close, no letters visible: " + ("goes in anyway" if s.hurry else "steps back to read"))
        if r == 8:  # it asks for a button: noticed it, let go of everything and waits until it stops
            if v("ask"):
                s.qt = max(s.qt, 0) + 1
            else:
                s.qt = min(s.qt, 0) - 1
            if s.qt == 1:
                s.rt = max(15, int(s.g.normal(27, 7)))
            if s.qt >= s.rt or 0 > s.qt > -9:
                s.tap = 0
                s.go = False
                return 0
        if s.read > 0:
            s.read -= 1
        if s.tap > 0:
            s.tap -= 1
            return s.key | up
        if s.tw >= 0:  # turned: waits for the view to settle
            s.tw += 1
            if z > 3:
                s.tw = 100
            if s.tw < 14 or z or m:
                return up
            s.tw = -1
            s.wait = 0 if r == 1 else s.rnd(0, 7)
            s.dt = s.dv = 0
            s.sidd[1] += s.dw and v("near") > 0
            s.dw = False
        if s.wait > 0:
            s.wait -= 1
            return up
        if z and sd & 128:
            s.lz = z
            return up  # backing off: waits for the step to end
        if z == 3 and s.lz != 3 and s.go:
            s.fwd += 1
        s.lz = z
        if z in (1, 2) or z > 3 or z == 0 and m:
            return UP if s.go else up  # nothing to decide in the middle of a step
        free = min(s.dep(7), s.dep(8)) >= 2
        cf, cl = s.sv("cf"), s.sv("cl")
        s.mem = s.mem and v("con") > 0
        if r == 7 and not 0 < s.hs < s.tmax:
            s.go = False
            return 0
        near = {0: 4, 1: 2, 2: 3, 3: 3, 4: s.nerve, 5: 3, 7: s.nerve, 9: 4}.get(r, 0)
        if (
            v("con") and (s.mem or s.vis >= s.rd) and cl == 0 and 0 < cf <= near + (z == 3)
        ):  # it is ahead: turn away. The step is almost over while the cell in memory is still the old one: the eye already sees it closer
            s.go = False
            if z == 0:
                s.nerve = s.rnd(2, 4)
                s.turn()
            return up
        if v("frz"):
            s.go = False
            return up
        if s.dv and not ex:
            return s.aside(z, sd, r) | up
        if ex:
            if r == 2 and s.sign == 2:
                s.go = False
                return (
                    DN if z == 0 else 0
                )  # decided to step back: does not change its mind mid step; the "backing off" flag shows up in memory two frames after the step itself
            if r == 2 and s.sign == 1 and (s.read > 0 and not s.hurry or s.read == 0 and v("fk") == 1):
                s.go = False
                if s.read == 0 and z == 0:
                    s.sign = 0
                    s.hurry = s.g.random() < 0.2
                    s.turn()
                return 0
            s.go = True
            return UP
        if z == 0:
            s.sign = 0
        if not free or z == 0 and s.fwd >= s.plan and r != 1:
            s.go = False
            if z == 0:
                s.turn()
            return up
        s.go = True
        return UP


# -- a run in my own emulator
def sim(seed, limit=60 * 60 * 14, lag=2):
    from screen import Play

    R = open("../sleep.nes", "rb").read()[16:]
    S = json.load(open("../sleep.sym"))
    p = Play(R, S)
    I = Player(S, seed)
    q = collections.deque([0] * lag)
    p.go(20 + seed % 50)
    while p.n < limit and not I.done:
        q.append(I.tick(p.e.ram))
        p.go(1, q.popleft())
    return I, p


def rooms(log):
    o = []
    a = None
    for n, t in log:
        w = t.split()
        if w[0] == "room":
            a = (int(w[1]), n)
        elif w[0] in ("door", "caught") and w[1].isdigit():
            o.append(
                (a[0], w[0] == "door", round((n - a[1]) / 60, 1), a[1], n)
            )  # "door up close..." is reading a sign, not a finished room
    return o


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    seed = int(sys.argv[1])
    if "--pipe" in sys.argv:
        import base64

        S = json.load(open("../sleep.sym"))
        I = Player(S, seed)
        L = 0
        H = collections.deque(maxlen=90)
        F = open(f"../data/blackbox_{seed}.txt", "w", encoding="utf-8")
        N = "mold con cf cl seen paus psh loff phs ask arm sgn near fk gd gsh hx prs frz".split()
        for line in sys.stdin:
            k = I.tick(np.frombuffer(base64.b64decode(line), np.uint8))
            new = I.log[L:]
            L = len(I.log)
            print(json.dumps(dict(k=k, log=new, done=I.done)), flush=True)
            q = (
                k,
                *(I.sv(x) if x in ("cf", "cl") else I.v(x) for x in N),
            )  # the black box: why it got caught can only be seen from the last seconds
            if not H or H[-1][1] != q:
                H.append((I.n, q))
            for n, t in new:
                if t.startswith("caught"):
                    print(
                        f"== {t}, frame {n}",
                        *(f"{(m-n)/60:+.2f} buttons {x[0]} " + " ".join(f"{c}={y}" for c, y in zip(N, x[1:]) if y) for m, x in H),
                        sep="\n",
                        file=F,
                        flush=True,
                    )
    else:
        I, p = sim(seed)
        T = rooms(I.log)
        print(
            f"seed {seed}: {p.n/60:.0f} s, finished {I.done}, turned to a side door {I.sidd[0]}, it was there {I.sidd[1]}, went back {I.sidd[2]}, defeats {sum(not x[1] for x in T)}, turns {I.turns}, dithering {I.flips}; "
            + " ".join(f'{r}:{"door" if e else "CAUGHT"} {t}' for r, e, t, _, _ in T)
        )
