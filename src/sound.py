# Cartridge sound. The lullaby is original, for two music box voices; the closer the creature, the slower and more out of tune it gets (the cartridge does that by itself).
# The hum of the lamps is the noise channel in short mode: at step seven it gives exactly 120 Hz, like a real fluorescent lamp. Effects are ready-made streams of writes to the sound registers.
# python sound.py prints how much space it all takes
import math, numpy as np

CPU = 1789773
NT = {n: i for i, n in enumerate("C C# D D# E F F# G G# A A# B".split())}


def fr(n):
    return 440 * 2 ** ((NT[n[:-1]] + 12 * (int(n[-1]) + 1) - 69) / 12) if isinstance(n, str) else float(n)


class Snd:
    """a score by frames (60 per second) -> a stream of [how many writes, (register, value)..., pause]..., a pause of 0 ends it"""

    def __init__(s):
        s.f = {}
        s.hit = {}
        s.m = 0

    def _s(s, t, r, v, hit=False):
        s.f.setdefault(int(t), {})[r] = int(v) & 255
        s.m |= 1 << (r >> 2)
        s.hit.setdefault(int(t), set()).add(r) if hit else None

    def pul(s, ch, t, d, n, vol, duty=2, env=None, slide=0, vib=0, rate=0.75):
        b = ch * 4
        for k in range(int(d)):
            f = (
                (fr(n[min(k, len(n) - 1)]) if isinstance(n, (list, tuple)) else fr(n))
                * ((1 + slide) ** (k / max(1, d - 1)))
                * (1 + vib * math.sin(k * rate))
            )
            p = max(8, min(2047, round(CPU / (16 * f) - 1)))
            v = (
                vol[min(k, len(vol) - 1)]
                if isinstance(vol, (list, tuple))
                else (vol if env is None else max(0, round(vol * (1 - k / d) ** env)))
            )
            s._s(t + k, b, duty << 6 | 0x30 | v)
            s._s(t + k, b + 2, p & 255)
            s._s(t + k, b + 3, 8 | p >> 8, k == 0)
        s._s(t + d, b, 0x30)

    def tri(s, t, d, n, slide=0, gate=1.0):
        for k in range(int(d)):
            f = fr(n) * ((1 + slide) ** (k / max(1, d - 1)))
            p = max(2, min(2047, round(CPU / (32 * f) - 1)))
            if k < d * gate:
                s._s(t + k, 8, 0xFF)
                s._s(t + k, 10, p & 255)
                s._s(t + k, 11, 8 | p >> 8, k == 0)
            else:
                s._s(t + k, 8, 0x80)
        s._s(t + d, 8, 0x80)

    def noi(s, t, d, per, vol, env=None, mode=0):
        for k in range(int(d)):
            v = (
                vol[min(k, len(vol) - 1)]
                if isinstance(vol, (list, tuple))
                else (vol if env is None else max(0, round(vol * (1 - k / d) ** env)))
            )
            p = per[min(k, len(per) - 1)] if isinstance(per, (list, tuple)) else per
            s._s(t + k, 12, 0x30 | v)
            s._s(t + k, 14, mode << 7 | p)
            s._s(t + k, 15, 8, k == 0)
        s._s(t + d, 12, 0x30)

    def pack(s):
        ev = []
        last = {}
        for t in sorted(s.f):
            w = [(r, v) for r, v in sorted(s.f[t].items()) if r in s.hit.get(t, ()) or last.get(r) != v]
            for r, v in w:
                last[r] = v
            if w or not ev:
                ev.append((t, w))
        if ev[0][0] > 0:
            ev.insert(0, (0, []))
        o = bytearray()
        for i, (t, w) in enumerate(ev):
            o.append(len(w))
            [o.extend(q) for q in w]
            g = (ev[i + 1][0] - t) if i + 1 < len(ev) else 0
            while g > 250:
                o += bytes([250, 0])
                g -= 250
            o.append(g)
        return bytes(o)


def seq(q):
    return [(a.split(":")[0], int(a.split(":")[1])) for a in q.replace("|", " ").split()]


# a bar is six eighths (a waltz); the wrong notes are on purpose: G sharp against D minor, C sharp in the bass
MEL = "D5:2 F5:2 A5:2 | A5:4 G#5:2 | A5:2 F5:2 D5:2 | C#5:6 | E5:2 G5:2 A#5:2 | A5:4 G5:2 | F5:2 E5:2 C#5:2 | D5:6 | D6:4 A5:2 | A#5:4 F5:2 | G5:2 A#5:2 D6:2 | C#6:6 | D6:2 C6:2 G#5:2 | A5:4 F5:2 | E5:2 G5:1 F5:1 C#5:2 | D5:6"
BAS = "D4:2 A4:2 A4:2 | D4:2 A4:2 B4:2 | D4:2 A4:2 A4:2 | A3:2 E4:2 E4:2 | E4:2 A#4:2 A#4:2 | A3:2 E4:2 E4:2 | A3:2 E4:2 G4:2 | D4:2 A4:2 A4:2 | D4:2 F4:2 A4:2 | A#3:2 F4:2 F4:2 | G3:2 D4:2 D4:2 | A3:2 E4:2 E4:2 | D4:2 G#4:2 G#4:2 | D4:2 A4:2 A4:2 | A3:2 E4:2 E4:2 | D4:2 A4:2 -:2"
DRO = "D2 D2 C#2 D2 G#2 D2 D#2 D2".split()  # the low voice of the rooms: half of the notes are out of key on purpose


def drone():
    return [round(CPU / (16 * fr(n)) - 1) for n in DRO]


def notes():
    """note numbers -> periods; 0 is silence"""
    N = sorted({n for n, _ in seq(MEL) + seq(BAS) if n != "-"}, key=fr)
    ix = {"-": 0, **{n: i + 1 for i, n in enumerate(N)}}
    per = [0] + [round(CPU / (16 * fr(n)) - 1) for n in N]
    tr = [bytes(x for n, d in seq(q) for x in (ix[n], d)) + b"\xff" for q in (MEL, BAS)]
    assert sum(d for _, d in seq(MEL)) == sum(d for _, d in seq(BAS))
    return per, tr


ENV = [12, 11, 10, 9, 8, 7, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0]
EN2 = [6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def sounds():
    """name -> (track, stream, channels it takes). Tracks: 0 the heart, 1 steps and breathing, 2 events"""
    S = {}
    rng = np.random.default_rng(3)

    def add(nm, slot, a):
        S[nm] = (slot, a.pack(), a.m)

    a = Snd()
    a.tri(0, 6, 120, slide=-0.62)
    a.tri(12, 5, 98, slide=-0.58)
    add("heart", 0, a)
    a = Snd()
    a.noi(0, 4, [11, 12, 12], [5, 3, 2, 1])
    add("step", 1, a)
    a = Snd()
    a.noi(0, 9, [13, 14, 14, 15], [11, 9, 7, 5, 4, 3, 2, 1])
    add("hstep", 1, a)
    a = Snd()
    a.noi(0, 34, [7, 7, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 7, 7, 8, 8, 9], [0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0])
    a.noi(46, 30, [9, 8, 8, 8, 7, 7, 7, 8, 8, 9, 9, 10], [1, 1, 2, 2, 2, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0])
    add("breath", 1, a)
    a = Snd()
    a.tri(0, 6, 96, slide=-0.5)
    a.noi(0, 4, [13, 14, 14], [10, 6, 3, 1])
    a.noi(9, 30, [8, 7, 7, 6, 6, 6, 5, 5, 5, 6, 6, 6, 7, 7, 8], [1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0])
    add("bump", 1, a)
    a = Snd()
    a.noi(0, 30, [10, 9, 9, 8, 8], [(1, 2, 3, 3, 4, 4)[min(5, k // 4)] if k % 3 else 1 for k in range(30)])
    a.pul(1, 0, 30, [58 + (k % 3) * 7 for k in range(30)], [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 4, 4], 0)
    a.noi(34, 26, [5, 5, 6, 6, 7, 7, 7, 8, 8, 9], [5, 5, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0])
    add("snore", 1, a)
    # from far away: a knock on the wall, a creak, a whisper. Rare and quiet, just so that it never feels calm
    a = Snd()
    [a.noi(t, 4, [12, 13, 13, 14], [v, v - 2, max(0, v - 3), 1]) for t, v in ((0, 6), (12, 5), (24, 6), (62, 4))]
    add("knock", 1, a)
    a = Snd()
    f = []
    w = 260.0
    for k in range(58):
        w *= 1.012 if k % 7 else 0.90
        f.append(w * (1.0 + 0.03 * rng.normal()))
    a.pul(
        1,
        0,
        58,
        f,
        [
            1,
            1,
            2,
            2,
            3,
            3,
            2,
            3,
            3,
            4,
            3,
            2,
            1,
            0,
            0,
            1,
            2,
            3,
            3,
            4,
            4,
            3,
            3,
            4,
            4,
            3,
            2,
            2,
            1,
            0,
            0,
            0,
            1,
            2,
            2,
            3,
            3,
            4,
            4,
            4,
            3,
            3,
            2,
            3,
            3,
            4,
            4,
            3,
            3,
            2,
            2,
            2,
            1,
            1,
            1,
            1,
            1,
            0,
        ],
        0,
    )
    add("creak", 1, a)
    a = Snd()
    a.noi(
        0,
        52,
        [
            4,
            4,
            5,
            5,
            3,
            3,
            4,
            6,
            6,
            5,
            4,
            4,
            3,
            3,
            4,
            5,
            5,
            6,
            4,
            3,
            3,
            4,
            4,
            5,
            6,
            6,
            5,
            4,
            3,
            4,
            4,
            5,
            5,
            3,
            3,
            4,
            6,
            6,
            5,
            4,
            4,
            3,
            3,
            4,
            5,
            5,
            6,
            4,
            3,
            3,
            4,
            4,
        ],
        [
            1,
            2,
            3,
            3,
            2,
            1,
            0,
            1,
            2,
            2,
            1,
            0,
            0,
            1,
            3,
            4,
            3,
            1,
            0,
            2,
            3,
            2,
            1,
            0,
            0,
            0,
            0,
            1,
            2,
            3,
            2,
            1,
            0,
            1,
            3,
            3,
            2,
            1,
            0,
            0,
            1,
            2,
            2,
            3,
            4,
            3,
            2,
            2,
            1,
            1,
            1,
            0,
        ],
    )
    add("whisper", 1, a)
    st = lambda a, t, ns, d, v: [
        a.pul(
            c,
            t,
            d,
            n,
            [v, v, v - 1, v - 1, v - 2, v - 2, v - 3, v - 3] + [max(0, round((v - 3) * (1 - k / (d - 8)))) for k in range(d - 8)],
            1,
            vib=0.018,
            rate=1.9,
        )
        for c, n in enumerate(ns)
    ]
    a = Snd()
    st(a, 0, ("A#5", "B5"), 44, 13)
    a.noi(0, 14, [4, 5, 6, 7, 8, 9], [10, 8, 7, 6, 5, 4, 3, 2, 1])
    a.tri(0, 20, "F2", slide=-0.4)
    add("sting", 2, a)
    a = Snd()
    a.pul(0, 0, 9, "D3", [13, 12, 10, 8, 6, 4, 3, 2, 1], 1)
    a.pul(1, 0, 9, "G#3", [13, 12, 10, 8, 6, 4, 3, 2, 1], 1)
    a.pul(0, 11, 26, "C#3", [14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 4, 3, 3, 2, 2, 1], 1)
    a.pul(1, 11, 26, "G3", [14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 4, 3, 3, 2, 2, 1], 1)
    add("knew", 2, a)
    a = Snd()
    a.pul(1, 0, 14, 620, [7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1], 2, slide=-0.6)
    add("wrong", 2, a)
    a = Snd()
    a.noi(0, 16, [3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 1, 0])
    add("gone", 2, a)
    a = Snd()
    a.noi(0, 2, 1, 12)
    a.noi(2, 3, 3, 5)
    a.pul(1, 0, 2, 2400, 7, 0)
    add("lamp", 2, a)
    a = Snd()
    a.noi(0, 8, [6, 5, 4, 5, 6, 7], [2, 5, 6, 5, 3, 2, 1, 1])
    add("puff", 2, a)
    a = Snd()
    [a.noi(k * 4, 2, 7, [7, 4], None, 1) for k in range(5)]
    a.noi(20, 8, 7, [8, 6, 5, 4, 3, 2, 2, 1], None, 1)
    add("relit", 2, a)
    a = Snd()
    a.pul(1, 0, 12, [1900 * (0.86**k) for k in range(12)], [8, 8, 7, 7, 6, 6, 5, 4, 3, 2, 1], 2)
    a.noi(0, 3, 2, 6)
    add("pause", 2, a)
    a = Snd()
    a.pul(1, 0, 8, [500 * (1.2**k) for k in range(8)], [4, 5, 6, 6, 5, 4, 3, 2], 2)
    add("resume", 2, a)
    a = Snd()
    a.pul(1, 0, 2, [880], 5, 0)
    add("type", 2, a)
    a = Snd()
    f = []
    w = 0.0
    for k in range(34):
        w += rng.normal() * 0.10
        w *= 0.8
        f.append(210 * (1 + 0.9 * (k / 34) ** 2) * 2**w)
    a.pul(0, 0, 34, f, [2, 3, 4, 5, 6, 6, 7, 7, 7, 6, 6, 7, 8, 8, 7, 6, 5, 6, 7, 8, 9, 9, 8, 7, 6, 5, 4, 4, 3, 3, 2, 2, 1, 1], 0)
    a.noi(36, 5, [12, 13, 14], [12, 9, 6, 3, 1])
    a.tri(36, 8, 90, slide=-0.5)
    a.pul(1, 46, 50, "D5", [1, 2, 3, 4, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0], 2)
    a.pul(0, 46, 50, "F#5", [1, 2, 3, 3, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0], 2)
    add("door", 2, a)
    a = Snd()
    a.pul(1, 0, 5, "A5", [8, 7, 5, 3, 1], 2)
    a.pul(1, 6, 14, "D6", [8, 7, 6, 5, 4, 3, 3, 2, 2, 1, 1], 2)
    add("start", 2, a)
    a = Snd()
    a.noi(0, 2, 1, 3)
    add("tick", 1, a)
    # the scream: two voices grinding against each other, pitches jump every frame, noise at full volume. The cartridge adds the sampled voice separately
    a = Snd()
    n = 64
    e = lambda k: 15 if k < 44 else max(0, round(15 * (1 - (k - 44) / 20)))
    base = [900 + 900 * min(1, k / 7) + (260 if k % 4 < 2 else -180) for k in range(n)]
    a.pul(0, 0, n, [b * (1 + 0.05 * rng.normal()) for b in base], [e(k) for k in range(n)], 1)
    a.pul(1, 0, n, [b * 1.06 * (1 + 0.07 * rng.normal()) for b in base], [e(k) for k in range(n)], 0)
    a.noi(0, n, [int(rng.integers(2, 6)) for _ in range(n)], [max(0, e(k) - (k % 3)) for k in range(n)])
    a.tri(0, n, 55, slide=-0.3)
    add("scream", 2, a)
    a = Snd()
    a.noi(0, 16, [8, 7, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 3], [2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 9, 7, 4, 1])
    a.noi(30, 22, [5, 5, 6, 6, 7, 7, 8], [6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1])
    a.noi(62, 14, [7, 6, 6, 5, 5, 4], [2, 3, 4, 5, 6, 6, 6, 5, 3, 1])
    a.noi(88, 24, [6, 6, 7, 7, 8], [5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1])
    add("gasp", 1, a)
    a = Snd()
    st(a, 0, ("D#4", "E4"), 70, 12)
    a.tri(0, 60, "D#2", slide=-0.2)
    a.noi(0, 40, [12, 13, 13, 14], [9, 8, 7, 6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1])
    add("dread", 2, a)
    q = Snd()
    [q._s(0, r, v) for r, v in ((0, 0x30), (4, 0x30), (8, 0x80), (12, 0x30))]
    add("off", 2, q)
    return S


def scream_wave(rate=33144, sec=0.62, seed=4):
    """my own scream for the fifth channel: vocal cords rasping 70 times a second through three resonances of a mouth. Pure math, nobody was recorded"""
    n = int(rate * sec)
    t = np.arange(n) / rate
    rng = np.random.default_rng(seed)
    u = t / sec
    f0 = 520 + 620 * np.minimum(1, u / 0.16) - 260 * np.maximum(0, (u - 0.55) / 0.45)
    f0 = f0 * (1 + 0.045 * np.sin(2 * np.pi * 31 * t) + 0.02 * np.cumsum(rng.normal(size=n)) / np.sqrt(rate))
    ph = np.cumsum(f0) / rate
    x = 2 * (ph % 1) - 1
    x += 0.55 * (2 * ((ph * 1.498) % 1) - 1)
    x *= 0.62 + 0.38 * np.sign(np.sin(2 * np.pi * 72 * t))
    x += rng.normal(size=n) * 0.35
    y = np.zeros(n)
    for fc, bw, g in ((1050, 160, 1.0), (1900, 240, 0.9), (3200, 380, 0.7)):
        r = np.exp(-np.pi * bw / rate)
        a1, a2 = 2 * r * np.cos(2 * np.pi * fc / rate), -r * r
        o = np.zeros(n)
        p = q = 0.0
        for i in range(n):
            v = x[i] * (1 - r) + a1 * p + a2 * q
            o[i] = v
            q = p
            p = v
        y += g * o / np.abs(o).max()
    y = np.tanh(2.4 * y / np.abs(y).max())
    y *= np.minimum(1, t / 0.012) * np.minimum(1, (sec - t) / 0.09)
    return y


def dmc(y):
    """sound -> a one-bit "up/down" stream, the only thing the fifth channel can play"""
    lv = 32
    out = []
    tg = (y * 0.96 + 1) * 63.5
    for v in tg:
        b = 1 if v > lv * 1.0 else 0
        nx = lv + (2 if b else -2)
        lv = nx if 0 <= nx <= 127 else lv
        out.append(b)
    n = len(out) // 8
    n = (n - 1) // 16 * 16 + 1
    return np.packbits(np.array(out[: n * 8], np.uint8).reshape(-1, 8)[:, ::-1], axis=1).ravel().tobytes()


if __name__ == "__main__":
    S = sounds()
    per, tr = notes()
    d = dmc(scream_wave())
    print(
        {k: len(v[1]) for k, v in S.items()},
        "total",
        sum(len(v[1]) for v in S.values()),
        "| lullaby",
        sum(map(len, tr)),
        "| scream",
        len(d),
        "| notes",
        len(per),
    )
