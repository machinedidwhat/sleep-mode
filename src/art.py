# All the art on the cartridge. Picture memory (8 KB) is different for every screen: dream, card, title, scare, waking up; it is reloaded while the screen is black.
# In the dream 48 tiles are the cloud, the face and the counter, 208 are the rooms. python art.py -> ../data/screens.png
import re, sys, torch, numpy as np
from world import DEV
from palette import LUT

UI = 48
TOP = 2  # how many tiles are not for the dream; which row the dream starts at


def tile(a):
    a = np.asarray(a)
    return bytes(int("".join(str(int(v) & 1) for v in r), 2) for r in a) + bytes(
        int("".join(str(int(v) >> 1 & 1) for v in r), 2) for r in a
    )


Q = 8


def M(f, h, w, q=Q):
    y, x = (np.mgrid[0 : h * q, 0 : w * q] + 0.5) / q
    return f(x, y).reshape(h, q, w, q).mean((1, 3)) >= 0.5


def rr(x0, y0, x1, y1, r):
    return (
        lambda x, y: np.maximum(np.maximum(x0 + r - x, x - (x1 - r)), 0) ** 2 + np.maximum(np.maximum(y0 + r - y, y - (y1 - r)), 0) ** 2
        <= r * r
    )


def ci(cx, cy, r, r2=0, ky=1.0):
    return lambda x, y: (np.hypot(x - cx, (y - cy) / ky) <= r) & (np.hypot(x - cx, (y - cy) / ky) >= r2)


def seg(x0, y0, x1, y1, w):
    def f(x, y):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
        return np.hypot(x - x0 - t * dx, y - y0 - t * dy) <= w / 2

    return f


def poly(P):
    def f(x, y):
        o = np.zeros(np.shape(x), bool)
        for (x0, y0), (x1, y1) in zip(P, P[1:] + P[:1]):
            o ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0)
        return o

    return f


class Set:
    def __init__(s, cap, nm=""):
        s.t = []
        s.ix = {}
        s.cap = cap
        s.nm = nm
        s.add(np.zeros((8, 8), int))

    def add(s, a):
        b = tile(a)
        if b not in s.ix:
            s.ix[b] = len(s.t)
            s.t.append(b)
            assert len(s.t) <= s.cap, f"{s.nm}: more than {s.cap} tiles"
        return s.ix[b]

    def rom(s, n=256):
        return b"".join(s.t).ljust(n * 16, b"\0")


class Cv:
    """a 256x240 screen: dots 0..3 and a palette for every 16x16 cell"""

    def __init__(s):
        s.p = np.zeros((240, 256), int)
        s.a = np.zeros((15, 16), int)

    def put(s, y, x, m, v):
        h, w = m.shape
        y0, x0 = max(0, -y), max(0, -x)
        m = m[y0 : 240 - y, x0 : 256 - x]
        s.p[y + y0 : y + y0 + m.shape[0], x + x0 : x + x0 + m.shape[1]][m > 0] = v

    def at(s):
        A = np.zeros(64, int)
        q = np.vstack([s.a, np.zeros((1, 16), int)])
        return np.array(
            [
                q[r * 2, c * 2] | q[r * 2, c * 2 + 1] << 2 | q[r * 2 + 1, c * 2] << 4 | q[r * 2 + 1, c * 2 + 1] << 6
                for r in range(8)
                for c in range(8)
            ]
        )

    def nt(s, S):
        return np.array([S.add(s.p[r * 8 : r * 8 + 8, c * 8 : c * 8 + 8]) for r in range(30) for c in range(32)] + list(s.at()), np.uint8)


def squeeze(c, cap):
    """more tiles on the screen than fit: the most similar ones are merged until they do"""
    T = c.p.reshape(30, 8, 32, 8).transpose(0, 2, 1, 3).reshape(960, 64)
    U, inv, use = np.unique(T, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    w = np.array([[0, 3, 1, 2], [3, 0, 2, 2], [1, 2, 0, 1.5], [2, 2, 1.5, 0]])
    D = np.stack([w[u[None, :], U].sum(1) for u in U])
    use = use.astype(float)
    keep = np.ones(len(U), bool)
    to = np.arange(len(U))
    np.fill_diagonal(D, 1e9)
    keep0 = np.nonzero((U == 0).all(1))[0]
    while keep.sum() > cap - 1:
        C = D * use[:, None]
        C[~keep] = 1e18
        C[:, ~keep] = 1e18
        C[keep0] = 1e18
        i, j = np.unravel_index(C.argmin(), C.shape)
        keep[i] = False
        use[j] += use[i]
        to[to == i] = j
    o = Cv()
    o.a = c.a
    o.p = U[to[inv]].reshape(30, 32, 8, 8).transpose(0, 2, 1, 3).reshape(240, 256)
    return o


def _font():
    s = open("../data/font8x8_basic.h", encoding="utf-8").read()
    G = np.zeros((128, 8, 8), int)
    for i, m in enumerate(re.findall(r"\{\s*((?:0x[0-9A-Fa-f]{2},?\s*){8})\}", s)[:128]):
        G[i] = [[int(b, 16) >> x & 1 for x in range(8)] for b in re.findall(r"0x[0-9A-Fa-f]{2}", m)]
    return G


FONT = _font()


def scale2(g):
    p = np.pad(g, 1)
    P = p[1:-1, 1:-1]
    A, D, C, B = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
    h, w = g.shape
    o = np.zeros((h * 2, w * 2), int)
    o[::2, ::2] = np.where((C == A) & (C != D) & (A != B), A, P)
    o[::2, 1::2] = np.where((A == B) & (A != C) & (B != D), B, P)
    o[1::2, ::2] = np.where((D == C) & (D != B) & (C != A), C, P)
    o[1::2, 1::2] = np.where((B == D) & (B != A) & (D != C), D, P)
    return o


def word(t, k=2):
    """a word in big letters: every letter is 8*k dots"""
    g = np.concatenate([FONT[ord(c)] for c in t], 1)
    while k > 1:
        g = scale2(g)
        k //= 2
    return g


# --------- the face ---------
def face(mood, n=32, shade=True):
    """n x n dots: 1 white, 2 blue, 3 shadow. in: asleep, out: snoring, fear: a bad dream, wake: awake"""
    k = n / 32
    o = np.zeros((n, n), int)
    b = M(rr(1 * k, 1 * k, 31 * k, 31 * k, 6 * k), n, n)
    o[b] = 1
    t = max(1, round(k * 1.2))
    if shade:
        o[b & ~np.roll(b, -t, 0)] = 3
    c = lambda *a, ky=1.0: M(ci(*[v * k for v in a], ky=ky), n, n)
    s = lambda *a: M(seg(*[v * k for v in a]), n, n)
    Y = (np.mgrid[0:n, 0:n][0] + 0.5) / k
    arc = lambda cx, cy, R, w=1.6: c(cx, cy - 1.2, R + w / 2, R - w / 2) & (Y > cy)
    if mood == "wake":
        o[c(11, 13.8, 3.6)] = 2
        o[c(11, 13.8, 1.3)] = 1
        o[c(22, 13.0, 6.0)] = 2
        o[c(22, 13.0, 3.4)] = 1
        o[c(22, 13.0, 1.2)] = 2
        o[c(16.4, 23.4, 2.7, ky=1.4)] = 2
    elif mood == "fear":
        o[s(9.0, 8.8, 14.0, 11.4, 1.6) | s(14.0, 11.4, 9.2, 14.2, 1.6)] = 2
        o[s(26.4, 8.9, 18.4, 11.5, 1.7) | s(18.4, 11.5, 26.2, 14.6, 1.7)] = 2
        o[
            s(12.6, 21.4, 14.6, 19.4, 1.6)
            | s(14.6, 19.4, 16.6, 21.4, 1.6)
            | s(16.6, 21.4, 18.6, 19.4, 1.6)
            | s(18.6, 19.4, 20.6, 21.4, 1.6)
        ] = 2
    else:
        o[arc(11.4, 11.6, 2.7)] = 2
        o[arc(22, 10.6, 4.4, 1.9)] = 2
        o[c(16.4, 20.2, 1.5) if mood == "in" else c(16.4, 20.0, 3.0, ky=1.1)] = (
            2  # eyes and mouth, each inside its own row of tiles: tiles are scarce
        )
    return o


MOOD = ("in", "out", "fear", "wake")


# --------- the dream screen: cloud, face, counter ---------
def bumps(up):
    """the edge of the cloud: half-round puffs, repeats every 16 dots"""
    x = np.arange(16) + 0.5
    y = np.arange(8) + 0.5
    X, Y = np.meshgrid(x, y)
    Y = 8 - Y if up else Y
    b = np.minimum.reduce([np.hypot(X - c, Y + 1.2) for c in (0, 16)]) < 8.4
    b |= np.hypot(X - 8, Y + 3.6) < 8.4
    o = b.astype(int)
    low = b & ~np.roll(b, -1 if not up else 1, 0)
    low[-1 if up else 0] = False
    if not up:
        o[low] = 3
    return o


def led():
    """digits like on a bedside clock: the top and bottom halves are built from shared tiles"""
    H = lambda y: M(poly([(1.2, y), (2.2, y - 1.0), (5.8, y - 1.0), (6.8, y), (5.8, y + 1.0), (2.2, y + 1.0)]), 16, 8)
    V = lambda x, y: M(
        poly([(x, y + 0.6), (x + 1.0, y + 1.6), (x + 1.0, y + 5.2), (x, y + 6.2), (x - 1.0, y + 5.2), (x - 1.0, y + 1.6)]), 16, 8
    )
    S = dict(a=H(1.2), g=H(7.0), d=H(14.6), f=V(1.2, 0.9), b=V(6.8, 0.9), e=V(1.2, 8.0), c=V(6.8, 8.0))
    o = []
    for q in "abcdef bc abged abgcd fgbc afgcd afgedc abc abcdefg abcdfg".split():
        m = np.zeros((16, 8), int)
        [m.__setitem__(S[k], 1) for k in "abcdefg" if k not in q]
        m[m > 0] = 0
        [m.__setitem__(S[k], 1) for k in q]
        o.append(m)
    return o


def door():
    o = np.zeros((16, 16), int)
    o[1:5, 2:14] = 1
    o[6:16, 3:13] = 3
    o[7:16, 4:12] = 0
    o[7:16, 4:8] = 2
    o[11, 7] = 3
    return o


def dream_screen(B):
    c = Cv()
    u, d = bumps(True), bumps(False)
    for x in range(0, 256, 16):
        c.p[8:16, x : x + 16] = u
        c.p[176:184, x : x + 16] = d
    c.p[200:232, 112:144] = face("in")
    for cx, cy, r in ((147.5, 203.5, 1.7), (156, 195.8, 2.7), (163.8, 188, 3.6)):
        b = M(ci(cx - 144, cy - 184, r), 24, 24)
        c.put(184, 144, b, 1)
        c.put(184, 144, b & ~np.roll(b, -1, 0), 3)
    c.p[200:216, 208:224] = door()
    c.a[0] = 1
    c.a[11:] = 1
    c.a[12:14, 13:15] = 2
    return c


# --------- sprites: letters of the dream, lights, arrow ---------
def tall(ch):
    g = FONT[ord(ch)]
    o = np.zeros((16, 8), int)
    o[::2] = g
    o[1::2] = g
    return o


def inked(ch, c):
    """a letter over the room: color c and a dark shadow on the lower right, so it reads on a red wall too"""
    g = tall(ch)
    s = np.zeros_like(g)
    s[1:, 1:] = g[:-1, :-1]
    return np.where(g > 0, c, np.where(s > 0, 3, 0))


def spr16(a):
    a = np.asarray(a)
    return tile(a[:8]) + tile(a[8:])


def small():
    """8x16 pairs: letters of the dream, four lights (hanging at different heights inside their 16 lines), an arrow, a drop"""
    P = {}
    z = np.zeros((16, 8), int)
    z[10:15, 1:6] = [[int(x) for x in q] for q in ("11111", "00010", "00100", "01000", "11111")]
    P["z0"] = z
    z = np.zeros((16, 8), int)
    z[5:13, 0:7] = [[int(x) for x in q] for q in ("1111111", "1111111", "0000110", "0001100", "0011000", "0110000", "1111111", "1111111")]
    P["z1"] = z
    for i, y in enumerate((4.0, 7.0, 9.5, 12.0)):
        o = np.zeros((16, 8), int)
        o[M(ci(4, y, 3.3), 16, 8)] = 1
        o[M(ci(4, y, 2.2), 16, 8)] = 2
        o[M(ci(4, y, 1.2), 16, 8)] = 3
        P[f"l{i}"] = o
    o = np.zeros((16, 8), int)
    o[M(poly([(7.0, 1.0), (7.0, 15.0), (0.6, 8.0)]), 16, 8)] = 1
    P["ar"] = o
    for nm, q, y in (
        ("al", ("00010000", "00110000", "01110000", "11111111", "11111111", "01110000", "00110000", "00010000"), 4),
        ("au", ("00011000", "00111100", "01111110", "11111111", "00011000", "00011000", "00011000", "00011000", "00011000"), 3),
    ):  # arrows for "PRESS <-": the same color as the letters in the red rooms
        z = np.zeros((16, 8), int)
        z[y : y + len(q)] = [[int(x) * 2 for x in r] for r in q]
        P[nm] = z
    return P


# --------- the EXIT sign ---------
G35 = dict(E="111 100 110 100 111", X="101 101 010 101 101", I="111 010 010 010 111", T="111 010 010 010 010")


def sign():
    """the network smears the letters on the sign, and there is no game without them, so the cartridge draws them: red on white, like a real lamp over a door.
    Returns 8x16 pairs and layouts: q is how many quarters of a cell to the wall (10: three cells, 6: two), the second key is the fake, EIXT
    """
    P = {}
    L = {}
    box = lambda w, h: np.zeros((16, w), int)
    big = dict(
        E=((0, 0, 3, 14), (0, 0, 10, 3), (0, 5.5, 8.5, 8.5), (0, 11, 10, 14)), I=((3.5, 0, 6.5, 14),), T=((3.5, 0, 6.5, 14), (0, 0, 10, 3))
    )
    for ch in "EXIT":
        z = np.zeros((16, 8), int)
        z[:14] = 2
        k = (lambda x, y: seg(0, 0, 6, 10, 2.1)(x, y) | seg(6, 0, 0, 10, 2.1)(x, y)) if ch == "X" else None
        m = np.zeros((10, 6), int)
        if k:
            m = M(lambda x, y: k(x, y) & (y >= 0) & (y <= 10), 10, 6).astype(int)
        elif ch == "E":
            m[:, :2] = 1
            m[:2] = 1
            m[4:6, :5] = 1
            m[8:] = 1
        elif ch == "I":
            m[:, 2:4] = 1
        else:
            m[:2] = 1
            m[:, 2:4] = 1
        z[2:12, 1:7][m > 0] = 1
        P["m" + ch] = z
        z = np.zeros((16, 16), int) + 2
        m = (
            M(lambda x, y: seg(1, 0, 9, 14, 3.0)(x, y) | seg(9, 0, 1, 14, 3.0)(x, y), 14, 10)
            if ch == "X"
            else M(lambda x, y: np.any([(x >= a) & (y >= b) & (x <= c) & (y <= d) for a, b, c, d in big[ch]], 0), 14, 10)
        )
        z[1:15, 4:14][m] = 1
        P["a" + ch], P["b" + ch] = z[:, :8], z[:, 8:]
    z = np.zeros((16, 8), int)
    z[:14] = 2
    P["wh"] = z
    for fk, w in enumerate(("EXIT", "EIXT")):
        z = np.zeros((16, 24), int)
        z[:8, 1:23] = 2
        for i, ch in enumerate(w):
            z[1:6, 4 + i * 4 : 7 + i * 4][np.array([[int(c) for c in r] for r in G35[ch].split()]) > 0] = 1
        for i in range(3):
            P[f"f{fk}{i}"] = z[:, i * 8 : i * 8 + 8]
        far = lambda y: [(y, -12 + i * 8, f"f{fk}{i}") for i in range(3)]
        row = lambda y, xs: [(y, x, "m" + c) for x, c in zip(xs, w)]
        L[10, fk], L[9, fk], L[8, fk] = far(57), far(55), far(52)
        L[7, fk] = row(46, (-14, -7, 0, 7))
        L[6, fk] = row(41, (-16, -8, 0, 8)) + [(41, -18, "wh"), (41, 10, "wh")]
        L[5, fk] = row(35, (-19, -9, 1, 11)) + [(35, -14, "wh"), (35, -4, "wh"), (35, 6, "wh")]
        for q, y, x0, st in ((4, 24, -26, 12), (3, 8, -32, 16)):
            L[q, fk] = [(y, x0 + i * st + 8 * h, "ab"[h] + c) for i, c in enumerate(w) for h in (0, 1)]
    return P, L


# --------- the scare: the console's face inside out, black, with its own mismatched eyes ---------
def fear_face(S, big):
    """from afar a grin, up close a scream. Human teeth: scarier than fangs. The shadow around the eyes and the mouth is made of whole tiles, so there are enough of them for a full screen"""
    c = Cv()
    rng = np.random.default_rng(11)
    k = 1.0 if big else 0.58
    X0, Y0 = (126, 116) if big else (128, 112)
    f = lambda s, q=3: M(lambda X, Y: s((X - X0) / k, (Y - Y0) / k), 240, 256, q)
    L0, R0 = (-62, -40), (44, -48)
    ty, tx = np.mgrid[0:30, 0:32] * 8 + 4.0
    u, v = (tx - X0) / k, (ty - Y0) / k
    g = lambda cx, cy, a, b, w: np.exp(-(((np.hypot((u - cx) / a, (v - cy) / b) - 1) / w) ** 2))
    sh = (
        np.maximum.reduce([g(*L0, 30, 30, 0.42), 0.95 * g(*R0, 62, 60, 0.24), 0.9 * g(-4, 56, 104 if big else 98, 62 if big else 44, 0.2)])
        * (1 - 0.35 * (u < -90))
        + rng.normal(size=u.shape) * 0.07
    )
    lv = np.digitize(sh, (0.45, 0.72, 0.93, 9.0))
    B = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
    yy, xx = np.mgrid[0:240, 0:256]
    n = np.array([0, 2, 4, 6, 9])[np.kron(lv, np.ones((8, 8), int))]
    c.p[B[yy % 4, xx % 4] < n] = 2
    c.p[f(ci(*L0, 25))] = 0
    c.p[f(ci(*R0, 54))] = 0
    c.p[f(ci(*L0, 20))] = 1
    c.p[f(ci(*R0, 49, 29))] = 1
    c.p[f(ci(L0[0] + 4, L0[1] + 2, 3.6))] = 0
    c.p[f(ci(R0[0] - 3, R0[1] + 3, 7.5))] = 3
    c.p[f(ci(R0[0] - 3, R0[1] + 3, 3.0))] = 1
    for (cx, cy), r1, r2, m in (
        (L0, 20, 8, 5 if big else 7),
        (R0, 49, 31, 8 if big else 13),
    ):  # blood vessels: broken lines from the edge to the pupil
        for a in np.linspace(0, 2 * np.pi, m, endpoint=False) + rng.random(m) * 0.35:
            r = r1
            x, y = cx + r * np.cos(a), cy + r * np.sin(a)
            while r > r2 + rng.random() * (r1 - r2) * 0.7:
                r -= 4.5
                a += rng.normal() * 0.09
                x1, y1 = cx + r * np.cos(a), cy + r * np.sin(a)
                c.p[f(seg(x, y, x1, y1, 1.5 / k**0.6)) & (c.p == 1)] = 3
                x, y = x1, y1
    w, h, my = (92, 54, 56) if big else (88, 25, 50)
    E = (
        lambda a, b: lambda X, Y: (np.abs(X + 4) / a) ** 2.6 + (np.abs(Y - my - (0.0014 if big else -0.0034) * (X + 4) ** 2) / b) ** 2.2
        <= 1
    )
    o = f(E(w, h))
    c.p[f(E(w + 7, h + 7))] = 0
    c.p[o] = 3
    c.p[f(E(w - 4, h - 4))] = 0

    def row(n, up, H):
        for i in range(n):
            q = -1 + 2 * (i + 0.5) / n
            x = -4 + q * (w - 7)
            ww = (w - 7) / n * (0.93 + 0.08 * rng.random())
            bend = (0.0014 if big else -0.0034) * (x + 4) ** 2
            e = h * (1 - min(0.999, abs(q) * (w - 7) / w) ** 2.6) ** (1 / 2.2)
            L = H * (1 - 0.30 * q * q) * (0.90 + 0.22 * rng.random())
            y0 = my + bend + (-e + 3 if up else e - 3)
            y1 = y0 + (L if up else -L)
            a, b = min(y0, y1), max(y0, y1)
            c.p[f(lambda X, Y: rr(x - ww, a - 4, x + ww, b, 4.2)(X, Y) if up else rr(x - ww, a, x + ww, b + 4, 4.2)(X, Y)) & o] = 1
            gum = 7 if big else 5
            c.p[
                f(
                    lambda X, Y: (np.abs(X - x) < ww + 1)
                    & ((Y < y0 + gum + (((X - x) / ww) ** 2) * 3) if up else (Y > y0 - gum - (((X - x) / ww) ** 2) * 3))
                )
                & o
            ] = 3
            c.p[f(seg(x + ww + 0.4, a - 3, x + ww + 0.4, b + 3, 1.6)) & o] = 0

    row(7 if big else 9, True, 34 if big else 24)
    row(6 if big else 8, False, 27 if big else 22)
    c.p[3::4] = 0  # scan lines of an old screen: its head is a TV
    return c


# --------- title and waking up ---------
def title(mood="in"):
    c = Cv()
    a = word("SLEEP", 4)
    b = word("MODE", 4)
    c.put(24, 128 - 80, a, 1)
    c.put(60, 128 - 64, b, 1)
    f = face(mood, 88)
    c.p[108:196, 84:172] = f
    c.put(208, 128 - 88, word("PRESS START"), 1)
    c.a[6:13, 5:11] = 1
    c.a[13:] = 2
    return c


def woke():
    c = Cv()
    f = face("wake", 88)
    c.p[24:112, 84:172] = f
    c.a[1:7] = 1
    for x, y, r in ((184, 36, 4.0), (192, 56, 3.0), (74, 44, 3.2)):
        c.put(
            0,
            0,
            M(
                lambda X, Y: ci(x, y, r)(X, Y) | poly([(x - r * 0.95, y - r * 0.4), (x + r * 0.95, y - r * 0.4), (x, y - r * 2.6)])(X, Y),
                240,
                256,
                3,
            ),
            3,
        )
    c.put(136, 40, word("DOORS"), 1)
    c.put(168, 40, word("BEST"), 1)
    c.a[8:] = 0
    return c


GL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,'!?:-"
PAL = dict(
    ui=(0x0F, 0x30, 0x12, 0x31),
    led=(0x0F, 0x16, 0x06, 0x30),
    sp=((0x0F, 0x0F, 0x30, 0x07), (0x0F, 0x17, 0x28, 0x30), (0x0F, 0x16, 0x30, 0x06), (0x0F, 0x21, 0x31, 0x30)),
)


def creature():
    """the creature: tile pairs and a list of sprites (dy, dx, pair) for every distance; dx from the middle, dy from the top of the picture"""
    import os, pickle
    from creature import shape, cells, feet, Z
    from world import F

    c = "../data/creature.pkl"
    if os.path.exists(c) and os.path.getmtime(c) > os.path.getmtime("creature.py"):
        return pickle.load(open(c, "rb"))  # finding the best cut takes a while, and the drawing rarely changes
    P = []
    ix = {}
    L = []
    for i, z in enumerate(Z):
        o = shape(F * 0.94 / z)
        H, w = o.shape
        y0 = int(round(feet(i))) - H
        q = []
        for y, x, t in cells(o):
            b = spr16(t)
            if b not in ix:
                ix[b] = len(P)
                P.append(b)
            q.append((y0 + y, int(round(x - w / 2)), ix[b]))
        L.append(q)
    pickle.dump((P, L), open(c, "wb"))
    return P, L


def make(name="collage"):
    from words import Album

    al = Album(name)
    B = Set(UI, "dream")
    cv = dream_screen(B)
    nt = cv.nt(B)
    fc = {}
    for m in MOOD[:3]:
        f = face(m)
        fc[m] = [B.add(f[r * 8 : r * 8 + 8, k * 8 : k * 8 + 8]) for r in range(4) for k in range(4)]
    dg = [(B.add(d[:8]), B.add(d[8:])) for d in led()]
    P = al.P.cpu().numpy().astype(int)
    dream = B.rom(UI) + b"".join(tile(p.reshape(8, 8)) for p in P)
    assert len(dream) == 4096
    CP, CL = creature()
    CL = [CL[0]] + [CL[0]] + CL[2:]
    u = sorted({p for q in CL for _, _, p in q})
    CP = [CP[i] for i in u]
    CL = [
        [(y, x, u.index(p)) for y, x, p in q] for q in CL
    ]  # size 1.25 is visible for one picture only: the nearest one is used instead and the space goes to the sign
    sg, SL = sign()
    sm = {**small(), **sg}
    names = list(sm)
    pairs = CP + [spr16(sm[k]) for k in names]
    base = {k: len(CP) + i for i, k in enumerate(names)}
    ext = len(pairs)
    R = {}
    for (k, g), (r1, r2, A) in al.out.items():
        R[k, g] = ((r1.cpu().numpy() + UI).astype(np.uint8), np.where(A.cpu().numpy(), r2.cpu().numpy() + UI, 0).astype(np.uint8))
    T = Set(256, "card")
    gl = {}
    for ch in GL:
        w = word(ch)
        gl[ch] = [T.add(w[r : r + 8, q : q + 8]) for r in (0, 8) for q in (0, 8)]
    cf = {m: [T.add(face(m)[r * 8 : r * 8 + 8, k * 8 : k * 8 + 8]) for r in range(4) for k in range(4)] for m in ("in", "out")}
    I = Set(256, "title")
    ti = title().nt(I)
    to = title("out").nt(I)
    K = Set(256, "waking up")
    wk = woke().nt(K)
    wd = [[K.add(word(d)[r : r + 8, q : q + 8]) for r in (0, 8) for q in (0, 8)] for d in "0123456789"]
    E = Set(256, "scare, far")
    s1 = fear_face(E, False).nt(E)
    E2 = Set(256, "scare, near")
    s2 = squeeze(fear_face(E2, True), 256).nt(
        E2
    )  # the big face takes half of the sprite tiles as well: there are no sprites on this screen
    return dict(
        dream=dream,
        nt=nt,
        face=fc,
        digit=dg,
        pairs=pairs,
        base=base,
        ext=ext,
        CL=CL,
        SL=SL,
        R=R,
        card=T.rom(),
        glyph=gl,
        cface=cf,
        title=I.rom(),
        nt_title=ti,
        nt_title2=to,
        wake=K.rom(),
        nt_wake=wk,
        wdigit=wd,
        scare=E.rom(),
        scare2=E2.rom(),
        nt_s1=s1,
        nt_s2=s2,
        count=dict(dream=len(B.t), pairs=len(pairs), card=len(T.t), title=len(I.t), wake=len(K.t), scare=len(E.t), scare2=len(E2.t)),
    )


def pix(chr_):
    T = np.unpackbits(np.frombuffer(chr_, np.uint8).reshape(-1, 16), axis=1).reshape(-1, 2, 8, 8)
    return (T[:, 0] + 2 * T[:, 1]).astype(int)


def show(nt, chr_, pal):
    T = pix(chr_)
    im = np.zeros((240, 256), int)
    for r in range(30):
        for k in range(32):
            a = int(nt[960 + r // 4 * 8 + k // 4]) >> ((r & 2) * 2 + (k & 2)) & 3
            v = T[nt[r * 32 + k]]
            im[r * 8 : r * 8 + 8, k * 8 : k * 8 + 8] = np.where(v, np.array(pal[a])[v], pal[0][0])
    return im


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from PIL import Image

    G = make()
    print(G["count"])
    Y = (0x0F, 0x18, 0x28, 0x38)
    from words import Album

    al = Album("collage")
    Z = torch.load("../data/words_t.pt")[0][:, 0].numpy().astype(np.int64)
    Z = Z[Z[:, 0] == 0]
    I = al.draw(torch.from_numpy(Z).to(DEV)).cpu().numpy() + UI

    def sp(im, pairs, pal, x0=0, y0=0):
        for dy, dx, p in pairs:
            t = pix(G["pairs"][p])
            v = np.vstack([t[0], t[1]])
            z = im[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 8]
            v = v[: z.shape[0], : z.shape[1]]
            z[v > 0] = np.array(pal)[v][v > 0]

    out = []
    W = (0x0F, 0x30, 0x30, 0x30)
    RD = (0x0F, 0x16, 0x16, 0x16)
    for i, (j, s, m, n) in enumerate(((3, 2, "in", 0), (24, 1, "fear", 27))):
        nt = G["nt"].copy()
        nt[TOP * 32 : TOP * 32 + 640] = I[j].reshape(32, 20).T.flatten()
        f = G["face"][m]
        for r in range(4):
            nt[(25 + r) * 32 + 14 : (25 + r) * 32 + 18] = f[r * 4 : r * 4 + 4]
        for q, d in enumerate((n // 10, n % 10)):
            nt[25 * 32 + 28 + q], nt[26 * 32 + 28 + q] = G["digit"][d]
        im = show(nt, G["dream"], [Y, PAL["ui"], PAL["led"], Y])
        sp(im, G["CL"][s * 2 + i], PAL["sp"][0], 128, 16)
        b = G["base"]
        sp(im, [(0, 0, b["z0"])], PAL["sp"][3], 100, 196)
        sp(im, [(0, 0, b["z1"])], PAL["sp"][3], 90, 186)
        out.append(im)
    nt = np.zeros(1024, int)
    L = ["IT ONLY MOVES", "WHEN YOU PAUSE"]
    for i, t in enumerate(L):
        x = (32 - len(t) * 2) // 2
        x -= x % 2
        for j, ch in enumerate(t):
            if ch != " ":
                g = G["glyph"][ch]
                r = (9 + i * 3) * 32 + x + j * 2
                nt[r], nt[r + 1], nt[r + 32], nt[r + 33] = g
    for r in range(4):
        nt[(22 + r) * 32 + 14 : (22 + r) * 32 + 18] = G["cface"]["out"][r * 4 : r * 4 + 4]
    nt[960:] = 0x55
    out.append(show(nt, G["card"], [PAL["ui"], W, RD, W]))
    out.append(show(G["nt_title"], G["title"], [(0x0F, 0x16, 0x16, 0x16), PAL["ui"], W, W]))
    out.append(show(G["nt_wake"], G["wake"], [W, PAL["ui"], W, W]))
    S = (0x0F, 0x30, 0x00, 0x16)
    out.append(show(G["nt_s1"], G["scare"], [S] * 4))
    out.append(show(G["nt_s2"], G["scare2"], [S] * 4))
    out.append(show(G["nt_s2"], G["scare2"], [(0x16, 0x0F, 0x06, 0x30)] * 4))
    Z_ = np.full((2 * 244, 4 * 260), 0x0F)
    for i, o in enumerate(out):
        r, c = divmod(i, 4)
        Z_[r * 244 : r * 244 + 240, c * 260 : c * 260 + 256] = o
    Image.fromarray(LUT[Z_]).resize((4 * 260 * 2, 2 * 244 * 2), 0).save("../data/screens.png")
