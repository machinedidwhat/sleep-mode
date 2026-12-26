# The creature: a long thin figure with a dark screen for a head and the same mismatched eyes the sleeping console has. It is drawn from shapes again for every distance,
# so it stays sharp both close up and far away. 8x16 sprites, no more than 8 per line. python creature.py -> ../data/creature.png
import math, numpy as np
from world import F, CY, W

Z = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0)  # the distances that have a drawing


def shape(h, q=6):
    """h: height in dots. 0 empty, 1 black, 2 white (eyes), 3 rim"""
    w = int(math.ceil(h * 0.34))
    H = int(round(h))
    y, x = (np.mgrid[0 : H * q, 0 : w * q] + 0.5) / q / h
    x = x - w / 2 / h

    def seg(x0, y0, x1, y1, a, b):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        return np.hypot(x - x0 - t * dx, y - y0 - t * dy) <= a + (b - a) * t

    def rr(x0, y0, x1, y1, r):
        return np.maximum(np.maximum(x0 + r - x, x - (x1 - r)), 0) ** 2 + np.maximum(np.maximum(y0 + r - y, y - (y1 - r)), 0) ** 2 <= r * r

    b = (
        rr(-0.092, 0.0, 0.092, 0.165, 0.03) | seg(0, 0.16, -0.004, 0.23, 0.017, 0.02) | seg(-0.012, 0.235, 0.004, 0.52, 0.050, 0.030)
    )  # screen head, neck, body
    b |= (
        seg(-0.052, 0.235, -0.088, 0.47, 0.017, 0.012)
        | seg(-0.088, 0.47, -0.070, 0.74, 0.012, 0.009)
        | seg(0.044, 0.235, 0.092, 0.45, 0.017, 0.012)
        | seg(0.092, 0.45, 0.108, 0.71, 0.012, 0.009)
    )  # arms below the knees
    for sx, ex, ey in ((-1, -0.070, 0.74), (1, 0.108, 0.71)):
        for k in (-1, 0, 1):
            b |= seg(ex, ey, ex + k * 0.018, ey + 0.062 - abs(k) * 0.012, 0.007, 0.004)  # long fingers
    b |= (
        seg(-0.018, 0.50, -0.046, 0.75, 0.021, 0.015)
        | seg(-0.046, 0.75, -0.040, 0.985, 0.015, 0.012)
        | seg(0.022, 0.50, 0.040, 0.74, 0.021, 0.015)
        | seg(0.040, 0.74, 0.050, 0.985, 0.015, 0.012)
        | seg(-0.040, 0.986, -0.068, 0.990, 0.013, 0.010)
        | seg(0.050, 0.986, 0.078, 0.990, 0.013, 0.010)
    )
    c = lambda cx, cy, r, r2=0: (np.hypot(x - cx, y - cy) <= r) & (np.hypot(x - cx, y - cy) >= r2)
    k = max(1.0, 1.25 / (h * 0.0165))
    e = c(-0.044, 0.078, 0.0165 * k) | c(0.036, 0.072, 0.0330 * max(1.0, 1.9 / (h * 0.033)), 0.0130 if h > 62 else 0)
    f = lambda m, t: m.reshape(H, q, w, q).mean((1, 3)) >= t
    B = f(b, 0.42)
    E = f(e & b, 0.45)
    o = np.zeros((H, w), int)
    o[B] = 1
    p = np.pad(B, 1)
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    if h > 60:
        o[B & ~inner & (np.roll(~B, 1, 1) | np.roll(~B, 1, 0))] = (
            3  # a thin rim on the upper left: without it the silhouette gets lost in the dark
        )
    o[E] = 2
    return o


def cells(o):
    """cutting into 8x16 sprites: the columns are shifted so that fewer cells are needed"""
    H, w = o.shape
    best = None
    for ox in range(8):
        for oy in range(16):
            P = np.pad(o, ((oy, (-(H + oy)) % 16), (ox, (-(w + ox)) % 8)))
            L = [
                (r * 16 - oy, c * 8 - ox, P[r * 16 : r * 16 + 16, c * 8 : c * 8 + 8])
                for r in range(P.shape[0] // 16)
                for c in range(P.shape[1] // 8)
                if P[r * 16 : r * 16 + 16, c * 8 : c * 8 + 8].any()
            ]
            if best is None or len(L) < len(best):
                best = L
    return best


def spot(m, f, l):
    """where on the screen the creature is when it stands f cells ahead and l to the right and the eye is at moment m: (column, size number) or None"""
    a = (m - 3) * math.pi / 8 if m > 3 else 0.0
    ff = f - (m / 4 if m < 4 else 0)
    z = ff * math.cos(a) + l * math.sin(a)
    x = l * math.cos(a) - ff * math.sin(a)
    if z < 0.6:
        return None
    sx = W / 2 + F * x / z
    if not -10 < sx < W + 10:
        return None
    return sx, int(np.argmin([abs(math.log(max(z, 1.0) / q)) for q in Z]))


feet = lambda i: CY + F * 0.5 / Z[i]  # the floor at this distance, a row inside the picture
if __name__ == "__main__":
    from PIL import Image
    from palette import LUT

    tiles = set()
    n = []
    ims = [shape(F * 0.94 / z) for z in Z]
    for o in ims:
        L = cells(o)
        n.append(len(L))
        [tiles.add(t.tobytes()) for _, _, t in L]
    print(
        "sprites per figure",
        n,
        "distinct tile pairs",
        len(tiles),
        "most in one line",
        max(max(np.bincount([y + 16 for y, _, _ in cells(o)])) for o in ims),
    )
    C = LUT[np.array((0x18, 0x0F, 0x30, 0x07))]
    S = np.zeros((max(o.shape[0] for o in ims) + 8, sum(o.shape[1] + 8 for o in ims), 3), np.uint8) + C[0]
    x = 4
    for o in ims:
        h, w = o.shape
        S[-4 - h : -4, x : x + w] = C[o]
        x += w + 8
    Image.fromarray(S.astype(np.uint8)).save("../data/creature.png")
