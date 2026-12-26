# The screen from the console's state: tiles in cartridge memory, 8x16 sprites, scrolling, no more than eight sprites per line, like on the real thing.
import numpy as np, numba as nb
from emu import Emu, VR, OA
from palette import LUT

FR = 29780.5
A_, B_, SEL, ST, UP, DN, LT, RT = 1, 2, 4, 8, 16, 32, 64, 128


@nb.njit(cache=True)
def _f(M, O, pal, ctl, mask, sx, sy, out, lim):
    bg = 0x1000 if ctl & 16 else 0
    n0 = ctl & 1
    for y in range(240):
        Y = (y + sy) % 240
        r = Y >> 3
        for x in range(256):
            v = 0
            if mask & 8 and (x >= 8 or mask & 2):
                fx = x + sx + n0 * 256
                n = (fx >> 8) & 1
                c = (fx & 255) >> 3
                b = 0x2000 + n * 1024
                t = M[b + r * 32 + c]
                a = bg + t * 16 + (Y & 7)
                s = 7 - (fx & 7)
                v = (M[a] >> s & 1) | (M[a + 8] >> s & 1) << 1
                if v:
                    v = v | ((M[b + 960 + (r >> 2) * 8 + (c >> 2)] >> ((r & 2) * 2 + (c & 2)) & 3) << 2)
            out[y, x] = pal[v] & 63
        if not mask & 16:
            continue
        k = 0
        for i in range(64):
            d = y - O[i * 4] - 1
            if 0 <= d < 16:
                if k >= 8:
                    lim[0] += 1
                    continue
                k += 1
                t = O[i * 4 + 1]
                at = O[i * 4 + 2]
                q = 15 - d if at & 128 else d
                a = (t & 1) * 0x1000 + (t & 254) * 16 + (q & 7) + (16 if q > 7 else 0)
                x0 = O[i * 4 + 3]
                for e in range(8):
                    if x0 + e > 255:
                        break
                    s = e if at & 64 else 7 - e
                    v = (M[a] >> s & 1) | (M[a + 8] >> s & 1) << 1
                    if v and out[y, x0 + e] < 64:
                        out[y, x0 + e] = 64 + (
                            pal[16 + (at & 3) * 4 + v] & 63
                        )  # +64: the dot is already taken by a sprite with a higher priority
        for x in range(256):
            out[y, x] &= 63


def frame(e, lim=None):
    o = np.zeros((240, 256), np.int64)
    _f(
        e.wr[VR : VR + 0x3000],
        e.wr[OA : OA + 256],
        e.wr[VR + 0x3F00 : VR + 0x3F20],
        int(e.rg[0x61]),
        int(e.rg[0x64]),
        int(e.rg[0x65]),
        int(e.rg[0x66]),
        o,
        np.zeros(1, np.int64) if lim is None else lim,
    )
    return o


class Play:
    """the game in the emulator: go(frames, buttons)"""

    def __init__(s, rom, sym):
        s.e = Emu(rom)
        s.s = sym
        s.n = 0
        s.cap = []
        s.every = 0

    def go(s, n, keys=0, cb=None):
        for _ in range(n):
            s.e.rg[0x70] = keys
            s.n += 1
            s.e.go(int(s.n * FR) - int(s.e.st[6]))
            if s.every and s.n % s.every == 0:
                s.cap.append(frame(s.e))
            if cb and cb(s):
                return True
        return False

    def v(s, k):
        return int(s.e.ram[s.s[k]])

    def sv(s, k):
        x = s.v(k)
        return x - 256 if x > 127 else x

    def img(s):
        return LUT[frame(s.e)]


def sheet(ims, path, c=6, k=1):
    from PIL import Image

    r = (len(ims) + c - 1) // c
    S = np.zeros((r * 244, c * 260, 3), np.uint8)
    for i, m in enumerate(ims):
        y, x = divmod(i, c)
        S[y * 244 : y * 244 + 240, x * 260 : x * 260 + 256] = LUT[m] if m.ndim == 2 else m
    im = Image.fromarray(S)
    (im.resize((im.width * k, im.height * k), 0) if k != 1 else im).save(path)
