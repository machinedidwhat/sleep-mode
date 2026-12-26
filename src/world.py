# The world used for training: yellow rooms in first person, 256x160 dots, 4 shades. It runs ONLY on the computer: the network looks at these frames and learns,
# and neither the map nor this code goes into the cartridge. Everything is computed in batches on the GPU.
import torch, numpy as np, numba as nb, math

W, H = 256, 160
F = 140.0
CY = 80
M = 25
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NONE, UP, DOWN, LEFT, RIGHT = range(5)


@nb.njit(cache=True)
def _maps(n, seed):
    """maps: pillars, partitions with gaps, empty halls. 1 is a wall"""
    np.random.seed(seed)
    o = np.zeros((n, M, M), np.uint8)
    for b in range(n):
        g = o[b]
        dens = np.random.random()
        for _ in range(int(34 + 30 * dens)):  # partitions
            x, y = np.random.randint(0, M), np.random.randint(0, M)
            L = np.random.randint(2, 7)
            h = np.random.random() < 0.5
            for k in range(L):
                xx, yy = (x + k, y) if h else (x, y + k)
                if xx < M and yy < M:
                    g[yy, xx] = 1
        for _ in range(int(10 + 26 * np.random.random())):
            g[np.random.randint(0, M), np.random.randint(0, M)] = 1  # pillars
        c = M // 2
        g[c, c] = 0
        for _ in range(3):  # carve a way out from the middle so that nobody gets walled in
            x = y = c
            d = np.random.randint(0, 4)
            for k in range(9):
                if np.random.random() < 0.3:
                    d = np.random.randint(0, 4)
                x = min(M - 2, max(1, x + (1, 0, -1, 0)[d]))
                y = min(M - 2, max(1, y + (0, 1, 0, -1)[d]))
                g[y, x] = 0
    return o


DX = torch.tensor([1, 0, -1, 0])
DY = torch.tensor([0, 1, 0, -1])
BAY = (torch.tensor([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]).float() + 0.5) / 16
EXIT = np.array(
    [
        [1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
        [1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
        [1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0],
    ],
    np.float32,
)


class World:
    """rooms to learn from. What the network works out on its own: walls are solid, a step and a turn take 4 pictures each, there is something around the corner, a door marked EXIT can be walked through"""

    def __init__(s, n, seed, exits=0.10):
        s.n = n
        s.map = torch.from_numpy(_maps(n, seed)).to(DEV)
        g = torch.Generator(DEV)
        g.manual_seed(seed)
        s.g = g
        s.b = torch.arange(n, device=DEV)
        s.dx = DX.to(DEV)
        s.dy = DY.to(DEV)
        s.ex = torch.rand((n, M, M, 4), generator=g, device=DEV) < exits  # which faces have a door with a sign
        s.x, s.y, s.k = s.place()
        s.p = torch.zeros_like(s.x)
        s.q = s.p.clone()
        s.la = s.p.clone()
        s.thr = torch.zeros(n, dtype=torch.bool, device=DEV)
        s.out = s.thr.clone()

    def rnd(s):
        return torch.rand(s.n, generator=s.g, device=DEV)

    def moment(s):
        return torch.where(
            s.out, 7, torch.where(s.q > 0, s.q + 3, s.p)
        )  # 0: standing, 1-3: quarters of a step, 4-6: quarters of a turn, 7: went through a door

    def wall(s, x, y):
        return s.map[s.b, y.clamp(0, M - 1), x.clamp(0, M - 1)] > 0

    def door(s):
        fx, fy = s.x + s.dx[s.k], s.y + s.dy[s.k]
        return s.wall(fx, fy) & s.ex[s.b, fy.clamp(0, M - 1), fx.clamp(0, M - 1), s.k]

    def place(s):
        """a random empty spot on the map"""
        c = torch.randint(3, M - 3, (s.n, 12, 2), generator=s.g, device=DEV)
        ok = (s.map[s.b[:, None], c[..., 1], c[..., 0]] == 0).long()
        i = ok.argmax(1)
        return c[s.b, i, 0], c[s.b, i, 1], torch.randint(0, 4, (s.n,), generator=s.g, device=DEV)

    def step(s, a):
        W_ = torch.where
        x, y, k, p, q = s.x, s.y, s.k, s.p, s.q
        mid = p > 0
        tur = (~mid) & (q > 0)
        rest = ~mid & ~tur
        fx, fy = x + s.dx[k], y + s.dy[k]
        bx, by = x - s.dx[k], y - s.dy[k]
        dr = s.door()
        p2 = W_(mid, W_(a == DOWN, p - 1, p + 1), p)
        q2 = W_(tur, W_(a == LEFT, q - 1, W_(a == RIGHT, q + 1, W_(q >= 2, q + 1, q - 1))), q)
        k2 = k.clone()
        x2, y2 = x.clone(), y.clone()
        go = rest & (a == UP) & (~s.wall(fx, fy) | dr)
        p2 = W_(go, 1, p2)
        thr = W_(go, dr, s.thr)
        bk = rest & (a == DOWN) & ~s.wall(bx, by)
        p2 = W_(bk, 3, p2)
        x2 = W_(bk, bx, x2)
        y2 = W_(bk, by, y2)
        thr = thr & ~bk
        q2 = W_(rest & (a == RIGHT), 1, q2)
        w = rest & (a == LEFT)
        q2 = W_(w, 3, q2)
        k2 = W_(w, (k + 3) % 4, k2)
        out = thr & (p == 1) & (p2 == 2) & ~s.out
        thr = thr & (p2 > 0)  # a door: darkness after the first quarter of the step
        d = p2 == 4
        x2 = W_(d, x + s.dx[k], x2)
        y2 = W_(d, y + s.dy[k], y2)
        p2 = W_(d, 0, p2)
        d = q2 == 4
        k2 = W_(d, (k + 1) % 4, k2)
        q2 = W_(d, 0, q2)
        rs = s.out
        nx, ny, nk = s.place()
        s.x, s.y, s.k, s.p, s.q = W_(rs, nx, x2), W_(rs, ny, y2), W_(rs, nk, k2), W_(rs, 0, p2), W_(rs, 0, q2)
        s.thr = thr & ~rs
        s.out = out  # after a door you start from a new place

    def policy(s):
        """how the player walks: mostly forward, turns at walls, sometimes enters a door and sometimes does not; keeps holding the button until the step is over"""
        W_ = torch.where
        r = s.rnd()
        LR = W_(s.rnd() < 0.5, LEFT, RIGHT)
        dr = s.door()
        fr = s.wall(s.x + s.dx[s.k], s.y + s.dy[s.k]) & ~dr
        a = W_(r < 0.62, UP, W_(r < 0.90, LR, W_(r < 0.94, DOWN, NONE)))
        a = W_(fr, W_(r < 0.10, UP, W_(r < 0.88, LR, W_(r < 0.95, DOWN, NONE))), a)
        a = W_(dr, W_(r < 0.55, UP, W_(r < 0.90, LR, W_(r < 0.95, DOWN, NONE))), a)
        ms = (s.p > 0) | (s.q > 0)
        a = W_(ms & (s.rnd() < 0.9), s.la, a)
        s.la = a
        return a

    @torch.no_grad()
    def draw(s):
        n = s.n
        ang = (s.k.float() + s.q.float() / 4) * math.pi / 2
        px = s.x + 0.5 + s.dx[s.k] * s.p / 4
        py = s.y + 0.5 + s.dy[s.k] * s.p / 4
        ca, sa = torch.cos(ang), torch.sin(ang)
        sx = (torch.arange(W, device=DEV) + 0.5 - W / 2) / F
        rx = ca[:, None] - sa[:, None] * sx
        ry = sa[:, None] + ca[:, None] * sx
        rx = torch.where(rx.abs() < 1e-5, 1e-5, rx)
        ry = torch.where(ry.abs() < 1e-5, 1e-5, ry)  # a ray: 1 step forward
        cx = px.floor().long()[:, None].expand(n, W).clone()
        cy = py.floor().long()[:, None].expand(n, W).clone()
        ddx, ddy = 1 / rx.abs(), 1 / ry.abs()
        tx = torch.where(rx > 0, cx + 1 - px[:, None], px[:, None] - cx) * ddx
        ty = torch.where(ry > 0, cy + 1 - py[:, None], py[:, None] - cy) * ddy
        stx, sty = rx.sign().long(), ry.sign().long()
        D = torch.full((n, W), 99.0, device=DEV)
        side = torch.zeros((n, W), dtype=torch.long, device=DEV)
        hit = torch.zeros((n, W), dtype=torch.bool, device=DEV)
        hx, hy = cx.clone(), cy.clone()
        B = s.b[:, None]
        for _ in range(16):
            m = tx < ty
            t = torch.where(m, tx, ty)
            cx = torch.where(m, cx + stx, cx)
            cy = torch.where(m, cy, cy + sty)
            tx = torch.where(m, tx + ddx, tx)
            ty = torch.where(m, ty, ty + ddy)
            w = (s.map[B, cy.clamp(0, M - 1), cx.clamp(0, M - 1)] > 0) & ~hit
            D = torch.where(w, t, D)
            side = torch.where(w, torch.where(m, torch.where(stx > 0, 0, 2), torch.where(sty > 0, 1, 3)), side)
            hx = torch.where(w, cx, hx)
            hy = torch.where(w, cy, hy)
            hit |= w
        s.D = D
        wx = px[:, None] + rx * D
        wy = py[:, None] + ry * D
        u = torch.where(side % 2 == 0, wy, wx)
        u = u - u.floor()
        u = torch.where((side == 1) | (side == 2), 1 - u, u)
        ex = s.ex[B, hy.clamp(0, M - 1), hx.clamp(0, M - 1), side] & hit
        fog = lambda q: (1.22 - 0.225 * q).clamp(0, 1)
        yy = torch.arange(H // 2, device=DEV) + 0.5
        hh = F * 0.5 / D
        q = yy[None, :, None] / (2 * hh[:, None, :])
        wall = q < 0.5  # the top and the bottom mirror each other: the floor and the ceiling are sampled at the same points
        RD = (F * 0.5 / yy)[None, :, None]
        fx = px[:, None, None] + rx[:, None, :] * RD
        fy = py[:, None, None] + ry[:, None, :] * RD
        fx = fx - fx.floor()
        fy = fy - fy.floor()
        fr = fog(RD)
        lm = (fx > 0.33) & (fx < 0.67) & (fy > 0.33) & (fy < 0.67)
        near = RD < 2.6
        grid = (((fx * 2) % 1 < 0.07) | ((fy * 2) % 1 < 0.07)) & near
        cl = torch.where(lm, (3.1 * fr * 1.35).clamp(max=3.1), torch.where(grid, 1.05, 1.85) * fr)
        fl = (1.05 + (1.15 - 6.5 * ((fx - 0.5) ** 2 + (fy - 0.5) ** 2)).clamp(0, 1)) * fr
        g = fog(D)
        w0 = torch.where(side % 2 == 0, 2.9, 2.35) - (((((u * 4 + 0.5) % 1 - 0.5).abs() < 0.055) & (D < 2.4))).float()
        up = torch.where(wall, torch.where(q > 0.465, ((w0 - 1) * g)[:, None], (w0 * g)[:, None]), cl)
        lo = torch.where(wall, torch.where(q > 0.43, (0.9 * g)[:, None], (w0 * g)[:, None]), fl)
        b = torch.cat([up.flip(1), lo], 1)
        bi, ci = torch.nonzero(ex, as_tuple=True)
        if len(bi):  # doors with signs: only the columns that have them
            d = D[bi, ci][:, None]
            U = u[bi, ci][:, None]
            y = torch.arange(H, device=DEV) + 0.5 - CY
            v = y[None] / (2 * hh[bi, ci][:, None]) + 0.5
            E = (v > 0) & (v < 1)
            z = b[bi, :, ci]
            v = v.clamp(0, 1)
            G = fog(d)
            door = E & (U > 0.30) & (U < 0.70) & (v > 0.30)
            fr = E & (U > 0.27) & (U < 0.73) & (v > 0.26) & ~door
            z = torch.where(fr, G.expand_as(z), z)
            z = torch.where(door, 0.0, z)
            sg = E & (U > 0.31) & (U < 0.69) & (v > 0.085) & (v < 0.235)
            z = torch.where(sg, (3.0 * (G * 1.5).clamp(0, 1)).expand_as(z), z)
            iu = ((U - 0.335) / 0.33 * 15).floor().long().expand_as(z)
            iv = ((v - 0.105) / 0.11 * 5).floor().long()
            ok = sg & (iu >= 0) & (iu < 15) & (iv >= 0) & (iv < 5)
            T = torch.from_numpy(EXIT).to(DEV)
            z = torch.where(ok & (T[iv.clamp(0, 4), iu.clamp(0, 14)] > 0) & (d < 3.3), 0.0, z)
            b[bi, :, ci] = z
        ch = ((torch.arange(H, device=DEV)[:, None] + torch.arange(W, device=DEV)[None]) % 2)[None]
        h = (b * 2).round().to(torch.uint8)
        return ((h + ch.to(torch.uint8)) // 2).clamp(
            0, 3
        )  # exactly one checkerboard between two shades: clean on screen and in compressed video


from palette import LUT


def color(im, pal=(0x0F, 0x18, 0x28, 0x38)):
    return LUT[np.array(pal)][np.asarray(im)]


if __name__ == "__main__":
    from PIL import Image
    import time

    w = World(24, 7)
    t = time.time()
    fr = []
    for i in range(12):
        fr.append(w.draw().cpu().numpy())
        w.step(w.policy())
    torch.cuda.synchronize()
    print("frames", 12 * 24, "in", round(time.time() - t, 2), "s")
    A = np.stack(fr, 1)  # [world, time]
    S = np.zeros((4 * (H + 6), 6 * (W + 6), 3), np.uint8)
    for i in range(24):
        r, c = divmod(i, 6)
        S[r * (H + 6) : r * (H + 6) + H, c * (W + 6) : c * (W + 6) + W] = color(A[i, 0])
    Image.fromarray(S).save("../data/world.png")
    S = np.zeros((6 * (H + 6), 6 * (W + 6), 3), np.uint8)
    for i in range(3):
        for j in range(12):
            r, c = i * 2 + j // 6, j % 6
            S[r * (H + 6) : r * (H + 6) + H, c * (W + 6) : c * (W + 6) + W] = color(A[i + 3, j])
    Image.fromarray(S).save("../data/walk.png")
