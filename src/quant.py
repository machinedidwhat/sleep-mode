# The network in whole numbers, exactly the way the console's CPU computes it: bytes, carries, comparison modulo 256. The cartridge is checked against this copy (check.py).
# python quant.py name -> ../data/name_q.npz and how many bits per frame were lost
import sys, math, numpy as np, torch
from world import DEV
from net import DreamNet, Pairs, load, test, N, K, ACT, ORD

UNIT = 0.2
W = 8


def one(w):
    return np.where(w < 0, w + 255, w).astype(
        np.uint8
    )  # a negative number is stored as w+255: then the carry that falls into the next addition fixes the sum by itself


def two(w):
    return (w & 255).astype(np.uint8)


def spread(s, P, n=600):
    """how far apart the sums inside the groups of eight get: the scale is picked so that the difference fits in a byte"""
    with torch.no_grad():
        z, a, y = P.get(torch.cat([q[torch.arange(n, device=DEV) % len(q)] for q in P.i[:7]]))
        h = s.base(z, a)
        kk = torch.arange(K, device=DEV)[:, None, None]
        q = y[:, s.O].view(K, n, N - 1)
        c = s.r[kk, torch.arange(N - 1, device=DEV), q]
        c = torch.cumsum(c, 2) - c
        X = torch.cat([h[None].expand(1, -1, -1).reshape(-1, s.H), (h.view(K, n, 1, s.H) + s.r0[:, None, None] + c).reshape(-1, s.H)]).view(
            -1, s.H // W, W
        )
        d = X.max(-1)[0] - X.min(-1)[0]
        return torch.quantile(d[torch.randint(0, len(d), (60000,), device=DEV)], 0.9995, dim=0)


def quant(s, P, top=118.0):
    G = s.H // W
    m = 24 if G <= 8 else 32
    sc = (top / spread(s, P)).repeat_interleave(W).detach()
    q = lambda t: (t.detach() * sc).round().clamp(-127, 127).cpu().numpy().astype(np.int64)
    v = s.v.detach().clone()
    v[:, :, :W] += s.o.detach()[:, :, None]
    f = lambda t: ((t - t.max(-1, keepdim=True)[0]) / UNIT + m).round().clamp(0, m).cpu().numpy().astype(np.uint8)
    vk = s.vk.detach().clone()
    return dict(H=s.H, m=m, sc=sc.cpu().numpy(), U=q(s.u).reshape(K, N - 1, 8, s.H), A=q(s.a), R0=q(s.r0), R=q(s.r), V=f(v), VK=f(vk))


def back(s, Q):
    """back to fractions, to measure what the rounding costs"""
    t = DreamNet(s.H).to(DEV)
    t.b = s.b
    g = lambda x: torch.from_numpy(np.asarray(x)).to(DEV).float()
    sc = g(Q["sc"])
    with torch.no_grad():
        t.u.copy_((g(Q["U"]) / sc).view(-1, s.H))
        t.a.copy_(g(Q["A"]) / sc)
        t.r0.copy_(g(Q["R0"]) / sc)
        t.r.copy_(g(Q["R"]) / sc)
        t.v.copy_(g(Q["V"]) * UNIT)
        t.vk.copy_(g(Q["VK"]) * UNIT)
        t.o.zero_()
    return t


def noise(T, G, seed):
    """ready-made random noise, 256 numbers; the higher the temperature, the wilder the dream"""
    u = (np.arange(256) + 0.5) / 256
    g = -np.log(-np.log(u)) * T / (UNIT * (2 if G > 8 else 1))
    g = np.round(g - g.min()).clip(0, 63).astype(np.uint8)
    return np.random.default_rng(seed).permutation(g)


def rnd16(x):
    """xorshift 7-9-8, same as on the cartridge"""
    x ^= (x << 7) & 0xFFFF
    x ^= x >> 9
    x ^= (x << 8) & 0xFFFF
    return x


SDK = (12, 0, 0, 0, 8, 0, 4, 0)
SDB = (
    -1,
    -1,
    -1,
    15,
    0,
    -1,
    -1,
    -1,
    -1,
    13,
    -1,
    -1,
    4,
    -1,
    14,
    -1,
)  # [previous moment * 4 + new]: backing away from a door; changed your mind, and it is in front of you again


def rows(o, k, far, sid, near):
    """which words the cartridge holds, as a row of the table from hold.py: o is the previous moment, k the new one, far: an EXIT sign three cells ahead, sid: doors on the side walls (the bits are explained in depth() in rom.py), near: a door right in front; -1: the network picks everything itself"""
    t = lambda *x: torch.tensor(x, device=k.device)
    w = torch.where
    a, b = sid & 3, sid & 12
    r = torch.full_like(k, -1)
    v = w(k == 0, w((sid & t(*SDK)[o]) == 0, 4, -1), w(b >= 8, t(-1, -1, -1, -1, -1, 7, 8, -1)[k], t(-1, -1, -1, -1, 6, 5, -1, -1)[k]))
    r = w((b > 0) & ((k >= 4) & (o > 0) | (k == 0) & (o >= 4)), v, r)
    r = w((a > 0) & (k == 1) & (o == 0), w(a == 2, 11, 9), r)
    r = w((a > 0) & (k == 2) & (o == 1), w(a == 2, 12, 10), r)
    r = w(far & ((k > 0) & (k < 4) & ~((k == 3) & (o == 0)) | (k == 0) & (o == 3)), k, r)
    return w((near > 0) & (k < 4) & (o < 4), t(*SDB)[(o * 4 + k).clamp(max=15)], r)


class Exact:
    """an exact copy of the console's arithmetic; runs a whole batch of dreams at once"""

    def __init__(s, Q, T=(0.35, 0.75), dev=DEV):
        t = lambda x: torch.from_numpy(np.asarray(x).astype(np.int32)).to(dev)
        s.H = Q["H"]
        s.G = s.H // W
        s.dev = dev
        s.U, s.A, s.R0, s.R, s.V, s.VK = t(one(Q["U"])), t(one(Q["A"])), t(two(Q["R0"])), t(two(Q["R"])), t(Q["V"]), t(Q["VK"])
        s.nz = t(np.stack([noise(x, s.G, i + 1) for i, x in enumerate(T)]))
        s.i8 = torch.arange(8, device=dev)

    def win(s, h):
        """in every group of eight: compare by the sign of the byte difference, the first one wins a tie"""
        h = h.view(-1, s.G, W)
        b = h[..., 0].clone()
        x = torch.zeros_like(b)
        for j in range(1, W):
            t = ((b - h[..., j]) & 255) >= 128
            b = torch.where(t, h[..., j], b)
            x = torch.where(t, j, x)
        return x

    def out(s, V, x, nz, r):
        """V [B,H,8]; x: the winners; r: where to take the noise from. The smaller number wins a tie"""
        g = torch.arange(s.G, device=s.dev)
        v = V[torch.arange(len(x), device=s.dev)[:, None], g * W + x]
        a = v.sum(1) if s.G <= 8 else (v[:, : s.G // 2].sum(1) + v[:, s.G // 2 :].sum(1)) >> 1
        a = a + nz[(r[:, None] + 7 - s.i8) & 255]
        assert int(a.max()) < 256
        f = a.flip(1)
        return 7 - (f.shape[1] - 1 - f.flip(1).argmax(1))

    def base(s, z, a):
        k = z[:, 0]
        h = s.U[k, 0, z[:, 1]]
        c = torch.zeros_like(h)
        for i in range(1, N - 1):
            h = h + s.U[k, i, z[:, i + 1]] + c
            c = h >> 8
            h = h & 255
        return (h + s.A[k, a] + c) & 255

    @torch.no_grad()
    def dream(s, z, a, r=None, hot=1, far=None, sid=None, near=None):
        """r [B,N]: random bytes; far [B]: an EXIT sign three cells ahead; sid [B]: doors on the side walls. While you step or turn towards an exit, the cartridge holds its words (hold.py says why)"""
        B = len(z)
        r = torch.randint(0, 256, (B, N), device=s.dev) if r is None else r
        h = s.base(z, a)
        y = torch.zeros_like(z)
        k = s.out(s.VK[z[:, 0]], s.win(h), s.nz[0], r[:, 0])
        y[:, 0] = k
        e = k.clamp(max=K - 1)
        h = (h + s.R0[e]) & 255
        o = z[:, 0]
        hold = far is not None or sid is not None or near is not None
        zz = torch.zeros_like(k)
        if hold:
            W_ = torch.from_numpy(np.load("../data/hold.npz")["W"].astype(np.int64)).to(s.dev)
            pw = torch.cat([W_, torch.full((1, N - 1), 255, device=s.dev)])[
                rows(o, k, zz > 0 if far is None else far, zz if sid is None else sid, zz if near is None else near)
            ]
        for j, n in enumerate(ORD[1:]):
            t = s.out(s.V[e, j], s.win(h), s.nz[hot], r[:, j + 1])
            if hold:
                t = torch.where(pw[:, j] < 8, pw[:, j], t)
            y[:, n] = t
            h = (h + s.R[e, j, t]) & 255
        y[k == 7, 1:] = 0
        return y


def ready(nm):
    """the network after whole-number training -> cartridge tables. They are saved once: rounding differs a little between a GPU and a CPU, and this way everyone builds the same cartridge, byte for byte"""
    import os

    p = f"../data/{nm}_q.npz"
    if os.path.exists(p):
        return {k: v if v.ndim else v.item() for k, v in np.load(p).items()}
    from finetune import UNIT as U_

    H, _, d, sc, m = torch.load(f"../data/{nm}.pt")
    assert U_ == UNIT
    q = lambda t: (t.cpu() * sc).round().clamp(-127, 127).numpy().astype(np.int64)
    f = lambda t: ((t - t.max(-1, keepdim=True)[0]) / UNIT + m).round().clamp(0, m).cpu().numpy().astype(np.uint8)
    v = d["v"].clone()
    v[:, :, :W] += d["o"][:, :, None]
    Q = dict(H=H, m=m, sc=sc.numpy(), U=q(d["u"]).reshape(K, N - 1, 8, H), A=q(d["a"]), R0=q(d["r0"]), R=q(d["r"]), V=f(v), VK=f(d["vk"]))
    np.savez_compressed(p, **Q)
    return Q


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    nm = sys.argv[1]
    H, _, d = torch.load(f"../data/{nm}.pt")
    s = DreamNet(H).to(DEV)
    s.load_state_dict(d)
    s.b = 448
    te = Pairs(*load(["words_t"]))
    Q = quant(s, te)
    a, b = test(s, te), test(back(s, Q), te)
    print(
        f"{nm}: was {a['w']:.3f} bits per frame, in whole numbers {b['w']:.3f}; moment {a['m']:.4f} -> {b['m']:.4f}; words right {a['ok']:.4f} -> {b['ok']:.4f}"
    )
    np.savez(f"../data/{nm}_q.npz", **Q)
