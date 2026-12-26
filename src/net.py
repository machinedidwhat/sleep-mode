# The dreaming network itself. In: the 17 words of the previous picture and the button. Out: the 17 words of the next one. Words are picked one at a time and each sees the ones already picked.
# All of it is shaped for the console's 8-bit CPU: add up table rows, keep one winner in every group of eight neurons, add up the winners' rows, take the largest. No multiplication.
# Every moment of a step has its own tables. There is no map and no wall anywhere, only what the network figured out from watching walks. python net.py name neurons minutes [group]
import sys, time, math, torch, torch.nn as nn, torch.nn.functional as Fn, numpy as np
from world import DEV

N = 17
K = 7
ACT = 5
ORD = [0] + [
    1 + g * 2 + v for g in (3, 4, 2, 5, 1, 6, 0, 7) for v in (0, 1)
]  # the moment first, then the slices from the middle to the edges


def pick(l, temp):
    return (l - torch.log(-torch.log(torch.rand_like(l).clamp(1e-9, 1 - 1e-9))) * temp).argmax(-1)


class DreamNet(nn.Module):
    def __init__(s, H, W=8):
        super().__init__()
        s.H, s.W = H, W
        r = lambda *q, k=0.3: nn.Parameter(torch.randn(*q) * k)
        s.u = r(K * (N - 1) * 8, H)
        s.a = r(K, ACT, H, k=0.5)
        s.r0 = r(K, H)
        s.r = r(K, N - 1, 8, H)
        s.v = r(K, N - 1, H, 8, k=0.2)
        s.o = nn.Parameter(torch.zeros(K, N - 1, 8))
        s.vk = r(K, H, 8, k=0.2)  # r[k,j] is the word picked at step j+1, v[k,j] is its output
        s.register_buffer("iu", torch.arange(N - 1) * 8)
        s.register_buffer("O", torch.tensor(ORD[1:]))

    def win(s, h, tau=0.0):
        h = h.reshape(*h.shape[:-1], s.H // s.W, s.W)
        q = h - torch.log(-torch.log(torch.rand_like(h).clamp(1e-9, 1 - 1e-9))) * tau if tau else h
        p = torch.softmax(h, -1)
        w = Fn.one_hot(q.argmax(-1), s.W).to(p.dtype)
        return (w + p - p.detach()).flatten(-2)

    def base(s, z, a):
        return Fn.embedding_bag(z[:, 0:1] * (N - 1) * 8 + s.iu + z[:, 1:], s.u, mode="sum") + s.a[z[:, 0], a]

    def forward(s, z, a, y, tau=0.0):
        """y is [7*b + the rest]: the first 7*b rows hold b examples for every new moment; the rest only need the moment"""
        h = s.base(z, a)
        m = torch.einsum("bh,bho->bo", s.win(h, tau), s.vk[z[:, 0]])
        b = s.b
        q = y[: K * b, s.O].view(K, b, N - 1)
        kk = torch.arange(K, device=h.device)[:, None, None]
        c = s.r[kk, torch.arange(N - 1, device=h.device), q]
        c = torch.cumsum(c, 2) - c
        w = s.win((h[: K * b].view(K, b, 1, s.H) + s.r0[:, None, None] + c), tau)
        return m, torch.einsum("kbjh,kjho->kbjo", w, s.v) + s.o[:, None], q

    @torch.no_grad()
    def dream(s, z, a, temp=1.0, tk=0.5):
        h = s.base(z, a)
        y = torch.zeros_like(z)
        k = pick(torch.einsum("bh,bho->bo", s.win(h), s.vk[z[:, 0]]), tk)
        y[:, 0] = k
        e = k.clamp(max=K - 1)
        h = h + s.r0[e]
        for j, n in enumerate(ORD[1:]):
            t = pick(torch.einsum("bh,bho->bo", s.win(h), s.v[e, j]) + s.o[e, j], temp)
            y[:, n] = t
            h = h + s.r[e, j, t]
        y[k == 7, 1:] = 0
        return y


def load(names):
    Q = [torch.load(f"../data/{i}.pt") for i in names]
    return torch.cat([q[0] for q in Q]).to(DEV), torch.cat([q[1] for q in Q]).to(DEV)


class Pairs:
    """pairs of neighbouring frames, sorted by the new moment"""

    def __init__(s, Z, A):
        s.Z, s.A = Z, A
        T = Z.shape[1]
        o = Z[:, :-1, 0].flatten()
        y = Z[:, 1:, 0].flatten()
        s.i = [torch.nonzero((y == k) & (o != 7)).flatten() for k in range(8)]
        s.T = T
        n = torch.tensor([len(q) for q in s.i], device=DEV).float()
        s.f = n / n.sum()

    def get(s, i):
        b, t = i // (s.T - 1), i % (s.T - 1)
        return s.Z[b, t].long(), s.A[b, t].long(), s.Z[b, t + 1].long()

    def batch(s, b):
        return s.get(torch.cat([q[torch.randint(0, len(q), (b,), device=DEV)] for q in s.i]))


def spoil(z, q):
    """damage the previous frame: on the console the network gets its own dreams back, not clean frames, and has to be able to repair them"""
    B = len(z)
    p = (torch.rand(B, 1, device=DEV) ** 2.5) * q
    m = torch.rand(z.shape, device=DEV) < p
    m[:, 0] = False
    r = torch.where(torch.rand(B, 1, device=DEV) < 0.5, torch.randint_like(z, 8), z[torch.randperm(B, device=DEV)])
    return torch.where(m, r, z)


@torch.no_grad()
def test(s, P, n=2400):
    """bits per frame: the moment + the other words, averaged with the real share of each moment"""
    b = s.b
    s.b = n
    z, a, y = P.get(torch.cat([q[torch.arange(n, device=DEV) % len(q)] for q in P.i]))
    m, l, q = s(z, a, y)
    s.b = b
    cm = Fn.cross_entropy(m, y[:, 0], reduction="none").view(8, n).mean(1)
    c = Fn.cross_entropy(l.flatten(0, 2), q.flatten(), reduction="none").view(K, n, N - 1).mean(1)
    f = P.f
    g = f[:K] / f[:K].sum()
    L = math.log(2)
    return dict(
        m=(cm * f).sum().item() / L,
        w=(c.sum(1) * g).sum().item() / L,
        k=(c.sum(1) / L).tolist(),
        ok=((l.argmax(-1) == q).float().mean((1, 2)) * g).sum().item(),
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    name, H, mins = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    W = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    torch.manual_seed(1)
    tr = Pairs(*load(sys.argv[5].split(",") if len(sys.argv) > 5 else ["words_1", "words_2"]))
    te = Pairs(*load(["words_t"]))
    s = DreamNet(H, W).to(DEV)
    s.b = 448
    o = torch.optim.AdamW(s.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=2e-3)
    t0 = time.time()
    i = 0
    log = open(f"../data/{name}.log", "w", encoding="utf-8")
    wt = tr.f * 8
    while (el := (time.time() - t0) / 60) < mins:
        f = el / mins
        lr = 8e-3 * min(1, i / 300) * (0.5 + 0.5 * math.cos(math.pi * f)) + 2e-5
        for g in o.param_groups:
            g["lr"] = lr
        z, a, y = tr.batch(s.b)
        m, l, q = s(spoil(z, 0.25 * min(1, f * 4)), a, y, max(0.0, 0.5 * (1 - f * 1.4)))
        loss = (
            Fn.cross_entropy(l.flatten(0, 2), q.flatten()) * (N - 1)
            + (Fn.cross_entropy(m, y[:, 0], reduction="none").view(8, -1).mean(1) * wt).mean() * 4
        )
        o.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(s.parameters(), 2.0)
        o.step()
        i += 1
        if i % 1000 == 0:
            q = test(s, te)
            print(
                f'{el:.1f} min, step {i}: test {q["w"]:.2f} bits per frame, moment {q["m"]:.3f}, words right {q["ok"]:.4f}',
                file=log,
                flush=True,
            )
    q = test(s, te)
    print(
        f'DONE {name}: {H} neurons in groups of {W}, {q["w"]:.2f} bits per frame, moment {q["m"]:.3f}, words right {q["ok"]:.4f}, by moment {[round(x,1) for x in q["k"]]}, weights {sum(p.numel() for p in s.parameters())}, steps {i}',
        file=log,
        flush=True,
    )
    torch.save((H, W, s.state_dict()), f"../data/{name}.pt")
