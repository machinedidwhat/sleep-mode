# Training continued in whole numbers: at every step the weights are rounded the way they will sit on the cartridge, and the network gets used to its own coarse memory.
# It also squeezes the spread of the sums: the difference inside a group of eight has to fit in a byte. python finetune.py from to minutes [scale]
import sys, time, math, torch, torch.nn as nn, torch.nn.functional as Fn, numpy as np
from torch.func import functional_call
from world import DEV
from net import DreamNet, Pairs, load, spoil, test, N, K

UNIT = 0.2
W = 8
LIM = 122.0


def ste(w, q):
    return w + (q - w).detach()


def fake(s, sc, m):
    """the weights the way the CPU will see them"""
    h = lambda t: ste(t, (t * sc).round().clamp(-127, 127) / sc)

    def out(t):
        r = t - t.max(-1, keepdim=True)[0]
        return ste(r, ((r / UNIT + m).round().clamp(0, m) - m) * UNIT)

    v = torch.cat([s.v[:, :, :W] + s.o[:, :, None], s.v[:, :, W:]], 2)
    return dict(u=h(s.u), a=h(s.a), r0=h(s.r0), r=h(s.r), v=out(v), vk=out(s.vk), o=torch.zeros_like(s.o))


def spread(p, s, z, a, y, sc):
    """the spread of the sums inside the groups of eight, in units of a byte"""
    b = len(y) // 8
    h = Fn.embedding_bag(z[:, 0:1] * (N - 1) * 8 + s.iu + z[:, 1:], p["u"], mode="sum") + p["a"][z[:, 0], a]
    q = y[: K * b, s.O].view(K, b, N - 1)
    kk = torch.arange(K, device=DEV)[:, None, None]
    c = p["r"][kk, torch.arange(N - 1, device=DEV), q]
    c = torch.cumsum(c, 2) - c
    X = (
        torch.cat([h, (h[: K * b].view(K, b, 1, s.H) + p["r0"][:, None, None] + c).reshape(-1, s.H)]).view(-1, s.H // W, W)
        * sc.view(-1, W)[None]
    )
    return X.max(-1)[0] - X.min(-1)[0]


def tester(s, sc, m, te):
    t = DreamNet(s.H).to(DEV)
    t.b = s.b
    t.load_state_dict({**s.state_dict(), **{k: v.detach() for k, v in fake(s, sc, m).items()}})
    return test(t, te)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    src, dst, mins = sys.argv[1], sys.argv[2], float(sys.argv[3])
    H, _, d = torch.load(f"../data/{src}.pt")
    s = DreamNet(H).to(DEV)
    s.load_state_dict(d)
    s.b = 448
    m = 24 if H // W <= 8 else 32
    sc = torch.full((H,), float(sys.argv[4]) if len(sys.argv) > 4 else 3.2, device=DEV)
    torch.manual_seed(2)
    tr = Pairs(*load(["words_1", "words_2"]))
    te = Pairs(*load(["words_t"]))
    o = torch.optim.AdamW(s.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=2e-3)
    wt = tr.f * 8
    log = open(f"../data/{dst}.log", "w", encoding="utf-8")
    t0 = time.time()
    i = 0
    while (el := (time.time() - t0) / 60) < mins:
        f = el / mins
        lr = 3e-3 * min(1, i / 300) * (0.5 + 0.5 * math.cos(math.pi * f)) + 1e-5
        for g in o.param_groups:
            g["lr"] = lr
        z, a, y = tr.batch(s.b)
        z = spoil(z, 0.25)
        p = fake(s, sc, m)
        ml, l, q = functional_call(s, p, (z, a, y, max(0.0, 0.25 * (1 - f * 1.5))))
        S = spread(p, s, z, a, y, sc)
        pen = (Fn.relu(S - (LIM - 10)) ** 2).mean() * 0.02
        loss = (
            Fn.cross_entropy(l.flatten(0, 2), q.flatten()) * (N - 1)
            + (Fn.cross_entropy(ml, y[:, 0], reduction="none").view(8, -1).mean(1) * wt).mean() * 4
            + pen
        )
        o.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(s.parameters(), 2.0)
        o.step()
        i += 1
        if i % 1000 == 0:
            q = tester(s, sc, m, te)
            print(
                f'{el:.1f} min, step {i}: {q["w"]:.3f} bits per frame, moment {q["m"]:.4f}, words right {q["ok"]:.4f}, spread over the limit {float((S>127).float().mean()):.5f}',
                file=log,
                flush=True,
            )
    q = tester(s, sc, m, te)
    print(
        f'DONE {dst}: in whole numbers {q["w"]:.3f} bits per frame, moment {q["m"]:.4f}, words right {q["ok"]:.4f}, spread over the limit {float((S>127).float().mean()):.5f}, steps {i}',
        file=log,
        flush=True,
    )
    torch.save((H, W, s.state_dict(), sc.cpu(), m), f"../data/{dst}.pt")
    import os

    if os.path.exists(f"../data/{dst}_q.npz"):
        os.remove(f"../data/{dst}_q.npz")  # the saved whole numbers belong to the old weights
