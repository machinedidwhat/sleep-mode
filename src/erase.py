# The same picture without the door: for the first seconds of a room the dream shows no exit, otherwise a third of the wins is plain luck at the start.
# For every pair of pieces: what to replace it with if it shows a door; all the others map to themselves. python erase.py collage_name -> ../data/erase.npz: E[moment, slice, pair]
import sys, torch, numpy as np
from world import World, DEV
from tiles import number
from words import Album

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    al = Album(sys.argv[1])
    n = 400
    J = torch.zeros((7, 8, 64, 64), device=DEV)
    bad = torch.zeros(3, device=DEV)

    def pair(w):
        """words of the same place with doors and without them"""
        k = w.moment()
        q = al.words(number(w.draw(), al.Pf), k)
        e = w.ex
        w.ex = torch.zeros_like(e)
        o = al.words(number(w.draw(), al.Pf), k)
        w.ex = e
        f = lambda x: x[:, 0::2] + x[:, 1::2] * 8
        return k, f(q), f(o)

    with torch.no_grad():
        for seed in range(7000, 7006):
            w = World(n, seed, 0.2)  # twice as many doors: the rare views are the ones that matter
            for t in range(40):
                k, a, b = pair(w)
                m = k < 7
                g = torch.arange(8, device=DEV)[None].expand_as(a)
                J.view(-1).index_add_(
                    0, (k[m][:, None] * 32768 + g[m] * 4096 + a[m] * 64 + b[m]).flatten(), torch.ones(int(m.sum()) * 8, device=DEV)
                )
                w.step(w.policy())
        E = J.argmax(-1)
        E = torch.where(J.sum(-1) > 0, E, torch.arange(64, device=DEV))
        w = World(n, 8123)
        for t in range(40):
            k, a, b = pair(w)
            m = k < 7
            g = torch.arange(8, device=DEV)[None].expand_as(a)
            x = E[k.clamp(max=6)[:, None], g, a]
            d = (a != b) & m[:, None]
            bad += torch.stack([d.sum(), (d & (x != b)).sum(), ((a == b) & (x != a) & m[:, None]).sum()]).float()
            w.step(w.policy())
    print(
        "pairs replaced",
        int((E != torch.arange(64, device=DEV)).sum()),
        "out of 3584; on new rooms: slices with a door",
        int(bad[0]),
        "erased differently",
        int(bad[1]),
        "touched for nothing",
        int(bad[2]),
        "out of",
        400 * 40 * 8,
    )
    np.savez("../data/erase.npz", E=E.cpu().numpy().astype(np.uint8))
