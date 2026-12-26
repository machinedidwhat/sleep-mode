# Turns walks through the rooms into words. 17 small numbers (0..7 each) are the whole memory of the dream:
# 0 is the moment (0 standing, 1-3 quarters of a step, 4-6 quarters of a turn, 7 went through a door); 1-16 are two pieces for each of the 8 slices of the picture.
# python words.py collage_name millions seed output_name
import sys, time, torch, numpy as np
from world import World, DEV
from tiles import NT, number, feat
from collage import encode, paint, load

N = 17


class Album:
    def __init__(s, name):
        s.P, s.D = load()
        s.Pf = feat(s.P)
        f = torch.load(f"../data/{name}.pt")
        s.out, s.C, s.G = f["out"], f["C"], f["G"]
        s.TP = NT // s.G

    def words(s, I, k):
        o = torch.zeros((len(I), 16), dtype=torch.long, device=DEV)
        X = I.view(-1, s.G, s.TP)
        for a in range(7):
            m = torch.nonzero(k == a).flatten()
            if len(m):
                for g in range(s.G):
                    o[m, g * 2 : g * 2 + 2] = encode(X[m, g], s.D, *s.out[a, g])
        return o

    def draw(s, z):
        """words -> tile numbers; a door is a blank screen"""
        o = torch.zeros((len(z), s.G, s.TP), dtype=torch.long, device=DEV)
        for a in range(7):
            m = torch.nonzero(z[:, 0] == a).flatten()
            if len(m):
                for g in range(s.G):
                    o[m, g] = paint(*s.out[a, g], z[m, 1 + g * 2 : 3 + g * 2])
        return o.view(-1, NT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    al = Album(sys.argv[1])
    need = float(sys.argv[2]) * 1e6
    seed = int(sys.argv[3])
    n, T = 400, 48
    Z, A = [], []
    t0 = time.time()
    with torch.no_grad():
        while len(Z) * n * T < need:
            w = World(n, seed)
            seed += 1
            z = []
            a = []
            for _ in range(T):
                im = w.draw()
                k = w.moment()
                q = torch.cat([k[:, None], al.words(number(im, al.Pf), k)], 1)
                q[k == 7, 1:] = 0
                z.append(q.to(torch.uint8))
                q = w.policy()
                a.append(q.to(torch.uint8))
                w.step(q)
            Z.append(torch.stack(z, 1).cpu())
            A.append(torch.stack(a, 1).cpu())
    Z, A = torch.cat(Z), torch.cat(A)
    torch.save((Z, A), f"../data/{sys.argv[4]}.pt")
    print("frames", Z.shape[0] * T, "in", round(time.time() - t0), "s")
