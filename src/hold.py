# Where the dream gets help remembering. The network only sees the previous picture, so it kept losing the exit halfway there, and that looked like a bug and not like a dream:
# - an EXIT sign three cells ahead disappeared within one step in every third dream;
# - a door on a side wall almost always disappeared: take a step and it is past the edge of the frame, turn towards it and there is a bare wall.
# So the cartridge itself holds the few words that show the exit, and the network dreams up the rest around them. This script finds which words to hold: the most common ones in real rooms.
# python hold.py collage_name -> ../data/hold.npz: W[row,16] in the order the network picks words (255: it picks this one itself); B[64]: how to recognise a door on the side (1 left, 2 right); S: which slice to look at for it
import sys, torch, numpy as np
from world import World, DEV, M
from tiles import number
from words import Album
from net import ORD
from depth import ahead

FAR, VID, L5, L4, R5, R6, L1, L2, R1, R2, B1, B2, B3 = 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
NW = 16  # rows of W: 0-3 a sign three cells ahead (0: arrived, 1-3: quarters of a step); then a door: right in front; turning to the left one, to the right one; stepping past the left one, past the right one; backing away from a door (to read the sign)


def side(w, d, n):
    """is there a door on the side wall n cells ahead: d=3 left, 1 right"""
    x, y = w.x + w.dx[w.k] * n, w.y + w.dy[w.k] * n
    k = (w.k + d) % 4
    X, Y = x + w.dx[k], y + w.dy[k]
    ok = w.wall(X, Y) & w.ex[w.b, Y.clamp(0, M - 1), X.clamp(0, M - 1), k]
    for i in range(1, n + 1):
        ok &= ~w.wall(w.x + w.dx[w.k] * i, w.y + w.dy[w.k] * i)
    return ok


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    al = Album(sys.argv[1])
    n = 400
    J = torch.zeros((4, 4096), device=DEV)
    C = torch.zeros((2, 2, 8, 64), device=DEV)
    R = {i: [] for i in range(VID, NW)}
    with torch.no_grad():
        for seed in range(7000, 7006):
            w = World(n, seed)
            for t in range(48):
                k = w.moment()
                q = al.words(number(w.draw(), al.Pf), k)
                a1, _ = ahead(w, 1)
                a2, e2 = ahead(w, 2)
                _, e3 = ahead(w, 3)
                m = torch.nonzero(((k > 0) & (k < 4) & ~a1 & ~a2 & e3) | ((k == 0) & ~a1 & e2)).flatten()
                if len(m):
                    J.view(-1).index_add_(
                        0, k[m] * 4096 + q[m, 6] + q[m, 7] * 8 + q[m, 8] * 64 + q[m, 9] * 512, torch.ones(len(m), device=DEV)
                    )
                r = k == 0
                u = q[:, 0::2] + q[:, 1::2] * 8
                d = w.door()
                s = [side(w, 3, 1), side(w, 1, 1)]
                b = side(w, 1, 0)
                for j in (0, 1):
                    for g in range(8):
                        C[0, j, g].index_add_(0, u[r, g], torch.ones(int(r.sum()), device=DEV))
                        m = r & s[j]
                        C[1, j, g].index_add_(0, u[m, g], torch.ones(int(m.sum()), device=DEV))
                for i, m in (
                    (VID, r & d),
                    (L5, (k == 5) & d),
                    (L4, (k == 4) & d),
                    (R5, (k == 5) & b),
                    (R6, (k == 6) & b),
                    (L1, (k == 1) & s[0]),
                    (L2, (k == 2) & s[0]),
                    (R1, (k == 1) & s[1]),
                    (R2, (k == 2) & s[1]),
                    (B1, (k == 1) & ~a1 & e2),
                    (B2, (k == 2) & ~a1 & e2),
                    (B3, (k == 3) & ~a1 & e2),
                ):
                    R[i].append(q[m])
                w.step(w.policy())
    W = np.full((NW, 16), 255, np.uint8)
    b = J.argmax(1)
    W[:4, :4] = torch.stack([b & 7, b >> 3 & 7, b >> 6 & 7, b >> 9 & 7], 1).cpu().numpy()
    for c in range(4):
        print(
            "sign, moment",
            c,
            "words",
            W[c, :4].tolist(),
            "cover",
            round(float(J[c].max() / J[c].sum()), 3),
            "of all such frames, out of",
            int(J[c].sum()),
        )
    for i, nm, G in (
        (VID, "door right in front", (2, 3, 4, 5)),
        (L5, "turning to the left one, half", (0, 1)),
        (L4, "turning to the left one, almost", (0, 1, 2, 3)),
        (R5, "turning to the right one, half", (6, 7)),
        (R6, "turning to the right one, almost", (4, 5, 6, 7)),
        (L1, "stepping past the left one, quarter", (0, 1)),
        (L2, "stepping past the left one, half", (0,)),
        (R1, "stepping past the right one, quarter", (6, 7)),
        (R2, "stepping past the right one, half", (7,)),
        (B1, "backing away, three quarters", (3, 4)),
        (B2, "backing away, half", (3, 4)),
        (B3, "backing away, quarter", (2, 3, 4, 5)),
    ):
        q = torch.cat(R[i])
        x = [y for g in G for y in (2 * g, 2 * g + 1)]
        v, c = torch.unique(q[:, x], dim=0, return_counts=True)
        v = v[c.argmax()].tolist()
        for a, y in zip(x, v):
            W[i, ORD[1:].index(a + 1)] = y
        print(nm, "slices", G, "words", v, "cover", round(float(c.max() / c.sum()), 3), "out of", len(q))
    H = C[1] / C[0].clamp(min=1) > 0.6
    S = [max(range(8), key=lambda g: float((C[1, j, g] * H[j, g]).sum() - 3 * ((C[0, j, g] - C[1, j, g]) * H[j, g]).sum())) for j in (0, 1)]
    B = sum(H[j, S[j]].cpu().numpy().astype(np.uint8) << j for j in (0, 1))
    for j in (0, 1):
        g = S[j]
        print(
            ("left", "right")[j],
            "recognised by slice",
            g,
            "pairs",
            int(H[j, g].sum()),
            "caught",
            round(float((C[1, j, g] * H[j, g]).sum() / C[1, j, g].sum()), 3),
            "false",
            round(float(((C[0, j, g] - C[1, j, g]) * H[j, g]).sum() / C[0, j, g].sum()), 5),
            "views with it",
            int(C[1, j, g].sum()),
            "out of",
            int(C[0, j, g].sum()),
        )
    np.savez("../data/hold.npz", W=W, B=B, S=np.array(S))
