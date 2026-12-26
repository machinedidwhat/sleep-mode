# How far the wall is in each half of a slice, so that the creature can hide around a corner. There is no map on the cartridge, so the answer is written down in advance for every pair of pieces.
# Also here: the flags "an EXIT sign ahead, letters readable" and "a door right in front", and a list of real starting views. python depth.py collage_name -> ../data/depth.npz
import sys, torch, numpy as np
from world import World, DEV, W, M
from tiles import number
from words import Album
from creature import Z as SZ


def ahead(w, n):
    """what is n cells ahead: (a wall, a door on it)"""
    x, y = w.x + w.dx[w.k] * n, w.y + w.dy[w.k] * n
    a = w.wall(x, y)
    return a, a & w.ex[w.b, y.clamp(0, M - 1), x.clamp(0, M - 1), w.k]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    al = Album(sys.argv[1])
    n = 400
    sm = torch.zeros((7, 8, 64, 2), device=DEV)
    ct = torch.zeros((7, 8, 64, 1), device=DEV)
    fl = torch.zeros((4, 2, 64), device=DEV)
    st = []
    with torch.no_grad():
        for seed in range(7000, 7008):
            w = World(n, seed)
            for t in range(48):
                im = w.draw()
                k = w.moment()
                q = al.words(number(im, al.Pf), k)
                d = w.D.view(n, 16, 16).clamp(max=6.0).mean(2).view(n, 8, 2)
                u = q[:, 0::2] + q[:, 1::2] * 8
                ok = torch.nonzero(k < 7).flatten()
                for g in range(8):
                    i = k[ok] * 512 + g * 64 + u[ok, g]
                    sm.view(-1, 2).index_add_(0, i, d[ok, g])
                    ct.view(-1, 1).index_add_(0, i, torch.ones((len(ok), 1), device=DEV))
                a1, e1 = ahead(w, 1)
                a2, e2 = ahead(w, 2)
                a3, e3 = ahead(w, 3)
                r = k == 0
                for j, g in enumerate((3, 4)):
                    fl[0, j].index_add_(0, u[r, g], torch.ones(int(r.sum()), device=DEV))
                    m = r & ~a1 & e2
                    fl[1, j].index_add_(0, u[m, g], torch.ones(int(m.sum()), device=DEV))
                    m = r & e1
                    fl[2, j].index_add_(0, u[m, g], torch.ones(int(m.sum()), device=DEV))
                    m = r & ~a1 & ~a2 & e3
                    fl[3, j].index_add_(0, u[m, g], torch.ones(int(m.sum()), device=DEV))
                m = torch.nonzero(r & ~a1 & ~a2 & ~a3 & ~e2).flatten()[:4].tolist()
                if len(st) < 60 and t % 8 == 0:
                    st += [(torch.cat([k[i : i + 1], q[i]]), im[i]) for i in m]
                w.step(w.policy())
    s8, c8 = sm.view(7, 8, 8, 8, 2), ct.view(7, 8, 8, 8, 1)
    up = s8.sum(3, keepdim=True) / c8.sum(3, keepdim=True).clamp(min=1)
    lo = s8.sum(2, keepdim=True) / c8.sum(2, keepdim=True).clamp(
        min=1
    )  # this pair never showed up in training: take the average for the upper piece, then for the lower one
    fb = torch.where(c8.sum(3, keepdim=True) > 0, up, lo).expand_as(s8).reshape(sm.shape)
    D = torch.where(ct > 0, sm / ct.clamp(min=1), fb)
    z = torch.tensor(SZ, device=DEV)
    N = (z[None, None, None, None] < D[..., None] + 0.2).sum(-1)
    sg = fl[1] / fl[0].clamp(min=1)
    dr = fl[2] / fl[0].clamp(min=1)
    s3 = fl[3] / fl[0].clamp(min=1)
    print("pairs seen", int((ct > 0).sum()), "out of 3584")
    print(
        "sign, share of frames with it for the best pairs",
        [[round(x, 2) for x in sg[j].sort(descending=True)[0][:8].tolist()] for j in (0, 1)],
    )
    print("door right in front", [[round(x, 2) for x in dr[j].sort(descending=True)[0][:8].tolist()] for j in (0, 1)])
    tot = [fl[i].sum(1).tolist() for i in range(3)]
    print(
        "signs caught",
        [round(float((fl[1, j] * (sg[j] > 0.5)).sum() / fl[1, j].sum()), 3) for j in (0, 1)],
        "false",
        [round(float(((fl[0, j] - fl[1, j]) * (sg[j] > 0.5)).sum() / fl[0, j].sum()), 4) for j in (0, 1)],
        "| doors",
        [round(float((fl[2, j] * (dr[j] > 0.5)).sum() / fl[2, j].sum()), 3) for j in (0, 1)],
        "false",
        [round(float(((fl[0, j] - fl[2, j]) * (dr[j] > 0.5)).sum() / fl[0, j].sum()), 4) for j in (0, 1)],
    )
    h3 = torch.stack([s3[0] > 0.5, s3[1] > 0.03])
    print(
        "sign three cells ahead: the left half has its own",
        int(h3[0].sum()),
        "pair, false",
        round(float(((fl[0, 0] - fl[3, 0]) * h3[0]).sum() / fl[0, 0].sum()), 4),
        "; the right half looks like a wall:",
        int(h3[1].sum()),
        "; caught",
        [round(float((fl[3, j] * h3[j]).sum() / fl[3, j].sum()), 3) for j in (0, 1)],
    )
    np.savez(
        "../data/depth.npz",
        sign3=h3.cpu().numpy(),
        N=N.cpu().numpy().astype(np.uint8),
        D=D.cpu().numpy(),
        sign=(sg > 0.5).cpu().numpy(),
        door=(dr > 0.5).cpu().numpy(),
        start=torch.stack([q for q, _ in st]).cpu().numpy(),
    )
    from collage import sheet, picture

    sheet([torch.stack([i for _, i in st])[r * 6 : r * 6 + 6] for r in range(5)], "../data/starts.png")
