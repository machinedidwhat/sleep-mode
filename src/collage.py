# A picture as a collage. The moment (where the eye is inside a step or a turn, 7 of them) is given along with the frame, like the button: from a frame that is all wallpaper you could not guess it.
# For each moment and each of the G slices two layers of pieces are fitted; the upper one covers the lower one wherever it is not transparent. The fit is exact: all
# combinations are tried and a piece gets the tile with the smallest total difference. The search gets stuck, so there are several starts and the best one is kept.
# python collage.py slices name lower upper [starts]
import sys, time, torch, numpy as np
from world import DEV, W, H, color
from tiles import COL, ROW, NT


def fit(X, D, C, S=12, its=40, swaps=40, seed=0, T0=200.0, T1=1.0, lam=0.02):
    """X [n,TP]: tile numbers of a slice; D[k,I]: the price of putting k where I belongs. Returns the lower pieces R1, the upper pieces R2 and where the upper one is visible.
    S chains at once: annealing, then swaps, where the least needed piece gives its place to whatever is drawn worst; if that made it worse, undo
    """
    g = torch.Generator(DEV)
    g.manual_seed(seed)
    n, TP = X.shape
    K = len(D)
    c1, c2 = C
    X = X.long()
    T0, T1 = T0 * TP / 64, T1 * TP / 64
    pk = lambda c: X[torch.randint(0, n, (S * c,), generator=g, device=DEV)].view(S, c, TP).clone()
    R1, R2 = pk(c1), pk(c2)
    pos = torch.arange(TP, device=DEV)
    x = pos // ROW
    cs = TP // ROW
    Q = torch.arange(S, device=DEV)
    u = torch.rand((S, c2, 3), generator=g, device=DEV)
    s = u[..., :1] * cs
    fl = Q[:, None, None] % 2 == 0
    A = torch.where(fl, x[None, None] <= s, x[None, None] >= s) | (u[..., 1:2] < 0.3)
    OH = X.T[None]
    em = lambda R: D[R[..., None, :], X]  # [S,c,n,TP]

    def best(q):
        c = q.shape[1]
        H_ = torch.zeros((S * c, TP, K), device=DEV)
        H_.scatter_add_(2, OH.expand(S * c, -1, -1), q.reshape(S * c, n, TP).transpose(1, 2))
        v, k = (H_ @ D.T).min(-1)
        return k.view(S, c, TP), v.view(S, c, TP)

    def cost(R1, R2, A):
        a = A.float()
        e1, e2 = em(R1), em(R2)
        return e1, (e2 * a[:, :, None]).sum(-1)[:, :, None] + torch.einsum("sap,sbnp->sabn", 1 - a, e1)  # [S,c2,c1,n]

    def step(R1, R2, A, T):
        e1, L = cost(R1, R2, A)
        w = torch.softmax((-L / T).view(S, -1, n), 1).view_as(L)
        u2 = w.sum(2)
        k2, o2 = best(u2[..., None].expand(-1, -1, -1, TP))
        t2 = torch.einsum("sabn,sbnp->sap", w, e1)
        m = u2.sum(-1, keepdim=True) > 1e-3
        R2 = torch.where(m, k2, R2)
        A = torch.where(m, o2 + lam * u2.sum(-1, keepdim=True) < t2, A)
        u1 = torch.einsum("sabn,sap->sbnp", w, 1 - A.float())
        k1, _ = best(u1)
        return torch.where(u1.sum(2) > 1e-3, k1, R1), R2, A, L, w

    def worst(L):
        return X[torch.multinomial(L.view(S, -1, n).min(1)[0] ** 1.5 + 1e-3, 1, generator=g)[:, 0]]

    for i in range(its):
        R1, R2, A, L, w = step(R1, R2, A, T0 * (T1 / T0) ** (i / (its - 1)))
        if i < its * 0.75:  # a piece that nobody needs goes to the worst drawn spot
            ex = worst(L)
            for R, d, c in ((R1, w.sum((1, 3)), c1), (R2, w.sum((2, 3)), c2)):
                v, j = d.min(1)
                q = v < n * 0.12 / c
                R[Q[q], j[q]] = ex[q]
    L = cost(R1, R2, A)[1]
    now = L.view(S, -1, n).min(1)[0].mean(1)
    for i in range(swaps):
        r1, r2, a = R1.clone(), R2.clone(), A.clone()
        low = i % 2 == 0
        m = L.min(1)[0] if low else L.min(2)[0]
        c = c1 if low else c2
        t = torch.topk(m, 2, 1, largest=False)
        loss = torch.zeros((S, c), device=DEV).scatter_add_(
            1, t.indices[:, 0], t.values[:, 1] - t.values[:, 0]
        )  # what it costs to remove a piece
        j = (loss * (0.3 + torch.rand((S, c), generator=g, device=DEV))).argmin(1)
        ex = worst(L)
        if low:
            r1[Q, j] = ex
        else:
            r2[Q, j] = ex
            z = torch.rand((S, 3), generator=g, device=DEV)
            b = z[:, :1] * cs
            a[Q, j] = torch.where(z[:, 1:2] < 0.4, x[None] <= b, torch.where(z[:, 1:2] < 0.8, x[None] >= b, True))
        for _ in range(5):
            r1, r2, a, _l, _w = step(r1, r2, a, T1)
        l = cost(r1, r2, a)[1]
        v = l.view(S, -1, n).min(1)[0].mean(1)
        ok = v < now
        R1 = torch.where(ok[:, None, None], r1, R1)
        R2 = torch.where(ok[:, None, None], r2, R2)
        A = torch.where(ok[:, None, None], a, A)
        now = torch.where(ok, v, now)
        L = torch.where(ok[:, None, None, None], l, L)
    b = now.argmin()
    return (R1[b].clone(), R2[b].clone(), A[b].clone()), now


def paint(R1, R2, A, z):
    return torch.where(A[z[:, 1]], R2[z[:, 1]], R1[z[:, 0]])


def encode(X, D, R1, R2, A):
    """the best combination of pieces for every slice, by trying them all"""
    out = []
    a = A.float()
    for q in X.long().split(4000):
        e1, e2 = D[R1[:, None], q], D[R2[:, None], q]
        L = (e2 * a[:, None]).sum(-1)[:, None] + torch.einsum("ap,bnp->abn", 1 - a, e1)
        k = L.view(-1, len(q)).argmin(0)
        out.append(torch.stack([k % len(R1), k // len(R1)], 1))
    return torch.cat(out)


def picture(P, I):
    return P[I.long()].view(-1, COL, ROW, 8, 8).permute(0, 2, 3, 1, 4).reshape(-1, H, W)


def sheet(rows, path, n=6):
    """rows: a list of frame batches [n,H,W]; every batch is one row of the sheet"""
    from PIL import Image

    S = np.zeros((len(rows) * (H + 3), n * (W + 4), 3), np.uint8)
    for r, q in enumerate(rows):
        for c in range(min(n, len(q))):
            S[r * (H + 3) : r * (H + 3) + H, c * (W + 4) : c * (W + 4) + W] = color(q[c].cpu().numpy())
    Image.fromarray(S).save(path)


def load():
    Q = np.load("../data/tiles.npz")
    P, D = [torch.from_numpy(Q[k]).to(DEV) for k in "PD"]
    P = P.long()
    D = D.float()
    sg = ((P == 3).any(1) & (P == 0).any(1)).float()
    return P, D * (1 + 1.5 * sg)[None]  # signs must not be wrong: people look at them


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    G = int(sys.argv[1])
    name = sys.argv[2]
    C = (int(sys.argv[3]), int(sys.argv[4]))
    S = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    t0 = time.time()
    P, D = load()
    Q = np.load("../data/tile_frames.npz")
    A, B = [torch.from_numpy(Q[k]).to(DEV) for k in "AB"]
    TP = NT // G
    a, b = [torch.from_numpy(np.load(f"../data/{k}_m.npy")).to(DEV).flatten().long() for k in ("frames", "frames_t")]
    out = {}
    J = torch.zeros_like(B).long()
    cost = []
    sp = []
    for k in range(7):
        X = A[a == k]
        X = X[torch.randperm(len(X), device=DEV)[:3000]].view(-1, G, TP)
        Y = B[b == k].view(-1, G, TP)
        r = torch.zeros((len(Y), G, TP), dtype=torch.long, device=DEV)
        for g in range(G):
            f, L = fit(X[:, g], D, C, S, seed=k * 8 + g)
            sp.append((L.min() / L.mean()).item())
            z = encode(Y[:, g], D, *f)
            r[:, g] = paint(*f, z)
            out[k, g] = f
        J[b == k] = r.view(-1, NT)
        cost.append(round((P[J[b == k]] == P[B[b == k].long()]).float().mean().item(), 4))
    ok = (P[J] == P[B.long()]).float().mean().item()
    print(
        f"DONE {name}: {G} slices, layers {C}: dots right {ok:.4f}, tiles exact {(J==B).float().mean().item():.4f}, by moment {cost}, best start against the average {np.mean(sp):.3f}, memory for the pieces {7*G*sum(C)*TP/1024:.0f} KB, {round(time.time()-t0)} s"
    )
    torch.save(dict(out=out, C=C, G=G), f"../data/{name}.pt")
    k = torch.arange(5, len(B), 331)[:18]
    L = []
    for r in range(3):
        L += [picture(P, B[k[r * 6 : r * 6 + 6]]), picture(P, J[k[r * 6 : r * 6 + 6]])]
    sheet(L, f"../data/{name}.png")
