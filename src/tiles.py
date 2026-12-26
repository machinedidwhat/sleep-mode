# The set of 8x8 tiles for the dream (it goes into the cartridge's picture memory). python tiles.py -> ../data/tiles.npz: P is the drawings, K x 64, D[k,I] is how bad it looks to put k where I belongs; ../data/tile_frames.npz: the frames as tile numbers
import time, torch, numpy as np, torch.nn.functional as Fn
from world import DEV, W, H
from frames import unpack

COL, ROW = W // 8, H // 8
NT = COL * ROW
K_ = 208  # the other 48 tiles are for the cloud, the face and blank space


def cut(X):
    n = len(X)
    return (
        X.view(n, ROW, 8, COL, 8).permute(0, 3, 1, 2, 4).reshape(n, NT, 64)
    )  # top to bottom, column by column: the order in which bytes go to video memory


def blur(T):
    return T.float().view(-1, 2, 4, 2, 4).mean((2, 4)).flatten(1)


def feat(T):
    return torch.cat([Fn.one_hot(T.long(), 4).float().flatten(1) * 0.5, T.float() * 0.35, blur(T) * 2.2], 1)


PW = 4 ** torch.arange(16, device=DEV)
MX = torch.tensor([1000003, 998244353, 1299709, 15485863], device=DEV)


def uniq(T):
    """almost all tiles in the frames are repeats, so only the distinct ones are computed"""
    h = (torch.stack([(T[:, i * 16 : (i + 1) * 16].long() * PW).sum(-1) for i in range(4)], -1) * MX).sum(-1)
    u, inv, c = torch.unique(h, return_inverse=True, return_counts=True)
    f = torch.zeros(len(u), dtype=torch.long, device=DEV)
    f[inv] = torch.arange(len(T), device=DEV)
    return T[f], inv, c


def number(X, Pf):
    """frames [n,H,W] -> tile numbers [n,NT]"""
    U, inv, _ = uniq(cut(X).reshape(-1, 64))
    return torch.cat([torch.cdist(feat(q), Pf).argmin(1) for q in U.split(20000)])[inv].view(len(X), NT)


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    torch.manual_seed(3)
    A = torch.from_numpy(np.load("../data/frames.npy")).to(DEV).flatten(0, 1)
    B = torch.from_numpy(np.load("../data/frames_t.npy")).to(DEV).flatten(0, 1)
    T = torch.cat([cut(unpack(q)).reshape(-1, 64) for q in A[torch.randperm(len(A), device=DEV)[:12000]].split(3000)])
    U, inv, c = uniq(T)
    del T, inv
    w = c.float() ** 0.72
    sg = ((U == 3).any(1) & (U == 0).any(1)).float()
    w = w * (1 + 2.5 * sg)  # the sign and the door are rare, but they are what people look at
    F_ = feat(U)
    K = F_[c.argsort(descending=True)[:K_]].clone()
    for it in range(40):
        a = torch.cat([(q @ K.T - 0.5 * (K**2).sum(1)).argmax(1) for q in F_.split(30000)])
        m = torch.zeros(K_, device=DEV).index_add_(0, a, w)
        S = torch.zeros_like(K).index_add_(0, a, F_ * w[:, None])
        K = torch.where(m[:, None] > 0, S / m[:, None].clamp(min=1e-6), F_[torch.multinomial(w[: 2**24], K_)])
    V = torch.zeros((K_, 64, 4), device=DEV)
    for v in range(4):
        V[..., v].index_add_(0, a, (U == v).float() * w[:, None])
    P = V.argmax(-1)
    Pf = feat(P)
    D = torch.cdist(Pf, Pf) ** 2
    code = lambda X: torch.cat([number(unpack(q), Pf).to(torch.uint8) for q in X.split(500)])
    Ia, Ib = code(A), code(B)
    ok = np.mean([(P[i.long()] == cut(unpack(q))).float().mean().item() for i, q in zip(Ib.split(500), B.split(500))])
    print(
        f"{K_} tiles: dots right {ok:.4f}, distinct tiles in the frames {len(U)}, unused {(torch.bincount(Ia.flatten().long(),minlength=K_)==0).sum().item()}, {time.time()-t0:.0f} s"
    )
    np.savez("../data/tiles.npz", P=P.cpu().numpy().astype(np.uint8), D=D.cpu().numpy())
    np.savez("../data/tile_frames.npz", A=Ia.cpu().numpy(), B=Ib.cpu().numpy())
