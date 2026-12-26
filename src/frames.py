# Frames for the first stage: worlds walk around, frames are packed 4 dots to a byte. python frames.py worlds steps seed name
import sys, time, torch, numpy as np
from world import World, W, H, DEV


def pack(x):
    x = x.view(*x.shape[:-1], W // 4, 4)
    return x[..., 0] | x[..., 1] << 2 | x[..., 2] << 4 | x[..., 3] << 6


def unpack(b):
    return torch.stack([b & 3, b >> 2 & 3, b >> 4 & 3, b >> 6 & 3], -1).flatten(-2)


def make(n, steps, seed, bs=250, every=1):
    out = []
    ph = []
    for k in range(0, n, bs):
        w = World(bs, seed * 100003 + k)
        f = []
        m = []
        for i in range(steps):
            f.append(pack(w.draw()))
            m.append(w.moment().to(torch.uint8))
            [w.step(w.policy()) for _ in range(every)]
        out.append(torch.stack(f, 1))
        ph.append(torch.stack(m, 1))
    return torch.cat(out), torch.cat(ph)


if __name__ == "__main__":
    n, st, seed, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    t = time.time()
    A, F = make(n, st, seed, every=3)
    print(tuple(A.shape), round(A.numel() / 1e6), "MB in", round(time.time() - t, 1), "s")
    np.save(f"../data/{name}.npy", A.cpu().numpy())
    np.save(f"../data/{name}_m.npy", F.cpu().numpy())
