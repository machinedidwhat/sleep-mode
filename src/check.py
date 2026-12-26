# Does the cartridge really compute the network? Calls the dream routine inside the finished sleep.nes, in my own 6502 emulator,
# with random pictures, buttons and random seeds, and compares all 17 words with the exact copy in Python (quant.py).
# Build the cartridge first (python rom.py q96), then: python check.py [how many dreams]
import sys, json, time, numpy as np, torch, quant
from emu import Emu
from net import N
from net6502 import TEMP

n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
R = open("../sleep.nes", "rb").read()[16:]
S = json.load(open("../sleep.sym"))
E = Emu(R)
C = quant.Exact(quant.ready("q96"), T=TEMP, dev="cpu")
Z = torch.load("../data/words_t.pt")[0].long()  # pictures from walks the network never saw in training
g = np.random.default_rng(0)
torch.manual_seed(0)
bad = held = done = 0
cycles = []
t0 = time.time()
while done < n:
    z = Z[g.integers(len(Z)), g.integers(48)].clone()
    if z[0] == 7:
        continue
    if done % 3 == 0:  # every third one is a damaged picture, like the network's own dreams
        m = torch.rand(N) < 0.3
        m[0] = False
        z[m] = torch.randint(0, 8, (int(m.sum()),))
    act, hot, calm = int(g.integers(5)), int(g.integers(2)), int(g.integers(2))
    sign, near, sid = int(g.choice([0, 0, 0, 1, 4, 4])), int(g.integers(3) == 0) * 2, int(g.choice([0, 1, 2, 3, 4, 8, 12, 20, 63]))
    x = int(g.integers(1, 65536))
    E.ram[0x82 : 0x82 + N] = z.numpy()
    for k, v in dict(act=act, hot=hot, calm=calm, sgn=sign, near=near, sid=sid, mold=int(z[0]), rl=x & 255, rh=x >> 8).items():
        E.ram[S[k]] = v
    r = []
    for _ in range(N):
        x = quant.rnd16(x)
        r.append(x & 255)
    far, sd, nr = torch.tensor([sign == 4]), torch.tensor([sid]), torch.tensor([near])
    dream = lambda t: C.dream(z[None], torch.tensor([act]), torch.tensor([r]), t, far, sd, nr)
    y = dream(hot + 1)
    row = int(quant.rows(z[:1], y[0, :1], far, sd, nr))  # does the cartridge hold an exit in this picture
    if sign or near or row >= 0 or (calm and y[0, 0] == 0):  # an exit is near or nothing moves: the calm dream
        y = dream(0)
    cycles.append(E.call(S["dream"]))
    got, want = E.ram[0x82 : 0x82 + N], y[0].numpy()
    ok = got[0] == 7 if want[0] == 7 else (got == want).all()
    if not ok:
        bad += 1
        print("MISMATCH", "in", z.tolist(), "button", act, "want", want.tolist(), "got", got.tolist())
    held += row >= 0
    done += 1
print(
    "FAIL" if bad else "PASS",
    f"{done} dreams, mismatches {bad}, with an exit held by the cartridge {held}; "
    f"{np.mean(cycles):.0f} CPU cycles per dream on average, {max(cycles)} at most (there are 119318 in 1/15 of a second); {time.time() - t0:.0f} s",
)
sys.exit(bool(bad))
