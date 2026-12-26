# Look at the dreams: the network draws frame after frame on its own. python dreams.py net_name [temperature] -> ../data/dreams_name.png
import sys, torch, numpy as np
from world import DEV, UP, DOWN, LEFT, RIGHT, NONE
from net import DreamNet
from words import Album
from collage import picture, sheet


def starts():
    Z = torch.load("../data/words_t.pt")[0][:, 0].to(DEV).long()
    return Z[Z[:, 0] == 0]


def hold(z, a, last):
    """a step that has started is always finished, same as on the cartridge"""
    return torch.where((a == 0) & (z[:, 0] > 0) & (z[:, 0] < 7), last, a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    nm = sys.argv[1]
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 0.75
    d = torch.load(f"../data/{nm}.pt")
    s = DreamNet(d[0]).to(DEV)
    s.load_state_dict(d[2])
    al = Album("collage")
    S = starts()
    torch.manual_seed(4)
    rows = []

    def walk(z, acts, every=1):
        o = [z]
        for a in acts:
            z = s.dream(z, torch.full((len(z),), a, device=DEV), T, 0.35)
            o.append(z)
        return o

    pic = lambda z: picture(al.P, al.draw(z))
    for i in (3, 17):  # forward frame by frame, then a turn frame by frame
        o = walk(S[i : i + 1], [UP] * 11)
        rows += [pic(torch.cat(o[:6])), pic(torch.cat(o[6:12]))]
    o = walk(S[40:41], [RIGHT] * 24)
    rows.append(pic(torch.cat(o[0:24:4])))
    for i in (60, 90):
        o = walk(S[i : i + 1], ([UP] * 8 + [RIGHT] * 4) * 5)
        rows.append(pic(torch.cat(o[0:60:12])[:6]))
    z = torch.randint(0, 8, (6, 17), device=DEV)
    z[:, 0] = 0
    o = walk(z, [NONE] * 8)
    rows += [pic(o[0]), pic(o[1]), pic(o[8])]
    sheet(rows, f"../data/dreams_{nm}.png")
