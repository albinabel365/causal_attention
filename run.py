"""
Small CPU replication of the SYN-b experiment in Sui et al., "Causal Attention for Interpretable and
Generalizable Graph Classification" (KDD 2022). See PROTOCOL.md.
Run: python -I run.py [seed ...]        (default seeds 0 1 2)
Writes results/run_seed{s}.json
"""
import json
import os
import sys
import time

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "4")))

N_PER_CLASS, FEAT, NMAX = 2000, 20, 40
HID, LAYERS, EPOCHS, BATCH, LR = 64, 3, 40, 128, 1e-3
EDGE_HID = 16
LAM1, LAM2 = 0.5, 0.5
BIASES = [0.1, 0.5, 0.9]
MODELS = ["GCN", "GAT", "GCN+CAL", "GCN+CAL w/o shuffle"]
CLASSES = ["House", "Cycle", "Grid", "Diamond"]


# ------------------------------------------------------------------ data
def motif(c):
    if c == 0:   # house: square + roof
        e = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4)]
    elif c == 1:  # 6-cycle
        e = [(i, (i + 1) % 6) for i in range(6)]
    elif c == 2:  # 2x3 ladder
        e = [(0, 1), (2, 3), (4, 5), (0, 2), (2, 4), (1, 3), (3, 5)]
    else:         # diamond: apex 0, pair 1-2, pair 3-4, base 5; triangles between levels
        e = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (1, 4), (3, 5), (4, 5)]
    g = nx.Graph()
    g.add_edges_from(e)
    return g


def base(kind, rng):
    if kind == "tree":
        return nx.balanced_tree(2, 4)                      # 31 nodes
    return nx.barabasi_albert_graph(31, 2, seed=int(rng.integers(1 << 30)))


def make_graph(c, kind, rng):
    b = base(kind, rng)
    m = motif(c)
    nb = b.number_of_nodes()
    g = nx.disjoint_union(b, m)
    g.add_edge(int(rng.integers(nb)), nb + int(rng.integers(m.number_of_nodes())))
    n = g.number_of_nodes()
    for _ in range(int(round(0.1 * g.number_of_edges()))):
        u, v = rng.integers(n, size=2)
        if u != v:
            g.add_edge(int(u), int(v))
    A = np.zeros((NMAX, NMAX), np.float32)
    for u, v in g.edges():
        A[u, v] = A[v, u] = 1
    deg = A.sum(1).astype(int)
    X = np.zeros((NMAX, FEAT), np.float32)
    X[np.arange(n), np.minimum(deg[:n], FEAT - 1)] = 1
    mask = np.zeros(NMAX, np.float32)
    mask[:n] = 1
    is_motif = np.zeros(NMAX, np.float32)
    is_motif[nb:n] = 1
    return A, X, mask, is_motif


def make_set(n_per_class, bias, rng):
    As, Xs, Ms, Ts, ys, trees = [], [], [], [], [], []
    for c in range(4):
        p_tree = bias if c == 0 else 1 - bias
        for _ in range(n_per_class):
            kind = "tree" if rng.random() < p_tree else "ba"
            A, X, M, T = make_graph(c, kind, rng)
            As.append(A); Xs.append(X); Ms.append(M); Ts.append(T); ys.append(c); trees.append(kind == "tree")
    t = lambda a: torch.tensor(np.stack(a))
    return dict(A=t(As), X=t(Xs), M=t(Ms), T=t(Ts), y=torch.tensor(ys), tree=torch.tensor(trees))


def split(d, idx):
    return {k: v[idx] for k, v in d.items()}


def build(bias, seed):
    rng = np.random.default_rng(1000 + seed)
    trv = make_set(N_PER_CLASS * 8 // 10, bias, rng)          # 6400 = train + val, biased
    te = make_set(N_PER_CLASS * 2 // 10, 0.5, rng)            # 1600 unbiased test
    perm = torch.randperm(len(trv["y"]), generator=torch.Generator().manual_seed(seed))
    return split(trv, perm[:5600]), split(trv, perm[5600:]), te


# ------------------------------------------------------------------ layers
def gcn_norm(A, M):
    """A: (B,N,N) possibly weighted; adds self-loops on real nodes, symmetric normalisation."""
    A = A + torch.diag_embed(M)
    d = A.sum(-1).clamp(min=1e-6).pow(-0.5) * M
    return d.unsqueeze(-1) * A * d.unsqueeze(-2)


class GCNLayer(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.lin = nn.Linear(i, o)

    def forward(self, H, An):
        return An @ self.lin(H)


class GATLayer(nn.Module):
    def __init__(self, i, o, heads=4):
        super().__init__()
        self.h, self.d = heads, o // heads
        self.lin = nn.Linear(i, o, bias=False)
        self.al = nn.Parameter(torch.randn(heads, self.d) * 0.1)
        self.ar = nn.Parameter(torch.randn(heads, self.d) * 0.1)
        self.bias = nn.Parameter(torch.zeros(o))

    def forward(self, H, A, M):
        B, N, _ = H.shape
        Z = self.lin(H).view(B, N, self.h, self.d)
        el = (Z * self.al).sum(-1)                              # (B,N,h)
        er = (Z * self.ar).sum(-1)
        e = F.leaky_relu(el.unsqueeze(2) + er.unsqueeze(1), 0.2)  # (B,N,N,h): i attends j
        adj = (A + torch.diag_embed(M)) > 0
        e = e.masked_fill(~adj.unsqueeze(-1), -1e9)
        a = torch.softmax(e, dim=2) * M.view(B, N, 1, 1)
        out = torch.einsum("bijh,bjhd->bihd", a, Z).reshape(B, N, -1)
        return out + self.bias


def readout(H, M):
    return (H * M.unsqueeze(-1)).sum(1)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, HID), nn.ReLU(), nn.Linear(HID, o))


class Encoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        L = GATLayer if kind == "GAT" else GCNLayer
        self.layers = nn.ModuleList([L(FEAT if k == 0 else HID, HID) for k in range(LAYERS)])
        self.bns = nn.ModuleList([nn.LayerNorm(HID) for _ in range(LAYERS)])

    def forward(self, A, X, M):
        H = X
        An = gcn_norm(A, M)
        for L, bn in zip(self.layers, self.bns):
            H = L(H, A, M) if self.kind == "GAT" else L(H, An)
            H = F.relu(bn(H)) * M.unsqueeze(-1)
        return H


class Plain(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.enc, self.cls = Encoder(kind), mlp(HID, 4)

    def forward(self, A, X, M):
        return self.cls(readout(self.enc(A, X, M), M))


class CAL(nn.Module):
    """Causal Attention Learning on a GCN encoder (Sui et al. 2022, Eq. 6-15, Alg. 1)."""

    def __init__(self, shuffle=True):
        super().__init__()
        self.shuffle = shuffle
        self.enc = Encoder("GCN")
        self.node_att = nn.Sequential(nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, 2))
        # MLP_edge(h_i || h_j): first layer split as W_i h_i + W_j h_j (identical maths, no N×N×2D tensor)
        self.edge_i, self.edge_j = nn.Linear(HID, EDGE_HID), nn.Linear(HID, EDGE_HID, bias=False)
        self.edge_out = nn.Linear(EDGE_HID, 2)
        self.conv_c, self.conv_t = GCNLayer(HID, HID), GCNLayer(HID, HID)
        self.bn_c, self.bn_t = nn.LayerNorm(HID), nn.LayerNorm(HID)
        self.phi_c, self.phi_t, self.phi = mlp(HID, 4), mlp(HID, 4), mlp(HID, 4)

    def branches(self, A, X, M):
        H = self.enc(A, X, M)                                            # Eq. 6
        alpha = torch.softmax(self.node_att(H), -1)                      # Eq. 7: (B,N,2)
        pair = F.relu(self.edge_i(H).unsqueeze(2) + self.edge_j(H).unsqueeze(1))
        beta = torch.softmax(self.edge_out(pair), -1)                    # Eq. 8: (B,N,N,2)
        beta = 0.5 * (beta + beta.transpose(1, 2))                       # keep the graph undirected
        Mm = M.unsqueeze(-1)
        Hc = H * alpha[..., :1] * Mm                                     # X ⊙ M_x
        Ht = H * alpha[..., 1:] * Mm                                     # X ⊙ (1 − M_x)
        Ac, At = A * beta[..., 0], A * beta[..., 1]                      # A ⊙ M_a, A ⊙ (1 − M_a)
        hc = readout(F.relu(self.bn_c(self.conv_c(Hc, gcn_norm(Ac, M)))) * Mm, M)   # Eq. 9
        ht = readout(F.relu(self.bn_t(self.conv_t(Ht, gcn_norm(At, M)))) * Mm, M)   # Eq. 10
        return hc, ht, alpha[..., 0]

    def forward(self, A, X, M):
        return self.phi_c(self.branches(A, X, M)[0])                    # inference: causal branch

    def loss(self, A, X, M, y):
        hc, ht, _ = self.branches(A, X, M)
        l_sup = F.cross_entropy(self.phi_c(hc), y)                                  # Eq. 11
        logp_t = F.log_softmax(self.phi_t(ht), -1)
        l_unif = F.kl_div(logp_t, torch.full_like(logp_t, 0.25), reduction="batchmean")  # Eq. 12
        idx = torch.randperm(len(y)) if self.shuffle else torch.arange(len(y))
        l_caus = F.cross_entropy(self.phi(hc + ht[idx]), y)                         # Eq. 13-14
        return l_sup + LAM1 * l_unif + LAM2 * l_caus                                 # Eq. 15


# ------------------------------------------------------------------ training
def predict(model, d):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(d["y"]), 512):
            out.append(model(d["A"][s:s + 512], d["X"][s:s + 512], d["M"][s:s + 512]).argmax(-1))
    return torch.cat(out)


def spotlight(model, d):
    model.eval()
    with torch.no_grad():
        _, _, a = model.branches(d["A"][:512], d["X"][:512], d["M"][:512])
    T, M = d["T"][:512], d["M"][:512]
    return float((a * T).sum() / T.sum()), float((a * (M - T)).sum() / (M - T).sum())


def train(name, tr, va, te, seed):
    torch.manual_seed(seed)
    model = Plain(name) if name in ("GCN", "GAT") else CAL(shuffle=(name == "GCN+CAL"))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n = len(tr["y"])
    best = (-1, None, None)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, BATCH):
            b = perm[s:s + BATCH]
            A, X, M, y = tr["A"][b], tr["X"][b], tr["M"][b], tr["y"][b]
            loss = model.loss(A, X, M, y) if isinstance(model, CAL) else F.cross_entropy(model(A, X, M), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        va_acc = float((predict(model, va) == va["y"]).float().mean())
        if va_acc > best[0]:
            p = predict(model, te)
            best = (va_acc, p, ep)
            spot = spotlight(model, te) if isinstance(model, CAL) else None
    va_acc, p, ep = best
    y, tree = te["y"], te["tree"]
    sc = tree & (y != 0)
    return dict(val=va_acc, test=float((p == y).float().mean()), epoch=ep,
                shortcut_rate=float((p[sc] == 0).float().mean()),
                ba_house_miss=float((p[(~tree) & (y == 0)] != 0).float().mean()),
                spotlight=spot)


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    for seed in seeds:
        res = {}
        for bias in BIASES:
            t0 = time.time()
            tr, va, te = build(bias, seed)
            for name in MODELS:
                r = train(name, tr, va, te, seed)
                res[f"{name}|{bias}"] = r
                print(f"seed {seed} b={bias} {name:22s} val {r['val']:.3f} test {r['test']:.3f} "
                      f"shortcut {r['shortcut_rate']:.3f} ep {r['epoch']} spot {r['spotlight']} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            with open(os.path.join(OUT, f"run_seed{seed}.json"), "w") as f:
                json.dump(res, f, indent=1)
