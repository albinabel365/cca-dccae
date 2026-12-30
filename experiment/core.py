"""Methods, metrics and probes for the CCA vs DCCA vs DCCAE experiment (CPU, PyTorch + NumPy)."""
import safety  # noqa: F401  (must come before numpy/torch: caps every library at 1 thread)
import copy, os, numpy as np, torch, torch.nn as nn
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from gen import make_world, standardise

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
K = 4                      # embedding size of every deep method
HID, DEPTH = 128, 3
STEPS, EVAL_EVERY, LR, BATCH, REG = int(os.environ.get('CC_STEPS', 2000)), 100, 1e-3, 1000, 1e-3


# ------------------------------------------------------------------ linear CCA (closed form, ridge-stabilised)
def _isqrt(S):
    w, V = np.linalg.eigh(S)
    return (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T


def fit_cca(X, Y, k, reg=1e-3):
    """Returns (mx, my, Wx, Wy, rho): (X-mx)@Wx and (Y-my)@Wy are the canonical variates."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    n = len(X)
    Sxx = Xc.T @ Xc / (n - 1) + reg * np.eye(X.shape[1])
    Syy = Yc.T @ Yc / (n - 1) + reg * np.eye(Y.shape[1])
    Sxy = Xc.T @ Yc / (n - 1)
    Ix, Iy = _isqrt(Sxx), _isqrt(Syy)
    U, s, Vt = np.linalg.svd(Ix @ Sxy @ Iy)
    k = min(k, len(s))
    return mx, my, Ix @ U[:, :k], Iy @ Vt.T[:, :k], s[:k]


def canon_corrs(A, B):
    """Per-component sample correlation between the columns of A and B."""
    A, B = A - A.mean(0), B - B.mean(0)
    return (A * B).sum(0) / np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0) + 1e-12)


class LinearCCA:
    name = "CCA"

    def fit(self, tr, va):
        self.m = fit_cca(tr["X"], tr["Y"], K, reg=1e-3)
        return self

    def embed(self, d):
        mx, my, Wx, Wy, _ = self.m
        return (d["X"] - mx) @ Wx, (d["Y"] - my) @ Wy


# ------------------------------------------------------------------ kernel CCA via random Fourier features
class RFFCCA:
    """Approximate RBF kernel CCA: random Fourier features -> ridge CCA. Bandwidth multiplier and ridge chosen on validation."""
    name = "KCCA-RFF"

    def __init__(self, seed=0, m=1000):
        self.seed, self.m_feat = seed, m

    def _feat(self, Z, W, b):
        return np.sqrt(2.0 / W.shape[1]) * np.cos(Z @ W + b)

    def fit(self, tr, va):
        from scipy.spatial.distance import pdist
        rng = np.random.default_rng(self.seed)
        best = None
        sub = rng.choice(len(tr["X"]), min(500, len(tr["X"])), replace=False)
        medx, medy = np.median(pdist(tr["X"][sub])), np.median(pdist(tr["Y"][sub]))
        for mult in (0.5, 1.0, 2.0):
            Wx = rng.standard_normal((tr["X"].shape[1], self.m_feat)) / (mult * medx)
            Wy = rng.standard_normal((tr["Y"].shape[1], self.m_feat)) / (mult * medy)
            bx, by = rng.uniform(0, 2 * np.pi, self.m_feat), rng.uniform(0, 2 * np.pi, self.m_feat)
            Fx, Fy = self._feat(tr["X"], Wx, bx), self._feat(tr["Y"], Wy, by)
            Vx, Vy = self._feat(va["X"], Wx, bx), self._feat(va["Y"], Wy, by)
            # covariances and their eigendecompositions are computed ONCE per bandwidth; ridge only shifts eigenvalues
            mx, my = Fx.mean(0), Fy.mean(0)
            Xc, Yc = Fx - mx, Fy - my
            n = len(Fx)
            wx, Ux = np.linalg.eigh(Xc.T @ Xc / (n - 1))
            wy, Uy = np.linalg.eigh(Yc.T @ Yc / (n - 1))
            Sxy = Xc.T @ Yc / (n - 1)
            del Xc, Yc
            for reg in (1e-2, 1e-1):
                Ix = (Ux / np.sqrt(np.maximum(wx + reg, 1e-12))) @ Ux.T
                Iy = (Uy / np.sqrt(np.maximum(wy + reg, 1e-12))) @ Uy.T
                U, sv, Vt = np.linalg.svd(Ix @ Sxy @ Iy)
                m = (mx, my, Ix @ U[:, :K], Iy @ Vt.T[:, :K], sv[:K])
                score = canon_corrs((Vx - m[0]) @ m[2], (Vy - m[1]) @ m[3]).sum()
                if best is None or score > best[0]:
                    best = (score, m, (Wx, bx, Wy, by), mult, reg)
        self.score, self.m, self.rff, self.mult, self.reg = best
        return self

    def embed(self, d, chunk=4000):
        """Chunked so the 20 000 x 1000 feature matrix is never held in memory at once."""
        Wx, bx, Wy, by = self.rff
        mx, my, Px, Py, _ = self.m
        zx, zy = [], []
        for i in range(0, len(d["X"]), chunk):
            zx.append((self._feat(d["X"][i:i + chunk], Wx, bx) - mx) @ Px)
            zy.append((self._feat(d["Y"][i:i + chunk], Wy, by) - my) @ Py)
        return np.concatenate(zx), np.concatenate(zy)


# ------------------------------------------------------------------ deep CCA / DCCAE
def mlp(i, o, hid=HID, depth=DEPTH):
    L, d = [], i
    for _ in range(depth):
        L += [nn.Linear(d, hid), nn.SiLU()]
        d = hid
    return nn.Sequential(*L, nn.Linear(d, o))


def corr_loss(H1, H2, reg=REG):
    """-(sum of canonical correlations) of the batch embeddings (Andrew et al. 2013), float64."""
    H1, H2 = H1.double(), H2.double()
    m = H1.shape[0]
    H1, H2 = H1 - H1.mean(0), H2 - H2.mean(0)
    eye = torch.eye(H1.shape[1], dtype=torch.float64)
    S11 = H1.T @ H1 / (m - 1) + reg * eye
    S22 = H2.T @ H2 / (m - 1) + reg * eye
    S12 = H1.T @ H2 / (m - 1)

    def isq(S):
        w, V = torch.linalg.eigh(S)
        return (V / torch.sqrt(w.clamp_min(1e-8))) @ V.T
    T = isq(S11) @ S12 @ isq(S22)
    return -torch.linalg.svdvals(T).sum()


class DeepCCA:
    """lam = 0 -> DCCA ; lam > 0 -> DCCAE (adds lam * (recon_x + recon_y); decoders read the same K-dim embedding)."""

    def __init__(self, lam=0.0, seed=0, linear=False):
        self.lam, self.seed, self.linear = lam, seed, linear
        self.name = ("DCCA-linear" if linear else ("DCCA" if lam == 0 else f"DCCAE(lam={lam:g})"))

    def _build(self, p, q):
        torch.manual_seed(self.seed)
        if self.linear:
            self.fx, self.fy = nn.Linear(p, K), nn.Linear(q, K)
        else:
            self.fx, self.fy = mlp(p, K), mlp(q, K)
        self.gx = mlp(K, p) if self.lam > 0 else None
        self.gy = mlp(K, q) if self.lam > 0 else None

    def _params(self):
        mods = [self.fx, self.fy] + ([self.gx, self.gy] if self.lam > 0 else [])
        return [p for m in mods for p in m.parameters()]

    def _val_score(self, va):
        """Validation score: sum of canonical correlations on validation data, after refitting linear CCA on the train embeddings."""
        with torch.no_grad():
            Etr = (self.fx(self.Xt).numpy(), self.fy(self.Yt).numpy())
            Eva = (self.fx(torch.tensor(va["X"], dtype=torch.float32)).numpy(),
                   self.fy(torch.tensor(va["Y"], dtype=torch.float32)).numpy())
        m = fit_cca(Etr[0], Etr[1], K, reg=1e-3)
        return canon_corrs((Eva[0] - m[0]) @ m[2], (Eva[1] - m[1]) @ m[3]).sum()

    def fit(self, tr, va, steps=STEPS):
        n, p, q = len(tr["X"]), tr["X"].shape[1], tr["Y"].shape[1]
        self._build(p, q)
        self.Xt, self.Yt = torch.tensor(tr["X"], dtype=torch.float32), torch.tensor(tr["Y"], dtype=torch.float32)
        opt = torch.optim.Adam(self._params(), lr=LR)
        g = torch.Generator().manual_seed(self.seed + 7)
        bs = min(BATCH, n)
        self.curve, best = [], (-1e9, None, 0)
        perm, pos = torch.randperm(n, generator=g), 0
        for step in range(1, steps + 1):
            if pos + bs > n:
                perm, pos = torch.randperm(n, generator=g), 0
            idx = perm[pos:pos + bs]; pos += bs
            x, y = self.Xt[idx], self.Yt[idx]
            hx, hy = self.fx(x), self.fy(y)
            loss = corr_loss(hx, hy).float()
            if self.lam > 0:
                loss = loss + self.lam * (((self.gx(hx) - x) ** 2).mean() + ((self.gy(hy) - y) ** 2).mean())
            opt.zero_grad(); loss.backward(); opt.step()
            if step % EVAL_EVERY == 0:
                sc = self._val_score(va)
                self.curve.append((step, float(sc)))
                if sc > best[0]:
                    best = (sc, [copy.deepcopy(m.state_dict()) for m in (self.fx, self.fy)], step)
        self.best_step = best[2]
        self.last_state = [copy.deepcopy(m.state_dict()) for m in (self.fx, self.fy)]
        self.fx.load_state_dict(best[1][0]); self.fy.load_state_dict(best[1][1])   # best-validation checkpoint
        with torch.no_grad():
            Etr = (self.fx(self.Xt).numpy(), self.fy(self.Yt).numpy())
        self.m = fit_cca(Etr[0], Etr[1], K, reg=1e-3)
        return self

    def use_last(self, tr):
        """Swap to the final-step weights (no early stopping) and refit the output CCA, for the 'fixed budget' variant."""
        self.fx.load_state_dict(self.last_state[0]); self.fy.load_state_dict(self.last_state[1])
        with torch.no_grad():
            Etr = (self.fx(self.Xt).numpy(), self.fy(self.Yt).numpy())
        self.m = fit_cca(Etr[0], Etr[1], K, reg=1e-3)

    def embed(self, d):
        with torch.no_grad():
            ex = self.fx(torch.tensor(d["X"], dtype=torch.float32)).numpy()
            ey = self.fy(torch.tensor(d["Y"], dtype=torch.float32)).numpy()
        mx, my, Wx, Wy, _ = self.m
        return (ex - mx) @ Wx, (ey - my) @ Wy


# ------------------------------------------------------------------ supervised teacher (uses the TRUE sheet coordinates)
class Teacher:
    """Reference ceiling: one MLP per view trained WITH the hidden labels (a,b). Not a CCA method; shows what the data allow."""
    name = "Teacher(labels)"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, tr, va, steps=STEPS):
        torch.manual_seed(self.seed)
        self.nets = []
        for key in ("X", "Y"):
            net = mlp(tr[key].shape[1], 2)
            X, S = torch.tensor(tr[key], dtype=torch.float32), torch.tensor(tr["s"], dtype=torch.float32)
            Xv, Sv = torch.tensor(va[key], dtype=torch.float32), torch.tensor(va["s"], dtype=torch.float32)
            opt = torch.optim.Adam(net.parameters(), lr=LR)
            g = torch.Generator().manual_seed(self.seed + 3)
            best = (1e9, None)
            for step in range(1, steps + 1):
                idx = torch.randint(0, len(X), (min(BATCH, len(X)),), generator=g)
                loss = ((net(X[idx]) - S[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                if step % EVAL_EVERY == 0:
                    with torch.no_grad():
                        v = float(((net(Xv) - Sv) ** 2).mean())
                    if v < best[0]:
                        best = (v, copy.deepcopy(net.state_dict()))
            net.load_state_dict(best[1]); self.nets.append(net)
        return self

    def embed(self, d):
        with torch.no_grad():
            return (self.nets[0](torch.tensor(d["X"], dtype=torch.float32)).numpy(),
                    self.nets[1](torch.tensor(d["Y"], dtype=torch.float32)).numpy())


# ------------------------------------------------------------------ evaluation
def r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def probe_scores(Ztr, Ttr, Zte, Tte, knn=10):
    """Linear and k-NN probe R^2 (variance-pooled over outputs) from embedding Z to target T."""
    Zm, Zs = Ztr.mean(0), Ztr.std(0) + 1e-8
    A, B = (Ztr - Zm) / Zs, (Zte - Zm) / Zs
    lin = LinearRegression().fit(A, Ttr)
    nn_ = KNeighborsRegressor(knn).fit(A, Ttr)
    return r2(Tte, lin.predict(B)), r2(Tte, nn_.predict(B))


def evaluate(model, tr, te, with_probes=True):
    """Everything is measured on held-out TEST data; embeddings and probes are fitted on train only."""
    Ztr_x, Ztr_y = model.embed(tr)
    Zte_x, Zte_y = model.embed(te)
    rho_te = canon_corrs(Zte_x, Zte_y)
    rho_tr = canon_corrs(Ztr_x, Ztr_y)
    out = dict(rho_test=rho_te.tolist(), rho_train=rho_tr.tolist(),
               top2_test=float(rho_te[:2].sum()), sum_test=float(rho_te.sum()), top2_train=float(rho_tr[:2].sum()))
    if with_probes:
        for tag, Ztr, Zte, priv in (("x", Ztr_x, Zte_x, "u"),):     # X side only (Y-side probes were never used)
            l, k = probe_scores(Ztr, tr["s"], Zte, te["s"])
            out[f"sheet_lin_{tag}"], out[f"sheet_knn_{tag}"] = l, k
            l, k = probe_scores(Ztr, tr[priv], Zte, te[priv])
            out[f"priv_lin_{tag}"], out[f"priv_knn_{tag}"] = l, k
    return out
