"""Adaptive benchmarking on the bachelor-thesis grid: can Thompson sampling reach the thesis'
conclusion ("strongest compression that keeps AutoML within tau of uncompressed") with fewer
expensive AutoML runs?

Semi-synthetic replay (results/thesis_grid.json):
  r(m, d) = RMSE(m, d) / RMSE(uncompressed) - 1   (relative AutoML degradation)
  truth f(m, d) = monotone (isotonic, non-decreasing in d) fit of the observed r per method
  one AutoML "run" of config (m, d) returns f(m, d) + N(0, sigma_ds^2); sigma_ds = SD of the
  thesis' residuals around the isotonic fit (AutoML run-to-run noise; floor SIGMA_MIN)
  dataset answer = highest level d (any method) with f <= tau  (-1 = "do not compress")
Learners get a budget of B runs per dataset and must then name a config (m, d):
  correct = named level >= true best level at tau - delta AND the named config is truly
            within tau + delta (indifference zone); unsafe = named config worse than tau + delta.
  All learners decide with the same threshold tau + dec_shift.

Learners (used in the paper)
  grid           : configs in the thesis' order, repeated if the budget allows
  random         : random configs; highest level with mean observed r <= threshold
  bisection      : binary search over levels per method (round robin), then re-checks of the
                   current answer and the next level up ("halving search" in the paper)
  TS-shared      : one Gaussian model for all methods: shared monotone curve + method offset +
                   small cell deviations (SharedModel); Thompson sampling with a first run at
                   DCT 90% and a P_ESCALATE chance to test one level stronger; final answer =
                   highest level with posterior P(r <= threshold) >= CONF ("TS, own data only")
  TS-shared-hier : like TS-shared, prior fitted on the OTHER datasets ("TS, shared prior")
  (TS / TS-hier with a straight-line model per method = first, discarded version.)

The defaults below are the final settings of the paper (chosen on AutoGluon, frozen for FLAML).
Usage: python -I adaptive_bench.py <results_dir> [framework] [tau] [delta] [sigma_model] [conf]
                                   [noise_mult] [cell_sd] [greedy] [only] [dec_shift]
  paper runs:  ... results AutoGluon
               ... results FLAML
               ... results AutoGluon 0.10 0.02 0.06 0.5 3      (3x noise)
"""
import sys, os, json
import numpy as np

LEVELS = np.array([0.50, 0.75, 0.85, 0.90, 0.95, 0.97, 0.99])
X = np.log(1 / (1 - LEVELS))
METHODS = ["dct", "dft", "dwt"]
BUDGETS = [6, 9, 12, 15, 21, 30, 42]
SEEDS = 100
SIGMA_MIN = 0.02
NOISE_DF = None  # None = Gaussian run-to-run noise (paper); a number = Student-t noise (robustness.py)
TRACE = None  # set to a list to record (method, level, observed) of every run
CONF = 0.5
CELL_SD = 0.015
P_ESCALATE = 0.25
GREEDY = 0.0
GA = np.linspace(-0.4, 0.8, 97)
GB = np.linspace(0.0, 0.35, 57)
AA, BB = np.meshgrid(GA, GB, indexing="ij")
MU = AA[..., None] + BB[..., None] * X[None, None, :]       # grid x levels


def isotonic(y):
    """Pool-adjacent-violators, non-decreasing."""
    blocks = [[v, 1] for v in y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0] + 1e-12:
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [v, blocks[i][1] + blocks[i + 1][1]]; del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * n for v, n in blocks])


def load(results_dir, fw):
    g = json.load(open(os.path.join(results_dir, "thesis_grid.json")))[fw]
    data = {}
    for ds, res in g.items():
        base = res["NONE"]
        r = np.full((3, len(LEVELS)), np.nan)
        for mi, m in enumerate(METHODS):
            for li, d in enumerate(LEVELS):
                k = f"{m}@{d:.2f}"
                if k in res:
                    r[mi, li] = res[k] / base - 1
        data[ds] = r
    return data


def truth(r):
    f = np.full_like(r, np.nan)
    resid = []
    for mi in range(3):
        ok = ~np.isnan(r[mi])
        if ok.sum() >= 2:
            f[mi, ok] = isotonic(r[mi, ok])
            resid += list(r[mi, ok] - f[mi, ok])
    return f, max(SIGMA_MIN, float(np.std(resid)))


def best_level(f, tau):
    """index of the highest level with some method f <= tau, -1 if none."""
    ok = np.where(np.isnan(f), False, f <= tau).any(0)
    idx = np.flatnonzero(ok)
    return int(idx.max()) if len(idx) else -1


def answer_from_means(sums, cnts, tau):
    """highest level with mean observed r <= tau (among tried configs)."""
    best = (-1, None)
    for mi in range(3):
        for li in range(len(LEVELS)):
            if cnts[mi, li] and sums[mi, li] / cnts[mi, li] <= tau and li > best[0]:
                best = (li, mi)
    return best


def ls_fit(r):
    """least-squares (a, b>=0) per method, for the hierarchical prior."""
    out = []
    for mi in range(3):
        ok = ~np.isnan(r[mi])
        if ok.sum() >= 2:
            b, a = np.polyfit(X[ok], r[mi, ok], 1)
            out.append((a, max(b, 0.0)))
    return out


class Model:
    def __init__(self, logprior, sigma, avail):
        self.post = [logprior.copy() for _ in range(3)]
        self.s2 = sigma ** 2
        self.avail = avail

    def update(self, mi, li, y):
        self.post[mi] += -0.5 * (y - MU[..., li]) ** 2 / self.s2

    def weights(self, mi):
        w = np.exp(self.post[mi] - self.post[mi].max())
        return (w / w.sum()).ravel()

    def sample_best(self, rng, tau):
        cands = []
        for mi in range(3):
            k = rng.choice(GA.size * GB.size, p=self.weights(mi))
            mu = MU.reshape(-1, len(LEVELS))[k]
            ok = np.flatnonzero((mu <= tau) & self.avail[mi])
            cands.append((int(ok.max()) if len(ok) else -1, -mu[ok.max()] if len(ok) else -9, mi))
        cands.sort(reverse=True)
        return cands

    def final(self, tau):
        best = (-1, None, 0.0)
        for mi in range(3):
            p_safe = (self.weights(mi)[:, None] * (MU.reshape(-1, len(LEVELS)) <= tau)).sum(0)
            for li in range(len(LEVELS)):
                if self.avail[mi, li] and p_safe[li] >= CONF and (li > best[0] or (li == best[0] and p_safe[li] > best[2])):
                    best = (li, mi, p_safe[li])
        return best[0], best[1]


class SharedModel:
    """r(m, l) = g0 + sum_{k<=l} delta_k + c_m  (c_dct = 0). Gaussian prior/posterior on
    theta = [g0, delta_1..6, c_dft, c_dwt]; samples are made monotone by clipping delta >= 0.
    One run of any method informs the shared curve g and thus all methods."""
    def __init__(self, prior_mean, prior_sd, sigma, avail):
        self.P = np.diag(1 / np.asarray(prior_sd) ** 2)
        self.h = self.P @ np.asarray(prior_mean)
        self.s2 = sigma ** 2
        self.avail = avail

    @staticmethod
    def phi(mi, li, cells=True):
        v = np.zeros(30 if cells else 9); v[0] = 1; v[1:li + 1] = 1
        if mi > 0:
            v[6 + mi] = 1
        if cells:
            v[9 + mi * len(LEVELS) + li] = 1
        return v

    def update(self, mi, li, y):
        p = self.phi(mi, li)
        self.P += np.outer(p, p) / self.s2
        self.h += p * y / self.s2

    def samples(self, rng, n):
        C = np.linalg.inv(self.P); m = C @ self.h
        th = rng.multivariate_normal(m, C, size=n)
        th[:, 1:7] = np.maximum(th[:, 1:7], 0)
        g = th[:, :1] + np.concatenate([np.zeros((n, 1)), np.cumsum(th[:, 1:7], 1)], 1)  # n x levels
        c = np.stack([np.zeros(n), th[:, 7], th[:, 8]], 1)                                 # n x methods
        u = th[:, 9:].reshape(n, 3, len(LEVELS))                                          # cell deviations
        return g[:, None, :] + c[:, :, None] + u

    def mean_best_method(self, tau):
        C = np.linalg.inv(self.P); th = C @ self.h
        r = self.samples_from(th[None, :])[0]
        lv = [int(np.flatnonzero((r[mi] <= tau) & self.avail[mi]).max()) if ((r[mi] <= tau) & self.avail[mi]).any() else -1
              for mi in range(3)]
        return int(np.argmax(lv))

    @staticmethod
    def samples_from(th):
        th = th.copy(); n = len(th)
        th[:, 1:7] = np.maximum(th[:, 1:7], 0)
        g = th[:, :1] + np.concatenate([np.zeros((n, 1)), np.cumsum(th[:, 1:7], 1)], 1)
        c = np.stack([np.zeros(n), th[:, 7], th[:, 8]], 1)
        return g[:, None, :] + c[:, :, None] + th[:, 9:].reshape(n, 3, len(LEVELS))

    def sample_best(self, rng, tau):
        r = self.samples(rng, 1)[0]
        cands = []
        for mi in range(3):
            ok = np.flatnonzero((r[mi] <= tau) & self.avail[mi])
            cands.append((int(ok.max()) if len(ok) else -1, -r[mi, ok.max()] if len(ok) else -9, mi))
        cands.sort(reverse=True)
        return cands

    def final(self, tau, rng):
        p_safe = (self.samples(rng, 400) <= tau).mean(0)
        best = (-1, None, 0.0)
        for mi in range(3):
            for li in range(len(LEVELS)):
                if self.avail[mi, li] and p_safe[mi, li] >= CONF and (li > best[0] or (li == best[0] and p_safe[mi, li] > best[2])):
                    best = (li, mi, p_safe[mi, li])
        global LAST_PSAFE
        LAST_PSAFE = float(best[2])   # posterior P(safe) of the named configuration (for calibration plots)
        return best[0], best[1]


def theta_fit(r):
    """least-squares theta of the shared model on one dataset's observed grid (for priors)."""
    rows, ys = [], []
    for mi in range(3):
        for li in range(len(LEVELS)):
            if not np.isnan(r[mi, li]):
                rows.append(SharedModel.phi(mi, li, cells=False)); ys.append(r[mi, li])
    th = np.linalg.lstsq(np.array(rows), np.array(ys), rcond=None)[0]
    th[1:7] = np.maximum(th[1:7], 0)
    return th


def run(method, f, sigma, B, tau, rng, logprior, sigma_model):
    avail = ~np.isnan(f)
    sums = np.zeros((3, len(LEVELS))); cnts = np.zeros((3, len(LEVELS)), int)

    def pull(mi, li):
        if NOISE_DF is None:
            y = f[mi, li] + rng.normal(0, sigma)
        else:   # heavy-tailed Student-t noise with the same standard deviation (robustness check)
            y = f[mi, li] + sigma * rng.standard_t(NOISE_DF) / np.sqrt(NOISE_DF / (NOISE_DF - 2))
        sums[mi, li] += y; cnts[mi, li] += 1
        if TRACE is not None:
            TRACE.append((mi, li, y))
        return y

    configs = [(mi, li) for mi in range(3) for li in range(len(LEVELS)) if avail[mi, li]]
    if method == "grid":
        for t in range(B):
            pull(*configs[t % len(configs)])
        return answer_from_means(sums, cnts, tau)
    if method == "random":
        for t in range(B):
            pull(*configs[rng.integers(len(configs))])
        return answer_from_means(sums, cnts, tau)
    if method == "bisection":
        lo = {mi: -1 for mi in range(3)}; hi = {mi: len(LEVELS) for mi in range(3)}
        t, mi = 0, 0
        while t < B and any(hi[m] - lo[m] > 1 for m in range(3)):
            if hi[mi] - lo[mi] > 1:
                mid = (lo[mi] + hi[mi]) // 2
                if avail[mi, mid]:
                    y = pull(mi, mid); t += 1
                    if y <= tau:
                        lo[mi] = mid
                    else:
                        hi[mi] = mid
                else:
                    hi[mi] = mid
            mi = (mi + 1) % 3
        while t < B:  # re-check the current answer and the level above it
            li, mb = answer_from_means(sums, cnts, tau)
            mb = 0 if mb is None else mb
            cand = [(mb, li)] if li >= 0 else []
            if li + 1 < len(LEVELS) and avail[mb, li + 1]:
                cand.append((mb, li + 1))
            if not cand:
                cand = [(mb, 0)]
            pull(*cand[t % len(cand)]); t += 1
        return answer_from_means(sums, cnts, tau)
    if method.startswith("TS-shared"):
        pm, ps = logprior
        model = SharedModel(pm, ps, sigma_model, avail)
        for t in range(B):
            cands = model.sample_best(rng, tau)
            li, _, mi = cands[0]
            if rng.random() < GREEDY:   # keep the method the posterior mean likes, sample only the level
                mb = model.mean_best_method(tau)
                li = [c for c in cands if c[2] == mb][0][0]; mi = mb
            if t == 0:
                li, mi = len(LEVELS) // 2, 0
            elif rng.random() < P_ESCALATE and li + 1 < len(LEVELS) and avail[mi, li + 1]:
                li += 1
            li = max(li, 0)
            if not avail[mi, li]:
                li = int(np.flatnonzero(avail[mi]).min())
            model.update(mi, li, pull(mi, li))
        return model.final(tau, rng)
    # TS / TS-hier
    model = Model(logprior, sigma_model, avail)
    for t in range(B):
        cands = model.sample_best(rng, tau)
        li, _, mi = cands[1] if (rng.random() < 0.5 and len(cands) > 1) else cands[0]
        li = max(li, 0)
        if not avail[mi, li]:
            li = int(np.flatnonzero(avail[mi]).min())
        model.update(mi, li, pull(mi, li))
    return model.final(tau)


def main(results_dir, fw="AutoGluon", tau="0.10", delta="0.02", sigma_model="0.04", conf="0.5", noise_mult="1",
         cell_sd="0.015", greedy="0", only="", dec_shift="0.01"):
    global CONF, CELL_SD, GREEDY
    CELL_SD, GREEDY = float(cell_sd), float(greedy)
    dec_shift = float(dec_shift)   # all learners decide with threshold tau + dec_shift (same rule for everyone)
    tau, delta, sigma_model, CONF = float(tau), float(delta), float(sigma_model), float(conf)
    noise_mult = float(noise_mult)
    data = load(results_dir, fw)
    names = sorted(data)
    T = {ds: truth(data[ds]) for ds in names}
    fits = {ds: ls_fit(data[ds]) for ds in names}
    sig_pool = float(np.median([T[ds][1] for ds in names]))
    vague = np.zeros(AA.shape)
    print(f"{fw}, tau = {tau}: pooled noise sigma (median) = {sig_pool:.3f}")
    for ds in names:
        f, s = T[ds]
        bl = best_level(f, tau)
        print(f"  {ds:27s} sigma {s:.3f}  true best level {LEVELS[bl] if bl >= 0 else 'none'}")
    methods = ["grid", "random", "bisection", "TS-shared", "TS-shared-hier"]
    if only:
        methods = only.split(",")
    thetas = {ds: theta_fit(data[ds]) for ds in names}
    cm, cs = np.zeros(21), np.full(21, CELL_SD)
    vague_shared = (np.r_[[0.05, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0, 0], cm],
                    np.r_[[0.15, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.05, 0.05], cs])
    res = {m: {B: {"correct": [], "unsafe": []} for B in BUDGETS} for m in methods}
    for ds in names:
        f, sigma = T[ds]
        sigma = sigma * noise_mult
        strict = best_level(f, tau - delta)   # an answer must be at least this strong ...
        Th = np.array([thetas[o] for o in names if o != ds])
        hier_shared = (np.r_[Th.mean(0), cm], np.r_[np.maximum(Th.std(0) * 1.5, 0.02), cs])
        others = [p for o in names if o != ds for p in fits[o]]
        P = np.array(others); mu = P.mean(0); cov = np.cov(P.T) * 2.0 + np.eye(2) * 1e-4
        ic = np.linalg.inv(cov); dv = np.stack([AA - mu[0], BB - mu[1]], -1)
        hier = -0.5 * np.einsum("...i,ij,...j->...", dv, ic, dv)
        for m in methods:
            for B in BUDGETS:
                for s in range(SEEDS):
                    rng = np.random.default_rng([names.index(ds), methods.index(m), B, s])
                    prior = hier_shared if m == "TS-shared-hier" else vague_shared
                    li, mi = run(m, f, sigma, B, tau + dec_shift, rng, prior, sigma_model)
                    unsafe = li >= 0 and mi is not None and not (f[mi, li] <= tau + delta)   # ... and truly within tau+delta
                    res[m][B]["correct"].append(li >= strict and not unsafe)
                    res[m][B]["unsafe"].append(unsafe)
    summary = {m: {B: {"p_correct": round(float(np.mean(v["correct"])), 4), "p_unsafe": round(float(np.mean(v["unsafe"])), 4)}
                   for B, v in bb.items()} for m, bb in res.items()}
    print(f"\nP(correct answer) by budget (runs per dataset; full thesis grid = 21), {len(names)} datasets x {SEEDS} seeds")
    print(f"{'method':10s} " + " ".join(f"{B:>6d}" for B in BUDGETS))
    for m in methods:
        print(f"{m:10s} " + " ".join(f"{summary[m][B]['p_correct']:6.2f}" for B in BUDGETS))
    print("P(unsafe answer)")
    for m in methods:
        print(f"{m:10s} " + " ".join(f"{summary[m][B]['p_unsafe']:6.2f}" for B in BUDGETS))
    with open(os.path.join(results_dir, f"adaptive_bench_{fw}_tau{tau:.2f}_d{delta:.2f}_noise{noise_mult:g}_shift{dec_shift:g}.json"), "w") as fh:
        json.dump({"summary": summary, "sigma_pool": sig_pool,
                   "truth": {ds: {"best_level": float(LEVELS[best_level(T[ds][0], tau)]) if best_level(T[ds][0], tau) >= 0 else None,
                                  "sigma": T[ds][1]} for ds in names}}, fh, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
