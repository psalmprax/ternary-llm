# ternary_loop_simulation.py - numpy only, about 10 seconds:  python ternary_loop_simulation.py
#
# Four small numerical checks on "what goes wrong when the SAME ternary block is applied many times",
# using a random (untrained) residual block  h <- normalize(h + eps * B tanh(A h))  on a 256-wide state.
#   [0] how crude is ternary rounding of a Gaussian matrix
#   [1] weight error over n passes: stacked (n different blocks) vs looped (one block) vs looped + free masks
#   [2] state rounding in a loop: round-to-nearest vs stochastic rounding vs carrying the remainder
#   [3] precision by feedback: a ternary matrix used as the answer vs as a correction step with an exact residual
import numpy as np, time

t0 = time.time()
d = 256; eps = 0.02
n_list = [1, 2, 4, 8, 16, 32, 64]; nmax = 64; SEEDS = 30


def tern(W):
    a = np.mean(np.abs(W))
    T = np.clip(np.rint(W / a), -1, 1)
    alpha = np.sum(W * T) / np.sum(T * T)   # least-squares scale for this ternary pattern
    return alpha * T


def unit(v):
    return v / np.linalg.norm(v)


# [0] how crude is ternary?
rng = np.random.default_rng(123)
W = rng.standard_normal((d, d))
print(f"[0] ternary relative error on a Gaussian matrix (Frobenius): {np.linalg.norm(tern(W)-W)/np.linalg.norm(W):.3f}")


# [1] weight error: stacked vs looped vs looped with free sign/permutation masks
def exp1(mode, seed):
    rng = np.random.default_rng(seed)
    h0 = unit(rng.standard_normal(d))
    if mode == "stacked":
        As = rng.standard_normal((nmax, d, d)); Bs = rng.standard_normal((nmax, d, d)) / d
    else:
        A = rng.standard_normal((d, d)); B = rng.standard_normal((d, d)) / d
        Aq, Bq = tern(A), tern(B)
    if mode == "masked":
        pin = [rng.permutation(d) for _ in range(nmax)]; sin_ = rng.choice([-1.0, 1.0], size=(nmax, d))
        pout = [rng.permutation(d) for _ in range(nmax)]; sout = rng.choice([-1.0, 1.0], size=(nmax, d))
    h = h0.copy(); hq = h0.copy(); errs = {}; gs = []
    for k in range(nmax):
        if mode == "stacked":
            A_, B_ = As[k], Bs[k]; Aq_, Bq_ = tern(A_), tern(B_)
            f = lambda v: B_ @ np.tanh(A_ @ v); fq = lambda v: Bq_ @ np.tanh(Aq_ @ v)
        elif mode == "looped":
            f = lambda v: B @ np.tanh(A @ v); fq = lambda v: Bq @ np.tanh(Aq @ v)
        else:
            pi, si, po, so = pin[k], sin_[k], pout[k], sout[k]
            f = lambda v: so * (B @ np.tanh(A @ (si * v)[pi]))[po]
            fq = lambda v: so * (Bq @ np.tanh(Aq @ (si * v)[pi]))[po]
        gs.append(eps * (fq(h) - f(h)))          # error injected at this pass, measured on the exact trajectory
        h = unit(h + eps * f(h)); hq = unit(hq + eps * fq(hq))
        if (k + 1) in n_list:
            errs[k + 1] = np.linalg.norm(hq - h)
    gs = np.array(gs)
    cos = np.mean([gs[i] @ gs[i + 1] / (np.linalg.norm(gs[i]) * np.linalg.norm(gs[i + 1])) for i in range(nmax - 1)])
    return errs, cos


res1 = {}
for mode in ("stacked", "looped", "masked"):
    runs = [exp1(mode, s) for s in range(SEEDS)]
    mean_err = {n: float(np.mean([r[0][n] for r in runs])) for n in n_list}
    xs = np.log([n for n in n_list if n <= 16]); ys = np.log([mean_err[n] for n in n_list if n <= 16])
    res1[mode] = dict(err=mean_err, slope=float(np.polyfit(xs, ys, 1)[0]), cos=float(np.mean([r[1] for r in runs])))
print("\n[1] distance between the ternary and the exact state after n passes (mean of 30 seeds)")
print("    n      stacked    looped   looped+masks")
for n in n_list:
    print(f"   {n:3d}     {res1['stacked']['err'][n]:.4f}    {res1['looped']['err'][n]:.4f}    {res1['masked']['err'][n]:.4f}")
print("    growth exponent (fit n<=16): stacked %.2f, looped %.2f, looped+masks %.2f" %
      (res1['stacked']['slope'], res1['looped']['slope'], res1['masked']['slope']))
print("    cosine between errors injected at consecutive passes: stacked %+.3f, looped %+.3f, looped+masks %+.3f" %
      (res1['stacked']['cos'], res1['looped']['cos'], res1['masked']['cos']))
print("    looped / stacked error: %.2f at n=16, %.2f at n=64" %
      (res1['looped']['err'][16] / res1['stacked']['err'][16], res1['looped']['err'][64] / res1['stacked']['err'][64]))


# [2] state rounding in a loop: nearest vs stochastic vs carried remainder (full-precision weights)
def exp2(bits, seed):
    rng = np.random.default_rng(1000 + seed)
    A = rng.standard_normal((d, d)); B = rng.standard_normal((d, d)) / d
    f = lambda v: B @ np.tanh(A @ v)
    h0 = unit(rng.standard_normal(d)); delta = 0.5 / 2 ** bits
    q = lambda x: delta * np.rint(x / delta)

    def qs(x):
        y = x / delta; lo = np.floor(y)
        return delta * (lo + (rng.random(d) < (y - lo)))
    h = h0.copy(); a = q(h0); b_ = q(h0); c_ = q(h0); r = np.zeros(d)
    for k in range(nmax):
        h = h + eps * f(h)
        a = q(a + eps * f(a))                     # write back, round to nearest
        b_ = qs(b_ + eps * f(b_))                 # write back, stochastic rounding
        t = c_ + eps * f(c_) + r; c_new = q(t); r = t - c_new; c_ = c_new   # carry the remainder
    move = np.linalg.norm(h - h0)
    return (np.linalg.norm(a - h) / move, np.linalg.norm(b_ - h) / move, np.linalg.norm(c_ - h) / move,
            np.linalg.norm(a - q(h0)) / move)


print("\n[2] error after 64 passes, as a fraction of the distance the exact state travelled (mean of 10 seeds)")
print("    state bits   nearest   stochastic   carry    (distance the nearest-rounded state moved)")
for bits in [4, 6, 8, 10]:
    v = np.mean([exp2(bits, s) for s in range(10)], axis=0)
    print(f"      {bits:3d}        {v[0]:.3f}     {v[1]:.3f}      {v[2]:.3f}     {v[3]:.3f}")


# [3] precision by feedback: ternary matrix as the answer (open loop) vs as a correction step with exact residual
def exp3(c, seed, K=32):
    rng = np.random.default_rng(2000 + seed)
    A = np.eye(d) + c * rng.standard_normal((d, d)) / np.sqrt(d)
    M = np.linalg.inv(A); Mq = np.eye(d) + tern(M - np.eye(d))
    b = rng.standard_normal(d); xt = np.linalg.solve(A, b)
    rho = float(np.max(np.abs(np.linalg.eigvals(np.eye(d) - Mq @ A))))
    open_err = np.linalg.norm(Mq @ b - xt) / np.linalg.norm(xt)
    x = np.zeros(d); hist = {}
    x16 = np.zeros(d); A16 = A.astype(np.float16); b16 = b.astype(np.float16)
    for k in range(1, K + 1):
        x = x + Mq @ (b - A @ x)                  # ternary correction, residual computed exactly
        r16 = (b16 - A16 @ x16.astype(np.float16)).astype(np.float64)
        x16 = x16 + Mq @ r16                      # same, residual computed in 16-bit floats
        if k in (1, 2, 4, 8, 16, 32):
            hist[k] = np.linalg.norm(x - xt) / np.linalg.norm(xt)
    return rho, open_err, hist, np.linalg.norm(x16 - xt) / np.linalg.norm(xt)


print("\n[3] solve A x = b with a ternary approximation of the inverse (10 seeds, relative error; closed-loop columns are geometric means)")
print("    c     contraction  open-loop   closed loop after k = 1, 2, 4, 8, 16, 32 corrections                      16-bit residual floor")
for c in [0.2, 0.4, 0.8]:
    runs = [exp3(c, s) for s in range(10)]
    rho = np.mean([r[0] for r in runs]); op = np.mean([r[1] for r in runs]); fl = np.mean([r[3] for r in runs])
    hs = [float(np.exp(np.mean(np.log([r[2][k] for r in runs])))) for k in (1, 2, 4, 8, 16, 32)]   # errors span many decades
    print(f"    {c:.1f}   {rho:.3f}        {op:.3f}       " + "  ".join(f"{h:.1e}" for h in hs) + f"     {fl:.1e}")

print(f"\ndone in {time.time() - t0:.1f} s")
