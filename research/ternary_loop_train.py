# ternary_loop_train.py - toy test: do ternary weights and looping compound when the model is TRAINED?
# Runs on CPU with JAX:  python ternary_loop_train.py full     (about 25 minutes on 2 cores; single parts: distinct, repeat, carry, posthoc, long, share, drift)
#
# Teacher: a full-precision residual network on a 32-wide unit-norm state, 8 passes,
#          h <- normalize(h + tanh(h A_k) B_k), each block 32 -> 8 -> 32.
#   "distinct": 8 different blocks (what a normal deep network is; 65,536 bits at 16-bit weights)
#   "repeat"  : one block applied 8 times (a task that really is a loop; 8,192 bits)
# Students copy the teacher's state after every pass (deep supervision, free-running rollout):
#   full precision (16-bit) or ternary (BitNet absmean rounding, straight-through gradients),
#   stacked (8 blocks) or looped (1 block + a per-pass embedding),
#   optionally with free masks: a seeded sign flip + permutation of the state per pass (no stored bytes),
#   optionally with low-bit activations, written back rounded or kept in a full-precision register (carry).
# Two checks: "posthoc" rounds trained full-precision students to ternary without retraining (the case the
# numpy simulation models); "long" repeats one matched-bits comparison with 3x the training steps.
# Partial sharing: "share" uses teachers whose 8 blocks are partly alike and students with 1, 2, 4 or 8 ternary blocks in
# rotation, or one shared block plus a few private units per pass; "drift" uses a teacher whose neighbouring blocks are alike.
import os, sys, json, math, time, zlib, csv
import numpy as np
import jax, jax.numpy as jnp
from jax import tree_util as tu

MODE = globals().get("MODE", sys.argv[1] if len(sys.argv) > 1 else "full")
D, T, MT, GAIN = 32, 8, 8, 0.1            # state width, passes, teacher hidden width, update gain
STEPS, BATCH, LR, EVAL_N, SEEDS = 3000, 256, 1e-2, 4096, 3
LOG3 = math.log2(3.0)

def unit(h):
    return h / jnp.sqrt(jnp.sum(h * h, axis=-1, keepdims=True) + 1e-12)

def make_teacher(seed, repeat):
    rng = np.random.default_rng(seed)
    nb = 1 if repeat else T
    A = rng.standard_normal((nb, D, MT)).astype(np.float32)
    B = (GAIN * rng.standard_normal((nb, MT, D)) / np.sqrt(MT)).astype(np.float32)
    return {"A": jnp.asarray(A), "B": jnp.asarray(B)}

def teacher_states(tp, x):
    hs = []; h = x; nb = tp["A"].shape[0]
    for k in range(T):
        i = k % nb
        h = unit(h + jnp.tanh(h @ tp["A"][i]) @ tp["B"][i])
        hs.append(h)
    return jnp.stack(hs, 0)

def make_teacher_mixed(share, drift=None):   # a teacher whose 8 blocks are partly alike
    base, own = make_teacher(1, repeat=True), make_teacher(0, repeat=False)       # the "repeat" and "distinct" teachers
    if drift is None:                        # block k = sqrt(share) * the repeat block + sqrt(1 - share) * distinct block k
        return {k: math.sqrt(share) * base[k] + math.sqrt(1.0 - share) * own[k] for k in ("A", "B")}
    out = {}                                 # drifting layers: block k = drift * block k-1 + sqrt(1 - drift^2) * distinct block k
    for k in ("A", "B"):
        w = [np.asarray(own[k][0])]
        for j in range(1, T):
            w.append(drift * w[-1] + math.sqrt(1.0 - drift ** 2) * np.asarray(own[k][j]))
        out[k] = jnp.asarray(np.stack(w))
    return out

def layer_overlap(tp, n=4096):               # mean cosine between the updates two different blocks make to the same state
    x = unit(jnp.asarray(np.random.default_rng(7).standard_normal((n, D)).astype(np.float32)))
    U = jnp.stack([jnp.tanh(x @ tp["A"][k]) @ tp["B"][k] for k in range(tp["A"].shape[0])])
    U = U / jnp.sqrt(jnp.sum(U * U, axis=-1, keepdims=True))
    C = np.asarray(jnp.einsum("knd,lnd->kl", U, U)) / n
    return float(C[~np.eye(len(C), dtype=bool)].mean()), float(np.mean([C[k, k + 1] for k in range(len(C) - 1)]))

def tern_ste(W):                           # BitNet-style absmean ternarization, straight-through gradient
    a = jnp.mean(jnp.abs(W), axis=(1, 2), keepdims=True) + 1e-8
    Wq = a * jnp.clip(jnp.round(W / a), -1.0, 1.0)
    return W + jax.lax.stop_gradient(Wq - W)

def tern_posthoc(W):                       # same ternary pattern with the best-fitting scale; only used to round a trained model
    a = jnp.mean(jnp.abs(W), axis=(1, 2), keepdims=True) + 1e-8
    Tn = jnp.clip(jnp.round(W / a), -1.0, 1.0)
    alpha = jnp.sum(W * Tn, axis=(1, 2), keepdims=True) / (jnp.sum(Tn * Tn, axis=(1, 2), keepdims=True) + 1e-8)
    return alpha * Tn

def quant_ste(s, bits):                    # 2^bits - 1 levels including zero, clipped at 3 sigma of a coordinate
    clip = 3.0 / math.sqrt(D); half = (2 ** bits - 2) / 2.0
    delta = clip / half
    q = jnp.clip(jnp.round(s / delta), -half, half) * delta
    return s + jax.lax.stop_gradient(q - s)

def make_masks(seed):                      # free masks: seeded sign flips and permutations, no stored bytes
    rng = np.random.default_rng(seed)
    return {"p_in": np.stack([rng.permutation(D) for _ in range(T)]),
            "p_out": np.stack([rng.permutation(D) for _ in range(T)]),
            "s_in": rng.choice([-1.0, 1.0], size=(T, D)).astype(np.float32),
            "s_out": rng.choice([-1.0, 1.0], size=(T, D)).astype(np.float32)}

def n_blocks(cfg):                          # how many different blocks the 8 passes use
    return cfg.get("K") or (T if cfg["kind"] == "stacked" else 1)

def block_index(cfg, k):                    # which block pass k uses: in rotation (ABAB...) or neighbours tied (AABB...)
    K = n_blocks(cfg)
    return (k * K) // T if cfg.get("pattern") == "adjacent" else k % K

def init_student(key, cfg):
    nb = n_blocks(cfg)
    p = {"A": jax.random.normal(key, (nb, D, cfg["m"])),      # unit-scale parameters, fixed output scale below
         "B": jnp.zeros((nb, cfg["m"], D))}                    # zero-initialised residual branch: starts as "do nothing"
    if cfg["kind"] == "looped":
        p["e"] = jnp.zeros((T, D))                              # per-pass embedding added to the block input (16-bit, counted)
    if cfg.get("mp"):                                           # private units for each pass, next to the shared block
        p["Ap"] = jax.random.normal(jax.random.fold_in(key, 1), (T, D, cfg["mp"]))
        p["Bp"] = jnp.zeros((T, cfg["mp"], D))
    return p

def student_states(p, x, cfg, masks):
    A, B = p["A"], p["B"]
    if cfg["tern"] == "posthoc":             # round the trained full-precision weights, no retraining
        A, B = tern_posthoc(A), tern_posthoc(B)
    elif cfg["tern"]:
        A, B = tern_ste(A), tern_ste(B)
    scale = GAIN / math.sqrt(cfg["m"] + (cfg.get("mp") or 0))
    if cfg.get("mp"):
        Ap, Bp = (tern_ste(p["Ap"]), tern_ste(p["Bp"])) if cfg["tern"] else (p["Ap"], p["Bp"])
    s = x; outs = []
    for k in range(T):
        i = block_index(cfg, k)
        q = quant_ste(s, cfg["act_bits"]) if cfg.get("act_bits") else s    # what the block sees
        inp = (q + p["e"][k]) if "e" in p else q
        if cfg.get("masks"):
            inp = (inp * masks["s_in"][k])[:, masks["p_in"][k]]
        u = (jnp.tanh(inp @ A[i]) @ B[i]) * scale
        if cfg.get("mp"):
            u = u + (jnp.tanh(inp @ Ap[k]) @ Bp[k]) * scale
        if cfg.get("masks"):
            u = u[:, masks["p_out"][k]] * masks["s_out"][k]
        base = q if (cfg.get("act_bits") and not cfg.get("carry")) else s   # write-back rounds the state; carry keeps the register
        s = unit(base + u)
        outs.append(s)
    return jnp.stack(outs, 0)

def stored_bits(cfg):
    nb = n_blocks(cfg)
    b = (nb * cfg["m"] + T * (cfg.get("mp") or 0)) * 2 * D * (LOG3 if cfg["tern"] else 16.0)
    if cfg["kind"] == "looped":
        b += T * D * 16.0
    return b

def make_run(cfg, tp, masks, steps, posthoc=False):
    def loss_fn(p, x, H):
        S = student_states(p, x, cfg, masks)
        return jnp.mean(jnp.sum((S - H) ** 2, -1))
    def run(key):
        kinit, kdata, keval = jax.random.split(key, 3)
        p = init_student(kinit, cfg)
        zeros = tu.tree_map(jnp.zeros_like, p)
        def step(carry, i):
            p, m, v = carry
            x = unit(jax.random.normal(jax.random.fold_in(kdata, i), (BATCH, D)))
            H = teacher_states(tp, x)
            l, g = jax.value_and_grad(loss_fn)(p, x, H)
            t = (i + 1).astype(jnp.float32)
            lr = LR * 0.5 * (1.0 + jnp.cos(jnp.pi * i / steps))
            m = tu.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
            v = tu.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
            p = tu.tree_map(lambda w, a, b: w - lr * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8), p, m, v)
            return (p, m, v), l
        (p, _, _), losses = jax.lax.scan(step, (p, zeros, zeros), jnp.arange(steps))
        xe = unit(jax.random.normal(keval, (EVAL_N, D)))
        He = teacher_states(tp, xe); Se = student_states(p, xe, cfg, masks)
        per_pass = jnp.sqrt(jnp.mean(jnp.sum((Se - He) ** 2, -1), axis=1))
        ident = jnp.sqrt(jnp.mean(jnp.sum((xe[None] - He) ** 2, -1), axis=1))
        curve = jnp.mean(losses[: (steps // 10) * 10].reshape(10, -1), axis=1)
        if posthoc:                              # the same trained weights, rounded to ternary after training
            Sq = student_states(p, xe, dict(cfg, tern="posthoc"), masks)
            return per_pass, ident, curve, jnp.sqrt(jnp.mean(jnp.sum((Sq - He) ** 2, -1), axis=1))
        return per_pass, ident, curve
    return jax.jit(jax.vmap(run))

FAM = {"fp stacked": dict(kind="stacked", tern=False),
       "ternary stacked": dict(kind="stacked", tern=True),
       "fp looped": dict(kind="looped", tern=False),
       "fp looped + masks": dict(kind="looped", tern=False, masks=True),
       "ternary looped": dict(kind="looped", tern=True),
       "ternary looped + masks": dict(kind="looped", tern=True, masks=True)}
LOG = globals().get("LOG", [])
FAM.update({"ternary 2 blocks": dict(kind="looped", tern=True, K=2),               # K blocks used in rotation: ABAB...
            "ternary 4 blocks": dict(kind="looped", tern=True, K=4),
            "ternary 8 blocks": dict(kind="looped", tern=True, K=8),               # a stack that also has the per-pass embedding
            "ternary 2 blocks adjacent": dict(kind="looped", tern=True, K=2, pattern="adjacent"),   # AAAABBBB
            "ternary 4 blocks adjacent": dict(kind="looped", tern=True, K=4, pattern="adjacent"),   # AABBCCDD
            "ternary core + private": dict(kind="looped", tern=True)})             # one shared block + mp private units per pass

def run_cfg(task, tp, family, m, act_bits=None, carry=False, steps=None, posthoc=False, mp=None):
    cfg = dict(FAM[family], m=m, act_bits=act_bits, carry=carry, mp=mp)
    masks = make_masks(1234) if cfg.get("masks") else None
    steps = steps or STEPS
    tag = f"{task}|{family}|{m}|{act_bits}|{carry}" + (f"|mp{mp}" if mp else "")
    keys = jax.random.split(jax.random.PRNGKey(zlib.crc32(tag.encode()) % (2 ** 31)), SEEDS)
    t0 = time.time()
    out = make_run(cfg, tp, masks, steps, posthoc)(keys)
    pp, ident, curve = out[:3]
    pp = np.asarray(pp); ident = np.asarray(ident); curve = np.asarray(curve).mean(0)
    rec = dict(task=task, family=family, m=m, bits=round(stored_bits(cfg)), act_bits=act_bits, carry=carry, steps=steps,
               err_final=float(pp[:, -1].mean()), err_final_sd=float(pp[:, -1].std()),
               err_pass1=float(pp[:, 0].mean()), err_pass4=float(pp[:, 3].mean()),
               per_seed_final=[float(v) for v in pp[:, -1]], per_pass=[float(v) for v in pp.mean(0)],
               identity_final=float(ident[:, -1].mean()), identity_pass1=float(ident[:, 0].mean()),
               loss_curve=[float(v) for v in curve], seconds=round(time.time() - t0, 1))
    if posthoc:
        ppq = np.asarray(out[3])
        rec.update(posthoc_final=float(ppq[:, -1].mean()), posthoc_final_sd=float(ppq[:, -1].std()),
                   posthoc_per_pass=[float(v) for v in ppq.mean(0)])
    rec["mp"] = mp
    key = lambda r: (r["task"], r["family"], r["m"], r["act_bits"], r["carry"], r["steps"], r.get("mp"))
    old = [i for i, r in enumerate(LOG) if key(r) == key(rec)]
    if old:                                      # same configuration and seeds as an earlier run: replace it, say if it reproduced
        print(f"   (re-run of an earlier configuration: final err before {LOG[old[0]]['err_final']:.6f}, now {rec['err_final']:.6f})")
        LOG[old[0]] = rec
    else:
        LOG.append(rec)
    extra = "" if act_bits is None else f" act={act_bits}b {'carry' if carry else 'write-back'}"
    if mp:
        extra = f" +{mp} per pass"
    print(f"{task:8s} {family:24s} m={m:4d}{extra:18s} bits={rec['bits']:7d}  final err {rec['err_final']:.4f} +- {rec['err_final_sd']:.4f}"
          f"  (pass1 {rec['err_pass1']:.4f}, pass4 {rec['err_pass4']:.4f}; doing nothing {rec['identity_final']:.3f};"
          f" loss last/prev tenth {curve[-1]:.5f}/{curve[-2]:.5f})  {rec['seconds']}s", flush=True)
    if posthoc:
        print("   rounded to ternary after training: final err %.4f +- %.4f; per pass %s" % (rec["posthoc_final"], rec["posthoc_final_sd"],
              " ".join("%.3f" % v for v in rec["posthoc_per_pass"])), flush=True)
    return rec

# widths chosen so that families land on the same stored-bit budgets (see stored_bits)
GRID_DISTINCT = [("fp stacked", 8), ("fp stacked", 32),                                   # same size as the teacher; 4x larger
                 ("fp stacked", 2), ("ternary stacked", 20), ("fp looped", 12), ("fp looped + masks", 12),
                 ("ternary looped", 121), ("ternary looped + masks", 121),                # ~16.4k bits
                 ("fp stacked", 4), ("ternary stacked", 40), ("fp looped", 28), ("fp looped + masks", 28),
                 ("ternary looped", 283), ("ternary looped + masks", 283),                # ~32.8k bits
                 ("ternary stacked", 32), ("fp looped", 32), ("ternary looped", 32)]     # same width m=32, 2x2
GRID_REPEAT = [("fp looped", 8), ("ternary looped", 8), ("fp stacked", 8), ("ternary stacked", 8),        # same width m=8, 2x2
               ("fp looped", 32), ("ternary looped", 32), ("fp stacked", 32), ("ternary stacked", 32),    # same width m=32, 2x2
               ("fp looped", 2), ("ternary looped", 20),                                                  # ~6.1k bits
               ("fp looped", 4), ("ternary looped", 40), ("ternary looped + masks", 40),                 # ~8.2k bits
               ("ternary looped", 81), ("ternary looped + masks", 81),                                    # ~12.3k bits (= fp looped m=8)
               ("ternary looped", 162),
               ("fp stacked", 2), ("fp stacked", 4)]                                                    # full precision, narrower than the teacher
GRID_CARRY = [(b, c) for b in (3, 4, 6, 8) for c in (False, True)]
CARRY_M = 81

def save():
    cache = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); os.makedirs(cache, exist_ok=True)
    with open(os.path.join(cache, "ternary_loop_runs.json"), "w") as f:
        json.dump(LOG, f)
    cols = ["task", "family", "m", "bits", "act_bits", "carry", "steps", "err_final", "err_final_sd", "err_pass1", "err_pass4",
            "identity_final", "seconds", "mp"]
    with open("ternary_loop_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["err_pass%d" % (k + 1) for k in range(T)] + ["posthoc_final", "posthoc_final_sd"]
                   + ["posthoc_pass%d" % (k + 1) for k in range(T)])
        for r in LOG:
            ph = ([r["posthoc_final"], r["posthoc_final_sd"]] + r["posthoc_per_pass"]) if "posthoc_final" in r else [""] * (2 + T)
            w.writerow([r.get(c, "") for c in cols] + [round(v, 5) for v in r["per_pass"]] + [v if v == "" else round(v, 5) for v in ph])

if MODE == "calib":
    tp = make_teacher(0, repeat=False)
    run_cfg("distinct", tp, "fp stacked", 8)
    run_cfg("distinct", tp, "fp stacked", 32)
    run_cfg("distinct", tp, "ternary looped", 283, steps=200)
    run_cfg("distinct", tp, "ternary looped", 283, steps=600)
    run_cfg("repeat", make_teacher(1, repeat=True), "fp looped", 8)
if MODE in ("full", "distinct"):
    tp = make_teacher(0, repeat=False)
    for fam, m in GRID_DISTINCT:
        run_cfg("distinct", tp, fam, m)
    save()
if MODE in ("full", "repeat"):
    tp = make_teacher(1, repeat=True)
    for fam, m in GRID_REPEAT:
        run_cfg("repeat", tp, fam, m)
    save()
if MODE in ("full", "carry"):
    tp = make_teacher(1, repeat=True)
    for bits_, carry_ in GRID_CARRY:
        run_cfg("repeat", tp, "ternary looped", CARRY_M, act_bits=bits_, carry=carry_)
    save()
GRID_POSTHOC = [("fp stacked", 32), ("fp looped", 32), ("fp stacked", 128), ("fp looped", 128)]
GRID_POSTHOC_TRAINED = [("ternary stacked", 128), ("ternary looped", 128)]     # ternary trained in place, same width, for contrast
GRID_LONG = [("fp stacked", 2), ("ternary stacked", 20), ("fp looped", 12), ("ternary looped", 121)]
if MODE in ("full", "posthoc"):
    tp = make_teacher(1, repeat=True)
    for fam, m in GRID_POSTHOC:
        run_cfg("repeat", tp, fam, m, posthoc=True)
    for fam, m in GRID_POSTHOC_TRAINED:
        run_cfg("repeat", tp, fam, m)
    save()
if MODE in ("full", "long"):
    tp = make_teacher(0, repeat=False)
    for fam, m in GRID_LONG:
        run_cfg("distinct", tp, fam, m, steps=3 * STEPS)
    save()

# ---- partial sharing --------------------------------------------------------------------------------------------------
SHARE_LEVELS = [0.0, 0.5, 0.75, 0.9, 1.0]     # share of each teacher block's weight variance that is common to all 8 blocks
GRID_SHARE = [("ternary looped", 128, None), ("ternary 2 blocks", 64, None), ("ternary 4 blocks", 32, None), ("ternary 8 blocks", 16, None),
              ("ternary core + private", 64, 8), ("ternary core + private", 96, 4),                # these six: 8,192 ternary weights each
              ("ternary looped", 32, None), ("ternary 2 blocks", 32, None), ("ternary 8 blocks", 32, None)]   # same width 32
GRID_DRIFT = [("ternary looped", 128, None), ("ternary 2 blocks", 64, None), ("ternary 2 blocks adjacent", 64, None),
              ("ternary 4 blocks", 32, None), ("ternary 4 blocks adjacent", 32, None), ("ternary 8 blocks", 16, None),
              ("ternary core + private", 64, 8),
              ("ternary looped", 32, None), ("ternary 2 blocks adjacent", 32, None), ("ternary 8 blocks", 32, None)]
DRIFT_RHO = 0.9                               # each block = 0.9 * the previous block + a fresh part

def share_task(share):
    return "distinct" if share == 0 else "repeat" if share == 1 else "share%.2f" % share

def done(task, family, m, mp):                # already trained with the standard number of steps?
    return any((r["task"], r["family"], r["m"], r.get("mp"), r["act_bits"], r["steps"]) == (task, family, m, mp, None, STEPS) for r in LOG)

if MODE in ("full", "share"):
    for share_ in globals().get("SHARE_ONLY", SHARE_LEVELS):
        tp = make_teacher(0, repeat=False) if share_ == 0 else make_teacher(1, repeat=True) if share_ == 1 else make_teacher_mixed(share_)
        for fam, m, mp in GRID_SHARE:
            if not done(share_task(share_), fam, m, mp):
                run_cfg(share_task(share_), tp, fam, m, mp=mp)
        save()
if MODE in ("full", "drift"):
    tp = make_teacher_mixed(None, drift=DRIFT_RHO)
    for fam, m, mp in GRID_DRIFT:
        if not done("drift%.2f" % DRIFT_RHO, fam, m, mp):
            run_cfg("drift%.2f" % DRIFT_RHO, tp, fam, m, mp=mp)
    save()
