"""Class-incremental learning experiment: SLD -> SSC -> SLDD.

This is the experiment the reviewers asked for. Without it the
"incremental" claim in the title cannot be accepted.

Setting
  * One shared network, ONE unified output layer over all classes
    (3 + 5 + K classes). Logits of classes not yet seen are masked.
  * Tasks arrive one by one; at test time the task identity is NOT given
    (class-incremental, the hardest and most honest protocol).

Strategies (run all three; they are the rows of the new Table XIII)
  finetune : train on the new task only            -> lower bound (forgetting)
  replay   : new task + replay buffer B, loss = L_cur + lambda * L_replay
             (the proposed method, Eq. 7 of the paper)
  joint    : train on all data seen so far         -> upper bound
  lwf      : Learning without Forgetting (Li & Hoiem 2017), exemplar-free:
             L = CE(new data) + alpha * T^2 * KD(old model -> new model, old classes)
  ewc      : Elastic Weight Consolidation (Kirkpatrick et al. 2017), exemplar-free:
             L = CE(new data) + (ewc_lam / 2) * sum_i F_i (theta_i - theta*_i)^2
             (diagonal Fisher from mini-batch gradients, accumulated over tasks)

Metrics (Lopez-Paz & Ranzato 2017; Chaudhry et al. 2018)
  R[t][j] = test accuracy on task j after training task t
  ACC     = mean_j R[T][j]                          (final average accuracy)
  AIA     = mean_t mean_{j<=t} R[t][j]              (average incremental acc.)
  FGT     = mean_{j<T} max_{t<T} R[t][j] - R[T][j]  (average forgetting)
  BWT     = mean_{j<T} R[T][j] - R[j][j]            (backward transfer)

Usage
  python 03_incremental.py --strategy finetune --seeds 0 1 2
  python 03_incremental.py --strategy replay --memory 500 --lam 1.0 --seeds 0 1 2
  python 03_incremental.py --strategy joint --seeds 0 1 2
  # sensitivity (new Fig.): --memory 100 200 500 1000, --lam 0.5 1 2
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf

from common import load_split, make_ds, mean_std, set_seed
from models import build
import config


def backbone_with_logits(arch, n_total):
    m = build(arch, n_total)
    feat = m.layers[-2].output
    logits = tf.keras.layers.Dense(n_total, name="unified_head")(feat)
    return tf.keras.Model(m.input, logits)


def masked_ce(y, logits, n_seen, smoothing=0.1):
    mask = tf.concat([tf.zeros((n_seen,)),
                      tf.fill((logits.shape[-1] - n_seen,), -1e9)], 0)
    logits = logits + mask
    y = y[:, :n_seen]
    y = y * (1 - smoothing) + smoothing / n_seen
    return tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(y, logits[:, :n_seen]))


def acc_on(model, ds, n_seen):
    correct = total = 0
    fwd = tf.function(lambda z: model(z, training=False))
    for x, y in ds:
        lg = fwd(x).numpy()[:, :n_seen]
        correct += int((lg.argmax(1) == y.numpy().argmax(1)).sum())
        total += len(lg)
    return correct / max(total, 1)


def update_buffer(buffer, df_new, memory, n_seen, rng):
    """Class-balanced random exemplar memory with fixed total size.
    df_new already carries the global label id in column `gid`."""
    pool = pd.concat([buffer, df_new]) if len(buffer) else df_new
    per_class = max(1, memory // n_seen)
    keep = [g.sample(min(len(g), per_class), random_state=int(rng.integers(1e9)))
            for _, g in pool.groupby("gid")]
    return pd.concat(keep).reset_index(drop=True)


def kd_loss(student_logits, teacher_logits, n_old, T=2.0):
    """Knowledge distillation on the classes of earlier tasks (LwF)."""
    p_t = tf.nn.softmax(teacher_logits[:, :n_old] / T)
    log_p_s = tf.nn.log_softmax(student_logits[:, :n_old] / T)
    return -tf.reduce_mean(tf.reduce_sum(p_t * log_p_s, -1)) * T * T


def fisher_diag(model, ds, n_seen, max_batches=200):
    """Diagonal empirical Fisher: mean of squared mini-batch gradients of the
    (unsmoothed) masked cross-entropy on the task just learned."""
    vars_ = model.trainable_variables
    acc = [tf.zeros_like(v) for v in vars_]

    @tf.function
    def g2(x, y):
        with tf.GradientTape() as tape:
            loss = masked_ce(y, model(x, training=False), n_seen, smoothing=0.0)
        return [tf.square(g) if g is not None else tf.zeros_like(v)
                for g, v in zip(tape.gradient(loss, vars_), vars_)]

    n = 0
    for x, y in ds.take(max_batches):
        acc = [a + b for a, b in zip(acc, g2(x, y))]
        n += 1
    return [a / max(n, 1) for a in acc]


def gid_ds(df, n_total, batch, train):
    d = df.copy()
    d["label_id"] = d["gid"]
    return make_ds(d, n_total, batch, train=train)


def run(args, seed):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    tasks, offsets, n_total = [], [], 0
    for name in args.tasks:
        sp, cls = load_split(args.splits, name)
        for s in sp:
            sp[s]["gid"] = sp[s].label_id + n_total
        tasks.append((name, sp, cls))
        offsets.append(n_total)
        n_total += len(cls)

    model = backbone_with_logits(args.arch, n_total)
    opt = tf.keras.optimizers.Adam(args.lr)
    T = len(tasks)
    R = np.zeros((T, T))
    buffer = pd.DataFrame()
    teacher = None                       # LwF: frozen copy of the model after the previous task
    fisher, star = None, None            # EWC: accumulated Fisher and anchor weights
    test_sets = [gid_ds(sp["test"], n_total, 64, False) for _, sp, _ in tasks]

    for t, (name, sp, cls) in enumerate(tasks):
        n_seen = offsets[t] + len(cls)
        if args.strategy == "joint":
            cur_tr = pd.concat([tasks[j][1]["train"] for j in range(t + 1)])
            cur_va = pd.concat([tasks[j][1]["val"] for j in range(t + 1)])
        else:
            cur_tr, cur_va = sp["train"], sp["val"]
        tr = gid_ds(cur_tr, n_total, args.batch, True)
        va = gid_ds(cur_va, n_total, 64, False)
        use_replay = args.strategy == "replay" and len(buffer) > 0
        if use_replay:
            rp = gid_ds(buffer, n_total, args.batch, True).repeat()
            rp_it = iter(rp)

        # compiled graphs (much faster than eager on GPU); rebuilt per task because n_seen changes
        @tf.function
        def step(x, y):
            with tf.GradientTape() as tape:
                loss = masked_ce(y, model(x, training=True), n_seen)
            g = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(g, model.trainable_variables))

        @tf.function
        def step_replay(x, y, xr, yr):
            with tf.GradientTape() as tape:
                loss = (masked_ce(y, model(x, training=True), n_seen)
                        + args.lam * masked_ce(yr, model(xr, training=True), n_seen))
            g = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(g, model.trainable_variables))

        n_old = offsets[t]
        use_lwf = args.strategy == "lwf" and teacher is not None
        use_ewc = args.strategy == "ewc" and fisher is not None
        if use_ewc:
            F_c = [tf.constant(f) for f in fisher]
            S_c = [tf.constant(w) for w in star]

        @tf.function
        def step_lwf(x, y):
            t_logits = teacher(x, training=False)
            with tf.GradientTape() as tape:
                lg = model(x, training=True)
                loss = masked_ce(y, lg, n_seen) + args.alpha * kd_loss(lg, t_logits, n_old)
            g = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(g, model.trainable_variables))

        @tf.function
        def step_ewc(x, y):
            with tf.GradientTape() as tape:
                pen = tf.add_n([tf.reduce_sum(f * tf.square(v - w))
                                for f, v, w in zip(F_c, model.trainable_variables, S_c)])
                loss = masked_ce(y, model(x, training=True), n_seen) + 0.5 * args.ewc_lam * pen
            g = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(g, model.trainable_variables))

        @tf.function
        def val_loss(x, y):
            return masked_ce(y, model(x, training=False), n_seen)

        best, wait, best_w = np.inf, 0, model.get_weights()
        for ep in range(args.epochs):
            for x, y in tr:
                if use_replay:
                    xr, yr = next(rp_it)
                    step_replay(x, y, xr, yr)
                elif use_lwf:
                    step_lwf(x, y)
                elif use_ewc:
                    step_ewc(x, y)
                else:
                    step(x, y)
            vl = np.mean([float(val_loss(x, y)) for x, y in va])
            print(f"[{args.strategy}] task {t+1}/{T} {name} ep {ep+1} val_loss {vl:.4f}")
            if vl < best - 1e-4:
                best, wait, best_w = vl, 0, model.get_weights()
            else:
                wait += 1
                if wait >= args.patience:
                    break
        model.set_weights(best_w)

        for j in range(t + 1):
            R[t, j] = acc_on(model, test_sets[j], n_seen)
        print("R row", t, np.round(R[t, :t + 1], 4))
        if args.strategy == "replay":
            buffer = update_buffer(buffer, sp["train"], args.memory, n_seen, rng)
        if args.strategy == "lwf" and t < T - 1:
            teacher = tf.keras.models.clone_model(model)
            teacher.set_weights(model.get_weights())
            teacher.trainable = False
        if args.strategy == "ewc" and t < T - 1:
            f_new = fisher_diag(model, gid_ds(sp["train"], n_total, args.batch, False), n_seen)
            fisher = f_new if fisher is None else [a + b for a, b in zip(fisher, f_new)]
            star = [v.numpy() for v in model.trainable_variables]
            print("EWC Fisher mean", float(np.mean([f.numpy().mean() for f in fisher])))

    acc = R[T - 1].mean()
    aia = np.mean([R[t, :t + 1].mean() for t in range(T)])
    fgt = np.mean([R[:T - 1, j].max() - R[T - 1, j] for j in range(T - 1)])
    bwt = np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)])
    return {"seed": seed, "R": R.tolist(), "ACC": acc, "AIA": aia, "FGT": fgt, "BWT": bwt,
            "memory": args.memory if args.strategy == "replay" else 0}


def main():
    config.go_to_project()
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["finetune", "replay", "joint", "lwf", "ewc"], default="replay")
    ap.add_argument("--tasks", nargs="+", default=config.TASK_ORDER)
    ap.add_argument("--arch", default="EfficientNetB0")
    ap.add_argument("--splits", default=str(config.SPLITS_DIR))
    ap.add_argument("--memory", type=int, default=500, help="total exemplars in B")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0, help="LwF distillation weight")
    ap.add_argument("--ewc_lam", type=float, default=5000.0, help="EWC penalty weight")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.INC_SEEDS)
    args = ap.parse_args()
    os.makedirs("results/incremental/seeds", exist_ok=True)
    tag = f"{args.strategy}_{args.arch}" + {"replay": f"_M{args.memory}_lam{args.lam}",
                                            "lwf": f"_a{args.alpha}",
                                            "ewc": f"_l{args.ewc_lam:g}"}.get(args.strategy, "")
    runs = []
    for s in args.seeds:                     # each finished seed is saved at once (resume)
        sf = f"results/incremental/seeds/{tag}_s{s}.json"
        if os.path.exists(sf):
            print(f"seed {s}: already done ({sf})")
            runs.append(json.load(open(sf)))
            continue
        r = run(args, s)
        json.dump(r, open(sf, "w"), default=float)
        runs.append(r)
    summ = {k: mean_std([r[k] for r in runs]) for k in ("ACC", "AIA", "FGT", "BWT")}
    with open(f"results/incremental/{tag}.json", "w") as f:
        json.dump({"args": vars(args), "summary_mean_std": summ, "runs": runs}, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
