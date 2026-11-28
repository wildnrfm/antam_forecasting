"""Eleven deep-learning architectures, the training routine, and MOSSA (simplified Sparrow Search).

All models map a window of SEQ_LEN origin days x n_channels to ONE output: the standardised h-day Antam
return. Widths and batch sizes follow Table 3 of the reference journal (Bao et al., 2026) where it gives a
number (see config.DL_UNITS / config.DL_BATCH). Optimiser: AdamW (lr 1e-3, weight decay 1e-4) for every
model; for DPformer the pair (lr, weight decay) is the result of MOSSA on the validation rows.
"""
from __future__ import annotations

import contextlib
import gc
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@contextlib.contextmanager
def _quiet_c_stderr():
    """While TensorFlow is imported it writes two harmless information lines (oneDNN, absl) to the process-level
    stderr, which a notebook shows as a red box. Only the import is silenced; an import error is raised as usual."""
    saved = null = None
    try:
        saved = os.dup(2)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 2)
    except OSError:                                     # no usable stderr: nothing to silence
        for fd in (saved, null):
            if fd is not None:
                os.close(fd)
        yield
        return
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


import numpy as np

with _quiet_c_stderr():
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

from . import config as C

tf.get_logger().setLevel("ERROR")       # silences the harmless "retracing" notices that repeated predict() calls print


# ---------------------------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------------------------
def build_lstm(seq_length, units_1=64, n_feat=1):
    inp = keras.Input(shape=(seq_length, n_feat))
    return keras.Model(inp, layers.Dense(1)(layers.LSTM(units_1)(inp)))


def build_gru(seq_length, units_1=128, n_feat=1):
    inp = keras.Input(shape=(seq_length, n_feat))
    return keras.Model(inp, layers.Dense(1)(layers.GRU(units_1)(inp)))


def build_bilstm(seq_length, units_1=128, n_feat=1):
    inp = keras.Input(shape=(seq_length, n_feat))
    return keras.Model(inp, layers.Dense(1)(layers.Bidirectional(layers.LSTM(units_1))(inp)))


def build_bigru(seq_length, units_1=128, n_feat=1):
    inp = keras.Input(shape=(seq_length, n_feat))
    return keras.Model(inp, layers.Dense(1)(layers.Bidirectional(layers.GRU(units_1))(inp)))


def _encoder_block(x, n_heads, d_model, ff_dim):
    att = layers.MultiHeadAttention(num_heads=n_heads, key_dim=max(1, d_model // n_heads))(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x, att]))
    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(d_model)(ff)
    return layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x, ff]))


def build_transformer(seq_length, units_1=256, n_feat=1, encoder_layers=1):
    """Encoder-only Transformer (embedding 256, 1 head, 1 layer, feed-forward 256)."""
    inp = keras.Input(shape=(seq_length, n_feat))
    x = layers.Dense(units_1)(inp)
    for _ in range(encoder_layers):
        x = _encoder_block(x, 1, units_1, 256)
    return keras.Model(inp, layers.Dense(1)(layers.GlobalAveragePooling1D()(x)))


def build_dlinear(seq_length, units_1=16, n_feat=1):
    """DLinear: moving-average trend + remainder, two separate linear paths (Zeng et al., 2023)."""
    kernel = min(seq_length, max(3, seq_length // 2))
    inp = keras.Input(shape=(seq_length, n_feat))
    trend = layers.AveragePooling1D(pool_size=kernel, strides=1, padding="same")(inp)
    seasonal = layers.Subtract()([inp, trend])
    t = layers.Dense(1)(layers.Flatten()(trend))
    s = layers.Dense(1)(layers.Flatten()(seasonal))
    return keras.Model(inp, layers.Add()([t, s]))


def build_nlinear(seq_length, units_1=16, n_feat=1):
    """NLinear: subtract the last value of every channel, one linear layer, add back the last Antam value."""
    inp = keras.Input(shape=(seq_length, n_feat))
    last = layers.Lambda(lambda z: z[:, -1:, :])(inp)
    x = layers.Flatten()(layers.Subtract()([inp, last]))
    delta = layers.Dense(1)(x)
    last_target = layers.Lambda(lambda z: z[:, -1, 0:1])(inp)
    return keras.Model(inp, layers.Add()([delta, last_target]))


def build_patchtst(seq_length, units_1=128, n_feat=1, n_heads=4, encoder_layers=3, patch_len=2, stride=2):
    """PatchTST (Table 3: batch 256, width 128, 4 heads, feed-forward 128, 3 layers). Patch length 2 with
    non-overlapping stride 2 is an implementation choice (the reference does not give a number)."""
    if seq_length < patch_len:
        raise ValueError("seq_length must be >= patch_len")
    inp = keras.Input(shape=(seq_length, n_feat))
    patches = layers.Lambda(lambda z: tf.signal.frame(z, frame_length=patch_len, frame_step=stride, axis=1))(inp)
    n_patches = (seq_length - patch_len) // stride + 1
    x = layers.Dense(units_1)(layers.Reshape((n_patches, patch_len * n_feat))(patches))
    for _ in range(encoder_layers):
        x = _encoder_block(x, n_heads, units_1, 128)
    return keras.Model(inp, layers.Dense(1)(layers.Flatten()(x)))


def _additive_attention(h, seq_length):
    score = layers.Flatten()(layers.Dense(1, use_bias=False)(h))
    alpha = layers.Reshape((seq_length, 1))(layers.Activation("softmax")(score))
    return layers.Lambda(lambda z: tf.reduce_sum(z, axis=1))(layers.Multiply()([h, alpha]))


def build_lstm_att(seq_length, units_1=64, n_feat=1):
    inp = keras.Input(shape=(seq_length, n_feat))
    h = layers.LSTM(units_1, return_sequences=True)(inp)
    return keras.Model(inp, layers.Dense(1)(_additive_attention(h, seq_length)))


def build_gru_att(seq_length, units_1=256, n_feat=1):
    inp = keras.Input(shape=(seq_length, n_feat))
    h = layers.GRU(units_1, return_sequences=True)(inp)
    return keras.Model(inp, layers.Dense(1)(_additive_attention(h, seq_length)))


def _sinusoidal_pe(n_positions, d_model):
    pos = np.arange(n_positions, dtype=np.float32)[:, None]
    i = np.arange(d_model, dtype=np.float32)[None, :]
    angles = pos * (1.0 / np.power(10000.0, (2 * (i // 2)) / np.float32(d_model)))
    pe = np.zeros((n_positions, d_model), dtype=np.float32)
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe


def _add_pe(x, n_positions, d_model):
    pe = _sinusoidal_pe(n_positions, d_model)
    return layers.Lambda(lambda z: z + tf.constant(pe, dtype=z.dtype))(x)


def build_dpformer(seq_length, units_1=128, n_feat=1, n_heads=4, encoder_layers=1, ff_dim=256):
    """DPformer (Bao et al., 2026): trend / seasonal decomposition of the Antam channel (channel 0, window
    10), a patch + self-attention path for the trend, a conv1d + self-attention path for the seasonal part,
    both paths see the other channels unchanged; outputs fused with a learned weight theta."""
    d_model = units_1
    inp = keras.Input(shape=(seq_length, n_feat))
    kernel = min(10, seq_length)
    price = layers.Lambda(lambda z: z[:, :, 0:1])(inp)
    trend_price = layers.AveragePooling1D(pool_size=kernel, strides=1, padding="same")(price)
    seasonal_price = layers.Subtract()([price, trend_price])
    if n_feat > 1:
        macro = layers.Lambda(lambda z: z[:, :, 1:])(inp)
        trend = layers.Concatenate(axis=-1)([trend_price, macro])
        seasonal = layers.Concatenate(axis=-1)([seasonal_price, macro])
    else:
        trend, seasonal = trend_price, seasonal_price
    patch_len, stride = 2, 1
    n_patches = (seq_length - patch_len) // stride + 1
    t_patches = layers.Lambda(lambda z: tf.signal.frame(z, frame_length=patch_len, frame_step=stride, axis=1))(trend)
    xt = layers.Dense(d_model)(layers.Reshape((n_patches, patch_len * n_feat))(t_patches))
    xt = _add_pe(xt, n_patches, d_model)
    for _ in range(encoder_layers):
        xt = _encoder_block(xt, n_heads, d_model, ff_dim)
    xt = layers.Dense(256, activation="relu")(layers.Flatten()(xt))
    trend_out = layers.Dense(1, name="trend_out")(xt)
    xs = layers.Conv1D(d_model, kernel_size=min(5, seq_length), padding="same")(seasonal)
    xs = _add_pe(xs, seq_length, d_model)
    for _ in range(encoder_layers):
        xs = _encoder_block(xs, n_heads, d_model, ff_dim)
    xs = layers.Dense(256, activation="relu")(layers.Flatten()(xs))
    seasonal_out = layers.Dense(1, name="seasonal_out")(xs)
    theta = layers.Dense(1, activation="sigmoid", name="theta")(layers.Concatenate()([trend_out, seasonal_out]))
    inv_theta = layers.Lambda(lambda z: 1.0 - z)(theta)
    out = layers.Add()([layers.Multiply()([theta, trend_out]), layers.Multiply()([inv_theta, seasonal_out])])
    return keras.Model(inp, out)


BUILDERS = {"lstm": build_lstm, "gru": build_gru, "bilstm": build_bilstm, "bigru": build_bigru,
            "transformer": build_transformer, "dlinear": build_dlinear, "nlinear": build_nlinear,
            "patchtst": build_patchtst, "lstm_att": build_lstm_att, "gru_att": build_gru_att,
            "dpformer": build_dpformer}
assert set(BUILDERS) == set(C.DL_MODELS)


# ---------------------------------------------------------------------------------------------
# Data windows
# ---------------------------------------------------------------------------------------------
def prepare_dl(design, split, h: int, seq_len: int = C.SEQ_LEN, with_test: bool = True) -> dict:
    """z-score every channel with the TRAINING rows only; non-Antam channels clipped to +-SCALE_CLIP;
    the target (h-day return) is standardised with training statistics as well."""
    D = design.dl.to_numpy(dtype=float)
    tr = split.train
    mu = D[tr].mean(axis=0)
    sd = D[tr].std(axis=0)
    sd[sd == 0] = 1.0
    Z = (D - mu) / sd
    Z[:, 1:] = np.clip(Z[:, 1:], -C.SCALE_CLIP, C.SCALE_CLIP)
    y = design.targets(h)
    ymu, ysd = float(y[tr].mean()), float(y[tr].std())
    ysd = ysd if ysd > 0 else 1.0
    steps = np.arange(-seq_len + 1, 1)[None, :]

    def windows(rows):
        idx = np.asarray(rows)[:, None] + steps
        if idx.min() < 0:
            raise ValueError("a window reaches before the first observation")
        W = Z[idx]
        if not np.isfinite(W).all():
            raise ValueError(f"non-finite values in DL windows of design {design.design_id}")
        return W.astype(np.float32)

    out = {"Xtr": windows(tr), "ytr": ((y[tr] - ymu) / ysd).astype(np.float32).reshape(-1, 1),
           "Xva": windows(split.val), "yva": ((y[split.val] - ymu) / ysd).astype(np.float32).reshape(-1, 1),
           "ymu": ymu, "ysd": ysd, "n_feat": D.shape[1]}
    if not np.isfinite(out["ytr"]).all() or not np.isfinite(out["yva"]).all():
        raise ValueError("non-finite targets in DL training / validation rows")
    out["Xte"] = windows(split.test) if with_test else None
    return out


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------
def fit_predict_dl(name: str, design, split, h: int, seed: int = C.SEED, lr: float | None = None,
                   wd: float | None = None, epochs: int | None = None, patience: int | None = None,
                   with_test: bool = True, keep_model: bool = False) -> dict:
    """Train one DL model on the training rows; early stopping and learning-rate reduction use the embargoed
    validation rows only. Returns predicted h-day returns for the validation and (if with_test) test rows."""
    lr = C.BASE_LR if lr is None else float(lr)
    wd = C.BASE_WD if wd is None else float(wd)
    epochs = C.EPOCHS if epochs is None else int(epochs)
    patience = C.PATIENCE if patience is None else int(patience)
    D = prepare_dl(design, split, h, with_test=with_test)
    keras.utils.set_random_seed(int(seed))
    t0 = time.time()
    model = BUILDERS[name](seq_length=C.SEQ_LEN, units_1=C.DL_UNITS[name], n_feat=D["n_feat"])
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=wd), loss="mse")
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(3, patience // 3),
                                          min_lr=1e-6, verbose=0),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, min_delta=1e-5,
                                      restore_best_weights=True),
    ]
    hist = model.fit(D["Xtr"], D["ytr"], validation_data=(D["Xva"], D["yva"]), epochs=epochs,
                     batch_size=C.DL_BATCH[name], callbacks=callbacks, verbose=0)
    hv = [float(v) for v in hist.history["val_loss"]]
    train_s = time.time() - t0

    def back(Xw):
        p = model.predict(Xw, batch_size=1024, verbose=0).reshape(-1).astype(float)
        return p * D["ysd"] + D["ymu"]

    pv = back(D["Xva"])
    pt = back(D["Xte"]) if with_test else None
    n_params = int(model.count_params())
    if not np.isfinite(pv).all() or (pt is not None and not np.isfinite(pt).all()):
        raise FloatingPointError(f"{name} produced non-finite predictions (lr={lr:g}, wd={wd:g})")
    out = {"val": pv, "test": pt,
           "info": {"epochs_run": len(hv), "best_epoch": int(np.argmin(hv)) + 1, "best_val_loss": float(min(hv)),
                    "lr": lr, "wd": wd, "seed": int(seed), "train_seconds": round(train_s, 1), "n_params": n_params,
                    "history": {"loss": [float(v) for v in hist.history["loss"]], "val_loss": hv}}}
    if keep_model:                                    # used by the Shapley step; the caller clears the session
        out["model"], out["data"] = model, D
        return out
    del model
    keras.backend.clear_session()
    gc.collect()
    return out


# ---------------------------------------------------------------------------------------------
# MOSSA (simplified, single objective Sparrow Search) for (learning rate, weight decay)
# ---------------------------------------------------------------------------------------------
def mossa_tune(fitness_fn, n_pop=C.MOSSA_POP, n_iter=C.MOSSA_ITER, lr_range=C.LR_RANGE, wd_range=C.WD_RANGE,
               seed=C.SEED, checkpoint_path=None, ckpt_meta=None, patience_iter=C.MOSSA_PATIENCE,
               min_rel_delta=C.MOSSA_MIN_REL_DELTA, log=print):
    """Sparrow Search with discoverers (20 %), joiners and scouts (10 %), in the normalised space z in [-1,1]^2
    (learning rate on a log scale). fitness_fn(lr, wd) -> float, smaller is better, and must use VALIDATION rows
    only. A checkpoint (JSON) is written after the initial population and after every iteration, so an
    interrupted search resumes exactly; a checkpoint with a different configuration is set aside and ignored.
    Early stop: best fitness has not improved by min_rel_delta (relative) for patience_iter iterations.
    Returns (best_lr, best_wd, history, trace)."""
    rng = np.random.default_rng(seed)
    n_disc = max(1, int(round(C.MOSSA_PRODUCERS * n_pop)))
    n_scout = max(1, int(round(C.MOSSA_WARNERS * n_pop)))
    lo_lr, hi_lr = np.log10(lr_range[0]), np.log10(lr_range[1])
    trace: list = []

    def decode(z):
        lr = 10 ** (lo_lr + (z[0] + 1.0) / 2.0 * (hi_lr - lo_lr))
        wd = wd_range[0] + (z[1] + 1.0) / 2.0 * (wd_range[1] - wd_range[0])
        return float(lr), float(wd)

    def evaluate(z):
        lr, wd = decode(z)
        try:
            f = float(fitness_fn(lr, wd))
        except (MemoryError, tf.errors.ResourceExhaustedError):
            raise                                              # out of memory is not "a bad candidate"
        except Exception as e:                                 # noqa: BLE001  (diverged training)
            log(f"    (candidate lr={lr:.2e} wd={wd:.2e} failed: {type(e).__name__}) -> very bad fitness")
            f = float("inf")
        if not np.isfinite(f):
            f = 1e18
        trace.append({"lr": lr, "wd": wd, "fit": f})
        return f

    def snapshot(it):
        bi = int(fit.argmin())
        lr_b, wd_b = decode(z[bi])
        return {"iter": it, "best_fit": float(fit[bi]), "best_lr": lr_b, "best_wd": wd_b, "n_eval": len(trace)}

    cfg = {"n_pop": n_pop, "n_iter": n_iter, "lr_range": list(lr_range), "wd_range": list(wd_range),
           "seed": seed, "patience_iter": patience_iter, "min_rel_delta": min_rel_delta, **(ckpt_meta or {})}

    def save_ckpt(it):
        if not checkpoint_path:
            return
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        state = {"cfg": cfg, "it": it, "z": z.tolist(), "fit": fit.tolist(), "history": history,
                 "trace": trace, "rng": rng.bit_generator.state}
        tmp = checkpoint_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
        os.replace(tmp, checkpoint_path)

    ck = None
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, encoding="utf-8") as fh:
                saved = json.load(fh)
            if saved.get("cfg") == cfg:
                ck = saved
            else:
                os.replace(checkpoint_path, checkpoint_path + ".other-config.bak")
                log("    (MOSSA checkpoint belongs to another configuration: set aside, search starts again)")
        except Exception as e:                                 # noqa: BLE001
            log(f"    (MOSSA checkpoint unreadable: {type(e).__name__}; search starts again)")

    if ck is not None:
        z, fit = np.array(ck["z"], dtype=float), np.array(ck["fit"], dtype=float)
        history = list(ck["history"])
        trace[:] = ck["trace"]
        rng.bit_generator.state = ck["rng"]
        start_it = int(ck["it"]) + 1
        log(f"    MOSSA: resumed after iteration {ck['it']}/{n_iter}")
    else:
        u = np.stack([(rng.permutation(n_pop) + rng.uniform(size=n_pop)) / n_pop for _ in range(2)], axis=1)
        z = 2.0 * u - 1.0                                       # Latin hypercube start
        fit = np.array([evaluate(zi) for zi in z])
        history = [snapshot(0)]
        log(f"    MOSSA iter  0/{n_iter}: best={history[0]['best_fit']:.4e} lr={history[0]['best_lr']:.2e} "
            f"wd={history[0]['best_wd']:.2e}")
        save_ckpt(0)
        start_it = 1

    ref_best, last_gain = history[0]["best_fit"], 0
    for rec in history[1:]:
        if rec["best_fit"] < ref_best * (1.0 - min_rel_delta):
            ref_best, last_gain = rec["best_fit"], rec["iter"]

    stopped_early = False
    for it in range(start_it, n_iter + 1):
        if patience_iter and (it - 1) - last_gain >= patience_iter:
            log(f"    MOSSA stops early at iteration {it - 1}/{n_iter}: no {100 * min_rel_delta:g}% gain in "
                f"{patience_iter} iterations")
            stopped_early = True
            break
        order = np.argsort(fit)
        rank = np.empty(n_pop, dtype=int)
        rank[order] = np.arange(n_pop)
        best, worst = z[order[0]].copy(), z[order[-1]].copy()
        span = max(fit[order[-1]] - fit[order[0]], 1e-12)
        new = z.copy()
        for i in order[:n_disc]:                                # discoverers: global exploration
            if rng.uniform() < 0.8:
                new[i] = z[i] * np.exp(-it / (rng.uniform(0.1, 1.0) * n_iter))
            else:
                new[i] = z[i] + rng.normal(0, 1, size=2) * 0.15
        for i in order[n_disc:n_pop - n_scout]:                 # joiners
            if rank[i] > n_pop / 2:
                new[i] = 0.3 * rng.normal(0, 1, size=2) * np.exp((worst - z[i]) / ((rank[i] + 1) ** 2))
            else:
                new[i] = best + np.abs(z[i] - best) * rng.normal(0, 1, size=2)
        for i in rng.choice(n_pop, size=n_scout, replace=False):  # scouts (early warners)
            if fit[i] > fit[order[0]]:
                new[i] = best + rng.normal(0, 1, size=2) * np.abs(z[i] - best)
            else:
                gap = (fit[order[-1]] - fit[i]) / span
                step = rng.uniform(-1, 1) * np.abs(z[i] - worst) / (gap + 0.25)
                new[i] = z[i] + np.clip(step, -0.5, 0.5)
        new = np.clip(new, -1.0, 1.0)
        changed = np.any(np.abs(new - z) > 1e-12, axis=1)
        new_fit = fit.copy()
        for i in np.where(changed)[0]:
            new_fit[i] = evaluate(new[i])
        better = new_fit < fit
        z[better] = new[better]
        fit[better] = new_fit[better]
        history.append(snapshot(it))
        log(f"    MOSSA iter {it:3d}/{n_iter}: best={history[-1]['best_fit']:.4e} "
            f"lr={history[-1]['best_lr']:.2e} wd={history[-1]['best_wd']:.2e}")
        if history[-1]["best_fit"] < ref_best * (1.0 - min_rel_delta):
            ref_best, last_gain = history[-1]["best_fit"], it
        save_ckpt(it)

    bi = int(fit.argmin())
    lr_b, wd_b = decode(z[bi])
    history[-1]["stopped_early"] = stopped_early
    return lr_b, wd_b, history, trace


def tune_dpformer(design, split, h: int = C.MOSSA_H, seed: int = C.SEED, checkpoint_path=None,
                  ckpt_meta=None, log=print) -> dict:
    """MOSSA for DPformer on one design. Fitness = MSE of the h-day return on the validation rows; the test
    rows are never built (with_test=False)."""
    y_val = design.targets(h)[split.val]

    def fitness(lr, wd):
        out = fit_predict_dl("dpformer", design, split, h, seed=seed, lr=lr, wd=wd, epochs=C.MOSSA_EPOCHS,
                             patience=C.MOSSA_EPOCHS + 1, with_test=False)
        return float(np.mean((y_val - out["val"]) ** 2))

    t0 = time.time()
    lr, wd, hist, trace = mossa_tune(fitness, seed=seed, checkpoint_path=checkpoint_path, ckpt_meta=ckpt_meta, log=log)
    return {"lr": lr, "wd": wd, "history": hist, "n_evaluations": len(trace), "best_fit": hist[-1]["best_fit"],
            "iterations_run": hist[-1]["iter"], "stopped_early": bool(hist[-1].get("stopped_early", False)),
            "design": design.design_id, "h": h, "seconds_this_session": round(time.time() - t0, 1),
            "trace": trace}
