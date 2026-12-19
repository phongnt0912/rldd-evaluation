"""Fit the eight study methods on participant-disjoint folds."""

import argparse
import gc
from pathlib import Path

import numpy as np

from rldd import FEATURES, SEED, assignments, load_frames, temporal_features, valid

TCN_CHUNK = 720
TCN_CHUNKS_EP = 3000
TCN_MAX_EPOCHS = 30
TCN_PATIENCE = 5
TCN_FILTERS = 32
TCN_DILATIONS = [1, 2, 4, 8, 16, 32, 64, 128]

EYE_ROWS = (14, 54)
EYE_MAX_TRAIN = 40000
EYE_MAX_CALIB = 8000
EYE_EPOCHS = 10
EYE_BATCH = 256


def resample_mlp(x, y, seed, policy):
    """The archived experiment duplicated the majority class by mistake."""
    if policy not in {"archived", "minority"}:
        raise ValueError("Choose archived or minority")
    counts = np.bincount(y, minlength=2)
    if counts.min() == 0:
        raise ValueError("MLP training requires two classes")
    if counts[0] == counts[1]:
        return x, y
    label = np.argmax(counts) if policy == "archived" else np.argmin(counts)
    rng = np.random.default_rng(seed)
    extra = rng.choice(
        np.flatnonzero(y == label), size=abs(counts[0] - counts[1]), replace=True
    )
    indices = np.concatenate([np.arange(len(y)), extra])
    indices = indices[rng.permutation(len(indices))]
    return x[indices], y[indices]


def train_mlp(x, y, seed, policy):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    x, y = resample_mlp(np.asarray(x, np.float32), y, seed, policy)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    learning_rate_init=5e-4,
                    max_iter=500,
                    early_stopping=True,
                    n_iter_no_change=30,
                    validation_fraction=0.15,
                    random_state=seed,
                ),
            ),
        ]
    )
    return model.fit(x, y)


def train(csv, faces, out, policy):
    import lightgbm as lgb
    import tensorflow as tf
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from tensorflow import keras
    from tensorflow.keras import layers

    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    df_all = load_frames(csv)
    df_feat_all = temporal_features(df_all)
    y_all = df_all.binary_label.to_numpy()
    with np.load(faces, allow_pickle=False) as archive:
        images = archive["faces"]
        if (
            images.shape != (df_all.attrs["source_rows"], 96, 96)
            or images.dtype != np.uint8
        ):
            raise ValueError(
                "Expected one 96 by 96 uint8 face crop for each original CSV row"
            )
        eyes = images[df_all.frame_index.to_numpy(), EYE_ROWS[0] : EYE_ROWS[1], :, None]
        del images

    SEQ_COLS = ["ear", "mar", "head_tilt"]
    EPS = 1e-6

    def logit(p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5)
        return np.log(p / (1 - p))

    def fit_logreg(idx):
        m = Pipeline(
            [
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        )
        m.fit(df_feat_all.iloc[idx][FEATURES].fillna(0).values, y_all[idx])
        return m

    def fit_lgbm(idx_fit, idx_cal, seed):
        Xf = df_feat_all.iloc[idx_fit][FEATURES].fillna(0).values
        Xc = df_feat_all.iloc[idx_cal][FEATURES].fillna(0).values
        m = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
        )
        m.fit(
            Xf,
            y_all[idx_fit],
            eval_set=[(Xc, y_all[idx_cal])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        return m

    def predict_tab(m, idx):
        return m.predict_proba(df_feat_all.iloc[idx][FEATURES].fillna(0).values)[:, 1]

    def seq_stats(idx):
        d = df_all.iloc[idx]
        v = d[SEQ_COLS].astype(float)
        return v.mean().values, v.std().values + EPS

    def video_arrays(idx_set, mu, sd):

        sub = df_all.iloc[np.sort(idx_set)]
        out = []
        for _, g in sub.groupby("video_path", sort=False):
            g = g.sort_values("frame_no")
            v = g[SEQ_COLS].astype(float).values
            valid = np.isfinite(v).all(axis=1) & g["ear"].between(0.05, 0.5).values
            x = np.where(np.isfinite(v), (v - mu) / sd, 0.0)
            x[~valid] = 0.0
            X = np.concatenate([x, valid[:, None].astype(float)], axis=1).astype(
                np.float32
            )
            out.append((g.index.values, X, int(g["binary_label"].iloc[0])))
        return out

    def sample_chunks(vids, n, L, rng):
        C = vids[0][1].shape[1]
        X = np.zeros((n, L, C), np.float32)
        Y = np.zeros((n, L, 2), np.float32)
        w = np.array([len(v[1]) for v in vids], float)
        w /= w.sum()
        for k, j in enumerate(rng.choice(len(vids), size=n, p=w)):
            _, Xv, yv = vids[j]
            T = len(Xv)
            if T <= L:
                X[k, :T] = Xv
                Y[k, :T, 0] = yv
                Y[k, :T, 1] = 1.0
            else:
                s = rng.integers(0, T - L + 1)
                X[k] = Xv[s : s + L]
                Y[k, :, 0] = yv
                Y[k, :, 1] = 1.0
        return X, Y

    def masked_bce(y_true, y_pred):
        y = y_true[..., :1]
        m = y_true[..., 1:]
        bce = keras.ops.binary_crossentropy(y, y_pred)
        return keras.ops.sum(bce * m) / (keras.ops.sum(m) + 1e-6)

    def make_tcn(n_ch):
        inp = keras.Input((None, n_ch))
        x = layers.Conv1D(TCN_FILTERS, 1)(inp)
        for d in TCN_DILATIONS:
            h = layers.Conv1D(
                TCN_FILTERS, 3, padding="causal", dilation_rate=d, activation="relu"
            )(x)
            h = layers.SpatialDropout1D(0.2)(h)
            x = layers.Add()([x, layers.Conv1D(TCN_FILTERS, 1)(h)])
        out = layers.Conv1D(1, 1, activation="sigmoid")(x)
        m = keras.Model(inp, out)
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss=masked_bce)
        return m

    def fit_tcn(idx_fit, idx_cal, seed):
        mu, sd = seq_stats(idx_fit)
        v_fit = video_arrays(idx_fit, mu, sd)
        v_cal = video_arrays(idx_cal, mu, sd)
        rng = np.random.default_rng(seed)
        Xc, Yc = sample_chunks(v_cal, 400, TCN_CHUNK, np.random.default_rng(seed + 1))
        m = make_tcn(v_fit[0][1].shape[1])
        best, best_w, bad = np.inf, None, 0
        for ep in range(TCN_MAX_EPOCHS):
            X, Y = sample_chunks(v_fit, TCN_CHUNKS_EP, TCN_CHUNK, rng)
            m.fit(X, Y, batch_size=32, epochs=1, verbose=0)
            vl = float(m.evaluate(Xc, Yc, batch_size=64, verbose=0))
            if vl < best - 1e-4:
                best, best_w, bad = vl, m.get_weights(), 0
            else:
                bad += 1
            if bad >= TCN_PATIENCE:
                break
        m.set_weights(best_w)
        print(f"    TCN: {ep + 1} epoch, best calib loss={best:.4f}")
        return m, (mu, sd)

    def predict_tcn(m, norm, idx):
        mu, sd = norm
        p = np.full(len(df_all), np.nan, np.float32)
        for rows, Xv, _ in video_arrays(idx, mu, sd):
            p[rows] = m.predict(Xv[None], verbose=0)[0, :, 0]
        return p[idx]

    def eye_batch(idx):
        x = eyes[idx].astype(np.float32)
        mu = x.mean(axis=(1, 2, 3), keepdims=True)
        sd = x.std(axis=(1, 2, 3), keepdims=True) + 1e-3
        return (x - mu) / sd

    def make_eye_cnn():
        h, w = eyes.shape[1], eyes.shape[2]
        inp = keras.Input((h, w, 1))
        x = inp
        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomTranslation(0.08, 0.05)(x)
        x = layers.RandomZoom(0.1)(x)
        for f in [32, 64, 128]:
            x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.4)(x)
        out = layers.Dense(1, activation="sigmoid")(x)
        m = keras.Model(inp, out)
        m.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss="binary_crossentropy",
            metrics=[keras.metrics.AUC(name="auc")],
        )
        return m

    def balanced_sample(idx, n, rng):
        y = y_all[idx]
        out = []
        for c in [0, 1]:
            ic = idx[y == c]
            out.append(rng.choice(ic, size=min(n // 2, len(ic)), replace=False))
        return np.sort(np.concatenate(out))

    def fit_eye(idx_fit, idx_cal, seed):
        rng = np.random.default_rng(seed)
        tr = balanced_sample(idx_fit, EYE_MAX_TRAIN, rng)
        ca = balanced_sample(idx_cal, EYE_MAX_CALIB, rng)
        m = make_eye_cnn()
        es = keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=2, restore_best_weights=True
        )
        h = m.fit(
            eye_batch(tr),
            y_all[tr],
            validation_data=(eye_batch(ca), y_all[ca]),
            epochs=EYE_EPOCHS,
            batch_size=EYE_BATCH,
            callbacks=[es],
            verbose=0,
        )
        print(
            f"    EyeCNN: best calib AUC={max(h.history['val_auc']):.4f} | train AUC={max(h.history['auc']):.4f}"
        )
        return m

    def predict_eye(m, idx, bs=8192):
        out = np.zeros(len(idx), np.float32)
        for s in range(0, len(idx), bs):
            out[s : s + bs] = m.predict(
                eye_batch(idx[s : s + bs]), batch_size=512, verbose=0
            ).reshape(-1)
        return out

    def fit_stacker(P_cal, y_cal):
        Z = np.column_stack([logit(p) for p in P_cal])
        return LogisticRegression(max_iter=1000).fit(Z, y_cal)

    def apply_stacker(st, P):
        return st.predict_proba(np.column_stack([logit(p) for p in P]))[:, 1]

    roles = assignments()
    plausible = valid(df_all)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("fold*_preds.npz")):
        raise FileExistsError(
            "Choose an empty run directory to avoid mixing predictions"
        )
    for k in range(5):
        print("Training fold", k, flush=True)
        role = df_all.participant.map(roles[f"fold{k}"]).to_numpy()
        fit = np.flatnonzero((role == "fit") & plausible)
        cal = np.flatnonzero((role == "calibration") & plausible)
        test = np.flatnonzero(role == "test")
        predictions = {"Rule-PERCLOS": df_feat_all.perclos_true.to_numpy()[test]}
        calibration = {}
        for name, model in [
            ("LogReg", fit_logreg(fit)),
            ("LightGBM", fit_lgbm(fit, cal, SEED + k)),
        ]:
            predictions[name] = predict_tab(model, test)
            calibration[name] = predict_tab(model, cal)
        mlp = train_mlp(
            df_feat_all.iloc[fit][FEATURES].to_numpy(), y_all[fit], SEED + k, policy
        )
        predictions["MLP"] = predict_tab(mlp, test)
        net, norm = fit_tcn(fit, cal, SEED + k)
        predictions["TCN"] = predict_tcn(net, norm, test)
        calibration["TCN"] = predict_tcn(net, norm, cal)
        del net
        keras.backend.clear_session()
        gc.collect()
        net = fit_eye(fit, cal, SEED + k)
        predictions["EyeCNN"] = predict_eye(net, test)
        calibration["EyeCNN"] = predict_eye(net, cal)
        del net
        keras.backend.clear_session()
        gc.collect()
        for name, inputs in [
            ("Hybrid-Calib", ["LogReg", "EyeCNN"]),
            ("Hybrid-Calib-All", ["LogReg", "LightGBM", "TCN", "EyeCNN"]),
        ]:
            stack = fit_stacker([calibration[c] for c in inputs], y_all[cal])
            predictions[name] = apply_stacker(stack, [predictions[c] for c in inputs])
            print(name, stack.coef_[0])
        np.savez_compressed(
            out / f"fold{k}_preds.npz",
            te=test,
            **{n: np.asarray(s, np.float32) for n, s in predictions.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--faces", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument(
        "--sampling",
        choices=["archived", "minority"],
        required=True,
        help="Use archived to reproduce the archived sampling error or minority for a new experiment",
    )
    args = p.parse_args()
    train(args.csv, args.faces, args.out / args.sampling, args.sampling)
