import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from . import config as C


def load_series(start=C.START, end=C.END):
    df = pd.read_csv(C.DATA_FULL, parse_dates=["Date"])
    return df[(df.Date >= start) & (df.Date <= end)].reset_index(drop=True)


def windows(values, seq_len):
    X = np.stack([values[i - seq_len:i] for i in range(seq_len, len(values))])
    y = values[seq_len:]
    return X[..., None].astype("float32"), y.astype("float32")


def prepare(seq_len, df=None, target=None):
    """Chronological split. Test targets are the last 10% of months; their input windows may reach back.
    target='level': model the scaled level. target='diff': model the scaled month-to-month change;
    predictions are turned back into levels with base = previous month's actual value.

    PROTOCOL r2: the validation targets are the same calendar months for every sequence length (the last
    VAL_FRAC of the training months), and the scaler is fitted on the fitting months alone (before them).
    PROTOCOL r1: validation = last VAL_FRAC of the training windows; scaler fitted on all training months."""
    target = target or C.TARGET
    df = load_series() if df is None else df
    v = df.Production.to_numpy(dtype="float64")
    n_test = int(round(len(v) * C.TEST_FRAC))
    n_train = len(v) - n_test
    r2 = C.PROTOCOL != "r1"
    val_start = n_train - int(round(n_train * C.VAL_FRAC)) if r2 else None
    scale_end = val_start if r2 else n_train                 # months used to fit the scaler
    if target == "level":
        scaler = MinMaxScaler().fit(v[:scale_end, None])
        z = scaler.transform(v[:, None]).ravel()
        tgt_idx = np.arange(seq_len, len(v))
        base = np.zeros(len(v))
    else:
        d = np.diff(v)                                       # d[t-1] = v[t] - v[t-1]
        scaler = MinMaxScaler().fit(d[:scale_end - 1, None])  # changes whose target month is before scale_end
        z = np.concatenate([[np.nan], scaler.transform(d[:, None]).ravel()])  # z[t] = scaled change into month t
        tgt_idx = np.arange(seq_len + 1, len(v))
        base = np.concatenate([[np.nan], v[:-1]])            # previous month's level
    X = np.stack([z[i - seq_len:i] for i in tgt_idx])[..., None].astype("float32")
    y = z[tgt_idx].astype("float32"); b = base[tgt_idx]
    tr = tgt_idx < n_train
    Xtr, ytr, btr, Xte, yte, bte = X[tr], y[tr], b[tr], X[~tr], y[~tr], b[~tr]
    if r2:
        n_val = int(np.sum(tgt_idx[tr] >= val_start))
    else:
        n_val = int(round(len(Xtr) * C.VAL_FRAC))
    return dict(df=df, scaler=scaler, n_train=n_train, n_test=n_test, scaled=z, target=target, levels=v,
                val_start=val_start, n_val=n_val,
                Xfit=Xtr[:-n_val], yfit=ytr[:-n_val], Xval=Xtr[-n_val:], yval=ytr[-n_val:], bval=btr[-n_val:],
                Xtr=Xtr, ytr=ytr, btr=btr, Xte=Xte, yte=yte, bte=bte,
                dates_tr=df.Date.to_numpy()[tgt_idx[tr]], dates_te=df.Date.to_numpy()[tgt_idx[~tr]])
