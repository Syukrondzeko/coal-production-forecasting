import copy, os, time
import numpy as np
import torch
from torch import nn
from . import config as C

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))   # r1 runs used 4 threads


class LSTMNet(nn.Module):
    def __init__(self, hidden, layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


def decode(p):
    """continuous position -> concrete hyperparameters"""
    return dict(hidden=int(round(p["hidden"])), layers=int(round(p["layers"])),
                dropout=round(float(p["dropout"]), 3), lr=float(10 ** p["log_lr"]))


def train(hp, D, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = LSTMNet(hp["hidden"], hp["layers"], hp["dropout"])
    opt = torch.optim.Adam(m.parameters(), lr=hp["lr"])
    lossf = nn.MSELoss()
    Xf, yf = torch.from_numpy(D["Xfit"]), torch.from_numpy(D["yfit"])
    Xv, yv = torch.from_numpy(D["Xval"]), torch.from_numpy(D["yval"])
    g = torch.Generator().manual_seed(seed)
    best, best_state, wait, ep = np.inf, None, 0, 0
    for ep in range(1, C.MAX_EPOCHS + 1):
        m.train()
        perm = torch.randperm(len(Xf), generator=g)
        for i in range(0, len(Xf), C.BATCH):
            idx = perm[i:i + C.BATCH]
            opt.zero_grad(); l = lossf(m(Xf[idx]), yf[idx]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = lossf(m(Xv), yv).item()
        if vl < best - 1e-7:
            best, best_state, wait = vl, copy.deepcopy(m.state_dict()), 0
        else:
            wait += 1
            if wait >= C.PATIENCE:
                break
    if best_state is not None:                     # None only if every epoch diverged (non-finite loss)
        m.load_state_dict(best_state)
    m.eval()
    return m, ep


def predict(m, X):
    with torch.no_grad():
        return m(torch.from_numpy(X)).numpy()


def inv(D, s):
    return D["scaler"].inverse_transform(np.asarray(s, dtype="float64").reshape(-1, 1)).ravel()


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def mape(a, b): return float(np.mean(np.abs((a - b) / a)) * 100)


def fitness(hp, D, seed):
    """validation RMSE in thousand short tons (the quantity every optimizer minimises)"""
    m, ep = train(hp, D, seed)
    b = D["bval"]
    f = rmse(b + inv(D, D["yval"]), b + inv(D, predict(m, D["Xval"])))
    return (f if np.isfinite(f) else 1e9), ep      # a diverged training counts as a very poor candidate


def evaluate(m, D):
    out = {}
    for k in ("tr", "te"):
        b = D["b" + k]
        yt, yp = b + inv(D, D["y" + k]), b + inv(D, predict(m, D["X" + k]))
        out[k] = dict(rmse=rmse(yt, yp), mape=mape(yt, yp), y=yt, yhat=yp)
    return out


def forecast(m, D, seq_len, steps):
    """recursive multi-step forecast from the last observed window"""
    hist = list(D["scaled"][-seq_len:])
    preds = []
    for _ in range(steps):
        x = np.array(hist[-seq_len:], dtype="float32")[None, :, None]
        p = float(predict(m, x)[0]); preds.append(p); hist.append(p)
    out = inv(D, preds)
    if D["target"] == "diff":                      # cumulate predicted changes from the last observed level
        out = D["levels"][-1] + np.cumsum(out)
    return out
