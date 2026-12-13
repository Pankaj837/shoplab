"""A small neural network (PyTorch) with the same fit / predict_proba shape as scikit-learn models.

Course topic: Artificial Neural Networks (M36, G13). Written by hand so every part is visible:
layers, loss, optimiser, early stopping on a held-out slice.
"""
import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn


class TorchMLP(BaseEstimator, ClassifierMixin):
    def __init__(self, hidden=(64, 32), dropout=0.2, lr=2e-3, weight_decay=1e-4, epochs=80,
                 batch_size=256, patience=8, pos_weight=None, seed=0):
        self.hidden, self.dropout, self.lr, self.weight_decay = hidden, dropout, lr, weight_decay
        self.epochs, self.batch_size, self.patience = epochs, batch_size, patience
        self.pos_weight, self.seed = pos_weight, seed

    def _device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build(self, n_in):
        layers, last = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(self.dropout)]
            last = h
        layers.append(nn.Linear(last, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X, y = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)
        order = rng.permutation(len(X))
        n_hold = max(1, int(0.15 * len(X)))
        hold, fit_idx = order[:n_hold], order[n_hold:]
        dev = self._device()
        Xf, yf = torch.tensor(X[fit_idx], device=dev), torch.tensor(y[fit_idx], device=dev)
        Xh, yh = torch.tensor(X[hold], device=dev), torch.tensor(y[hold], device=dev)
        self.classes_ = np.array([0, 1])
        self.net_ = self._build(X.shape[1]).to(dev)
        pw = self.pos_weight
        if pw is None:                       # balance the classes
            pos = max(1.0, float(y[fit_idx].sum()))
            pw = (len(fit_idx) - pos) / pos
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best, best_state, bad = np.inf, None, 0
        self.history_ = []
        for _ in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(Xf), device=dev)
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net_(Xf[idx]).squeeze(1), yf[idx])
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                hold_loss = loss_fn(self.net_(Xh).squeeze(1), yh).item()
            self.history_.append(hold_loss)
            if hold_loss < best - 1e-4:
                best, bad = hold_loss, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        dev = self._device()
        self.net_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net_(torch.tensor(np.asarray(X, dtype=np.float32), device=dev))).squeeze(1)
        p = p.cpu().numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
