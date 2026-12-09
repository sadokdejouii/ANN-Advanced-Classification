"""RL-based architecture search (optional extension of the brief, notebook 12_RL_NAS).

Three pieces:

1. TorchMLP - a small PyTorch network wrapped as a scikit-learn classifier, because scikit-learn's
   MLPClassifier has no dropout and we want the agent to choose depth (1-4 hidden layers) AND dropout.
   Same preprocessing and stopping rule as the Part 1 ANN (make_ann): inputs scaled to [-1, 1] inside a
   Pipeline, Adam, batch 32, early stopping on 15% of the training fold.

2. ReinforceController - the RL agent (REINFORCE, Williams 1992, as in Zoph & Le 2017 NAS but without
   an RNN): one softmax policy per architectural decision. One episode = the agent picks one value per
   decision (the actions), the network is trained and scored with TUNE_CV F1 (the reward), and the
   policy is moved towards choices that scored above the running baseline.
       state   : the current policy (no environment state: every episode starts from the same empty net)
       actions : n_layers, units, activation, dropout, weight decay, learning rate (6 categorical choices)
       reward  : mean F1 of the 5 tuning folds (TUNE_CV), the same score every Part 1 method maximised

3. search() - runs the agent (or random search, the baseline it must beat) for a budget of
   distinct configurations, with a cache so a configuration sampled twice is never trained twice.
"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from .config import SEED, TUNE_CV, TUNE_SCORING

# ----------------------------------------------------------------------------- search space
# 4 x 4 x 3 x 3 x 4 x 3 = 1728 architectures. Deeper (up to 4 layers) and with dropout, the two
# directions of the brief that the Part 1 space (1-2 layers, no dropout) did not cover.
SPACE = {
    "n_layers":     [1, 2, 3, 4],
    "units":        [16, 32, 64, 128],
    "activation":   ["relu", "tanh", "sigmoid"],
    "dropout":      [0.0, 0.2, 0.4],
    "weight_decay": [0.0, 1e-4, 1e-3, 1e-2],
    "lr":           [1e-3, 3e-3, 1e-2],
}
SPACE_SIZE = int(np.prod([len(v) for v in SPACE.values()]))

_ACT = {"relu": torch.nn.ReLU, "tanh": torch.nn.Tanh, "sigmoid": torch.nn.Sigmoid}


# ----------------------------------------------------------------------------- the network
class TorchMLP(ClassifierMixin, BaseEstimator):   # mixin first: sklearn reads the classifier tag from it
    """Feed-forward network: n_layers x [Linear(units) -> activation -> Dropout] -> Linear(1).

    Trained with Adam (weight_decay = L2 penalty) on binary cross-entropy, mini-batches of 32,
    early stopping on a stratified 15% validation split (patience 15, best weights restored).
    Deterministic for a given random_state (one CPU thread, fixed torch seed).
    """

    def __init__(self, n_layers=1, units=32, activation="relu", dropout=0.0, weight_decay=0.0, lr=1e-3,
                 batch_size=32, max_epochs=300, patience=15, validation_fraction=0.15, random_state=SEED):
        self.n_layers = n_layers
        self.units = units
        self.activation = activation
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def _build(self, n_in):
        layers, width = [], n_in
        for _ in range(self.n_layers):
            layers += [torch.nn.Linear(width, self.units), _ACT[self.activation]()]
            if self.dropout > 0:
                layers.append(torch.nn.Dropout(self.dropout))
            width = self.units
        layers.append(torch.nn.Linear(width, 1))       # one logit; sigmoid is inside the loss
        return torch.nn.Sequential(*layers)

    def fit(self, X, y):
        torch.set_num_threads(1)                       # reproducible, and lets joblib run folds in parallel
        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=self.validation_fraction,
                                                    stratify=y, random_state=self.random_state)
        X_tr, y_tr = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
        X_val, y_val = torch.from_numpy(X_val), torch.from_numpy(y_val)

        self.net_ = self._build(X.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        gen = torch.Generator().manual_seed(self.random_state)
        best, best_state, wait = np.inf, None, 0
        for epoch in range(self.max_epochs):
            self.net_.train()                          # dropout active
            for idx in torch.randperm(len(X_tr), generator=gen).split(self.batch_size):
                opt.zero_grad()
                loss_fn(self.net_(X_tr[idx]).squeeze(1), y_tr[idx]).backward()
                opt.step()
            self.net_.eval()                           # dropout off for validation
            with torch.no_grad():
                val = loss_fn(self.net_(X_val).squeeze(1), y_val).item()
            if val < best - 1e-5:
                best, wait = val, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.n_epochs_ = epoch + 1
        return self

    def predict_proba(self, X):
        self.net_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net_(torch.from_numpy(np.asarray(X, dtype=np.float32))).squeeze(1)).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_torch_ann(**params):
    """Same preprocessing as the Part 1 ANN: [-1, 1] scaling fitted inside the Pipeline (no leakage)."""
    return Pipeline([("scale", MinMaxScaler(feature_range=(-1, 1))), ("mlp", TorchMLP(**params))])


# ----------------------------------------------------------------------------- reward + cache
class Evaluator:
    """Reward function with a cache: TUNE_CV F1 of a configuration, computed once per configuration."""

    def __init__(self, X, y, n_jobs=5, cache=None):
        self.X, self.y, self.n_jobs = X, y, n_jobs
        self.cache = {} if cache is None else dict(cache)     # key -> (score, seconds)

    @staticmethod
    def key(cfg):
        return tuple(cfg[k] for k in SPACE)

    def __call__(self, cfg):
        k = self.key(cfg)
        if k not in self.cache:
            t = time.time()
            s = cross_val_score(make_torch_ann(**cfg), self.X, self.y, cv=TUNE_CV, scoring=TUNE_SCORING,
                                n_jobs=self.n_jobs).mean()
            self.cache[k] = (float(s), time.time() - t)
        return self.cache[k]

    def to_frame(self):
        rows = [{**dict(zip(SPACE, k)), "score": s, "time": t} for k, (s, t) in self.cache.items()]
        return pd.DataFrame(rows)

    @classmethod
    def from_frame(cls, df, X, y, n_jobs=5):
        cache = {}
        for r in df.itertuples(index=False):
            cfg = {k: getattr(r, k) for k in SPACE}
            cfg["n_layers"], cfg["units"] = int(cfg["n_layers"]), int(cfg["units"])
            cfg["dropout"], cfg["weight_decay"], cfg["lr"] = (float(cfg["dropout"]), float(cfg["weight_decay"]),
                                                              float(cfg["lr"]))
            cache[cls.key(cfg)] = (r.score, r.time)
        return cls(X, y, n_jobs, cache)


# ----------------------------------------------------------------------------- the agent
class ReinforceController:
    """REINFORCE with a moving-average baseline; one independent softmax per decision.

    Update after each episode, for every decision d with chosen index a:
        logits_d += lr * A * (onehot(a) - softmax(logits_d))      (gradient of log pi(a))
    with advantage A = (reward - baseline) / scale. The baseline is an exponential moving average
    of past rewards (it reduces the variance of the update); scale is the standard deviation of the
    rewards seen so far, so the step size does not depend on how close the F1 scores are.
    """

    def __init__(self, lr=0.3, baseline_decay=0.8, seed=SEED):
        self.lr, self.decay = lr, baseline_decay
        self.rng = np.random.default_rng(seed)
        self.logits = {k: np.zeros(len(v)) for k, v in SPACE.items()}   # uniform policy at the start
        self.baseline, self.rewards = None, []

    def probs(self):
        out = {}
        for k, z in self.logits.items():
            e = np.exp(z - z.max())
            out[k] = e / e.sum()
        return out

    def sample(self):
        p = self.probs()
        idx = {k: int(self.rng.choice(len(SPACE[k]), p=p[k])) for k in SPACE}
        return {k: SPACE[k][i] for k, i in idx.items()}, idx

    def update(self, idx, reward):
        self.rewards.append(reward)
        if self.baseline is None:                      # first episode: nothing to compare with
            self.baseline = reward
            return 0.0
        scale = max(np.std(self.rewards), 1e-2)
        adv = (reward - self.baseline) / scale
        p = self.probs()
        for k, a in idx.items():
            g = -p[k]
            g[a] += 1.0
            self.logits[k] += self.lr * adv * g
        self.baseline = self.decay * self.baseline + (1 - self.decay) * reward
        return adv


def random_config(rng):
    return {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}


def search(method, evaluate, budget, seed, max_episodes=400, lr=0.3):
    """Run 'reinforce' or 'random' until `budget` distinct configurations have been trained.

    A configuration sampled again is not retrained (cached reward) but still counts as an episode
    for the agent, so the agent is not penalised for converging. Returns (trials, controller).
    trials: one row per NEW configuration, in order, with its score and the policy entropy at that time.
    """
    rng = np.random.default_rng(seed)
    agent = ReinforceController(lr=lr, seed=seed) if method == "reinforce" else None
    seen, rows, episode = set(), [], 0
    while len(seen) < budget and episode < max_episodes:
        episode += 1
        if agent is not None:
            cfg, idx = agent.sample()
        else:
            cfg = random_config(rng)
        score, seconds = evaluate(cfg)
        k = Evaluator.key(cfg)
        new = k not in seen
        seen.add(k)
        if agent is not None:
            agent.update(idx, score)
        if new:
            ent = (sum(-(p * np.log(p)).sum() for p in agent.probs().values()) if agent is not None
                   else sum(np.log(len(v)) for v in SPACE.values()))
            rows.append({**cfg, "score": score, "time": seconds, "episode": episode, "policy_entropy": ent})
    trials = pd.DataFrame(rows)
    trials["trial"] = np.arange(1, len(trials) + 1)
    trials["best_so_far"] = trials["score"].cummax()
    trials["method"], trials["seed"] = method, seed
    return trials, agent
