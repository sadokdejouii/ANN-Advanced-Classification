"""A NumPy copy of MATLAB's `patternnet` (Neural Network Pattern Recognition Tool, R2017b defaults).

The paper (Rahman et al., 2021) built its ANN with this tool. To reproduce it as faithfully as
possible we copy every MATLAB default the paper does not override:

| MATLAB default                         | here                                                    |
|----------------------------------------|---------------------------------------------------------|
| input processing `mapminmax` [-1, 1]   | min-max scaling to [-1, 1], fitted on the data given to fit |
| hidden transfer `tansig`               | tanh (a sigmoid-shaped function; the paper says "sigmoid") |
| output transfer `softmax`, 2 neurons   | softmax over 2 outputs (one-hot targets)                |
| performance `crossentropy`             | mean cross-entropy                                      |
| weight init `initnw` (Nguyen-Widrow)   | Nguyen-Widrow for the hidden layer, U(-1, 1) for softmax |
| training `trainscg`                    | scaled conjugate gradient (Moller, 1993)                |
| `dividerand` 70/15/15                  | random train/val/test division inside fit               |
| `max_fail` = 6, epochs = 1000, min_grad = 1e-6 | early stopping on validation, best weights kept |

It follows the scikit-learn API (fit / predict / predict_proba / score), so it can be used inside
Pipelines and with the shared `cv_evaluate` / `test_evaluate` functions.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class PatternNet(ClassifierMixin, BaseEstimator):   # mixin first so scikit-learn sees a classifier
    """Two-layer feed-forward network: n_inputs -> n_hidden (tansig) -> 2 (softmax), trained with SCG.

    divide: (train, val, test) fractions used *inside* fit, like MATLAB's dividerand. The internal
    "test" part is not used for training or stopping (MATLAB only reports it); the real held-out
    test set must be passed to predict/score separately.
    """

    def __init__(self, n_hidden=15, divide=(0.70, 0.15, 0.15), max_epochs=1000, max_fail=6,
                 min_grad=1e-6, sigma=5e-5, lambda_=5e-7, random_state=None):
        self.n_hidden = n_hidden
        self.divide = divide
        self.max_epochs = max_epochs
        self.max_fail = max_fail
        self.min_grad = min_grad
        self.sigma = sigma
        self.lambda_ = lambda_
        self.random_state = random_state

    # ------------------------------------------------------------------ network maths
    def _unpack(self, w):
        R, S = self.n_in_, self.n_hidden
        i = 0
        W1 = w[i:i + S * R].reshape(S, R); i += S * R
        b1 = w[i:i + S]; i += S
        W2 = w[i:i + 2 * S].reshape(2, S); i += 2 * S
        b2 = w[i:i + 2]
        return W1, b1, W2, b2

    def _forward(self, w, X):
        W1, b1, W2, b2 = self._unpack(w)
        h = np.tanh(X @ W1.T + b1)
        z = h @ W2.T + b2
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return h, e / e.sum(axis=1, keepdims=True)

    def _perf(self, w, X, T):
        _, Y = self._forward(w, X)
        return -np.sum(T * np.log(np.clip(Y, 1e-300, None))) / T.size   # MATLAB normalises by #elements

    def _perf_grad(self, w, X, T):
        W1, b1, W2, b2 = self._unpack(w)
        h, Y = self._forward(w, X)
        perf = -np.sum(T * np.log(np.clip(Y, 1e-300, None))) / T.size
        dz = (Y - T) / T.size                      # softmax + cross-entropy gradient
        gW2, gb2 = dz.T @ h, dz.sum(axis=0)
        dh = (dz @ W2) * (1 - h ** 2)              # tansig derivative
        gW1, gb1 = dh.T @ X, dh.sum(axis=0)
        return perf, np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])

    def _init_weights(self, rng):
        """Nguyen-Widrow (MATLAB initnw) for the tansig layer; rands U(-1,1) for the softmax layer."""
        R, S = self.n_in_, self.n_hidden
        mag = 0.7 * S ** (1.0 / R)
        d = rng.uniform(-1, 1, size=(S, R))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        W1 = mag * d
        b1 = mag * np.linspace(-1, 1, S) * np.sign(W1[:, 0]) if S > 1 else np.zeros(1)
        W1, b1 = 2.0 * W1, 2.0 * b1               # tansig active input range is [-2, 2]
        W2 = rng.uniform(-1, 1, size=(2, S))
        b2 = rng.uniform(-1, 1, size=2)
        return np.concatenate([W1.ravel(), b1, W2.ravel(), b2])

    # ------------------------------------------------------------------ preprocessing
    def _scale(self, X):
        return 2 * (X - self.xmin_) / self.xrange_ - 1

    # ------------------------------------------------------------------ training (trainscg)
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.array([0, 1])
        self.n_in_ = X.shape[1]

        # mapminmax: configured on all inputs given to train (as in MATLAB)
        self.xmin_ = X.min(axis=0)
        self.xrange_ = np.where(X.max(axis=0) - self.xmin_ > 0, X.max(axis=0) - self.xmin_, 1.0)
        Xs = self._scale(X)
        T = np.eye(2)[y]

        # dividerand: random (not stratified) division into train / validation / internal test
        n = len(y)
        idx = rng.permutation(n)
        n_tr = int(round(self.divide[0] * n))
        n_va = int(round(self.divide[1] * n))
        tr, va = idx[:n_tr], idx[n_tr:n_tr + n_va]
        self.train_idx_, self.val_idx_, self.itest_idx_ = tr, va, idx[n_tr + n_va:]
        Xtr, Ttr = Xs[tr], T[tr]
        Xva, Tva = Xs[va], T[va]

        w = self._init_weights(rng)
        N = w.size
        perf, g = self._perf_grad(w, Xtr, Ttr)
        r = -g
        p = r.copy()
        lam, lam_bar = self.lambda_, 0.0
        success = True
        best_w, best_vperf, best_epoch = w.copy(), self._perf(w, Xva, Tva), 0
        fails = 0
        hist = [(0, perf, best_vperf)]
        self.stop_reason_ = "max epochs"

        for epoch in range(1, self.max_epochs + 1):
            if np.linalg.norm(g) < self.min_grad:
                self.stop_reason_ = "min gradient"
                break
            p2 = p @ p
            if success:
                sig = self.sigma / np.sqrt(p2)
                _, g_s = self._perf_grad(w + sig * p, Xtr, Ttr)
                delta = p @ (g_s - g) / sig
            delta += (lam - lam_bar) * p2              # scale the curvature
            if delta <= 0:                              # make the Hessian approximation positive
                lam_bar = 2 * (lam - delta / p2)
                delta = -delta + lam * p2
                lam = lam_bar
            mu = p @ r
            alpha = mu / delta
            w_new = w + alpha * p
            perf_new = self._perf(w_new, Xtr, Ttr)
            Delta = 2 * delta * (perf - perf_new) / mu ** 2   # comparison parameter
            if Delta >= 0:                              # successful step
                w, perf = w_new, perf_new
                _, g = self._perf_grad(w, Xtr, Ttr)
                r_new = -g
                lam_bar, success = 0.0, True
                if epoch % N == 0:
                    p = r_new
                else:
                    beta = (r_new @ r_new - r_new @ r) / mu
                    p = r_new + beta * p
                r = r_new
                if Delta >= 0.75:
                    lam *= 0.25
            else:
                lam_bar, success = lam, False
            if Delta < 0.25:
                lam += delta * (1 - Delta) / p2
            lam = min(lam, 1e100)

            # early stopping on the validation set (MATLAB max_fail)
            vperf = self._perf(w, Xva, Tva)
            hist.append((epoch, perf, vperf))
            if vperf < best_vperf:
                best_w, best_vperf, best_epoch, fails = w.copy(), vperf, epoch, 0
            elif vperf > best_vperf:
                fails += 1
                if fails >= self.max_fail:
                    self.stop_reason_ = "validation stop"
                    break

        self.w_ = best_w                                # MATLAB returns the best-validation network
        self.best_epoch_ = best_epoch
        self.n_epochs_ = hist[-1][0]
        self.history_ = np.array(hist)                  # columns: epoch, train perf, val perf
        return self

    def predict_proba(self, X):
        _, Y = self._forward(self.w_, self._scale(np.asarray(X, dtype=float)))
        return Y

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
