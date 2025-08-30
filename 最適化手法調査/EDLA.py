# EDLA.py  (Error Diffusion Learning Algorithm ― Kaneko/Fujita 型)
import numpy as np
import pandas as pd
import time

# numerically-stable sigmoid
sigmoid = lambda x: np.exp(np.minimum(x, 0)) / (1 + np.exp(-np.abs(x)))


class EDLA:
    """
    Error Diffusion Learning Algorithm (EDLA)
    -----------------------------------------
    Multi-layer network whose synapses have fixed excitatory (+) / inhibitory (–) signs.
    Only the positive magnitude part (W_mag) is learned.
    Pass a list like [n_input, n_hid1, n_hid2, ..., n_output] when instantiating.
    """

    # ------------------------------------------------------------------
    # initialisation
    # ------------------------------------------------------------------
    def __init__(self, model_structure, seed: int = 42):
        np.random.seed(seed)

        self.model_structure = model_structure
        self.L = len(model_structure) - 1            # number of weight layers

        # -------- fixed sign masks --------
        self.sign_layers = []
        self.sign_layers.append(np.ones(model_structure[0], dtype=int))  # input: all +

        # hidden layers: first half +, second half –
        for n in model_structure[1:-1]:
            half = n // 2
            sign = np.array([+1] * half + [-1] * (n - half), dtype=int)
            self.sign_layers.append(sign)

        self.sign_layers.append(np.ones(model_structure[-1], dtype=int))  # output: all +

        # -------- learnable positive magnitudes --------
        self.W_mag = [np.random.rand(model_structure[i + 1], model_structure[i])
                      for i in range(self.L)]

        self.history = []        # error trace for plotting

    # ------------------------------------------------------------------
    # forward-propagation
    # ------------------------------------------------------------------
    def forward(self, x):
        """Return activations of all layers for a single sample *x*."""
        a = np.asarray(x, dtype=float)
        activations = [a]
        for l in range(self.L):
            sign_prev = self.sign_layers[l]
            sign_curr = self.sign_layers[l + 1]

            # effective weight matrix with fixed signs
            w_eff = sign_curr[:, None] * self.W_mag[l]
            a = sigmoid(w_eff @ (sign_prev * a))
            activations.append(a)
        return activations          # last element is network output

    # ------------------------------------------------------------------
    # training (Error Diffusion rule)
    # ------------------------------------------------------------------
    def train(self, X_data, Y_data, learning_rate=0.05,
              epochs=5_000, time_limit=None):
        X_data = pd.DataFrame(X_data)
        n_samples = len(X_data)
        tmp_hist = []

        start_train_time = time.time()
        for step in range(epochs):
            if time_limit and time.time() - start_train_time >= time_limit:
                return f"time out {step} Epoch", step

            i = step % n_samples
            x = np.array(X_data.loc[i])
            t = Y_data[i]

            activ = self.forward(x)
            o = activ[-1].squeeze()
            e = float(t - o)                    # continuous global error

            # record error every 100 steps
            if step % 100 == 0:
                tmp_hist.append(e)
                if len(tmp_hist) == 100:
                    self.history.append(sum(tmp_hist) / 100)
                    tmp_hist = []

            # ---- update each layer (same *e* diffused) ----
            for l in reversed(range(self.L)):
                a_post = activ[l + 1]
                a_prev = activ[l] if l > 0 else x
                sign_prev = self.sign_layers[l]

                g_post = a_post * (1 - a_post)                      # σ′(u)

                # ∆W_mag  (shape: n_post × n_pre)
                delta_W = (learning_rate * e * g_post)[:, None] * (sign_prev * a_prev)

                self.W_mag[l] += delta_W
                # keep magnitudes non-negative (they represent |w|)
                self.W_mag[l] = np.maximum(self.W_mag[l], 0.0)

        return f"completed {epochs} Epochs", epochs

    # ------------------------------------------------------------------
    # inference helpers
    # ------------------------------------------------------------------
    def predict(self, X_data):
        preds = []
        for i in range(len(X_data)):
            x = np.array(X_data.loc[i])
            preds.append(self.forward(x)[-1].squeeze())
        return np.array(preds)
