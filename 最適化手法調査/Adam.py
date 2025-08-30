# EDLA × CartPole-v1
# Adamで“バッチ平均→1回更新”。grad clip対応。エピソード時間軸で10-ep平均を描画。
import time
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import EDLA  # 同ディレクトリの NumPy版 EDLA.py を使用

# ───────── util ─────────
def scale(obs):
    x, x_d, th, th_d = obs
    return np.array([x/4.8, x_d/4., th/0.418, th_d/4.], np.float32)

def disc(rs, gamma=0.99):
    R = 0.0; out=[]
    for r in rs[::-1]:
        R = r + gamma * R
        out.append(R)
    return out[::-1]

# ───────── 参考: 純EDLA 1サンプル更新 ─────────
def edla_update_one(net: EDLA.EDLA, activ, e_scalar: float, lr: float):
    for l in reversed(range(net.L)):
        a_post = activ[l + 1]
        a_prev = activ[l]
        sign_prev = net.sign_layers[l]
        g_post = a_post * (1.0 - a_post)
        dW = (lr * e_scalar * g_post)[:, None] * (sign_prev * a_prev)[None, :]
        net.W_mag[l] += dW
        net.W_mag[l] = np.maximum(net.W_mag[l], 0.0)

# ───────── Adam（バッチ平均）─────────
def adam_init(net):
    return {"m": [np.zeros_like(W) for W in net.W_mag],
            "v": [np.zeros_like(W) for W in net.W_mag],
            "t": 0}

def adam_step_batch(net, G, state, lr, beta1=0.9, beta2=0.999, eps=1e-8, grad_clip=0.5):
    state["t"] += 1
    t = state["t"]
    for l in range(net.L):
        g = G[l]
        if grad_clip is not None:
            np.clip(g, -grad_clip, grad_clip, out=g)
        m = state["m"][l] = beta1 * state["m"][l] + (1.0 - beta1) * g
        v = state["v"][l] = beta2 * state["v"][l] + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        net.W_mag[l] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        net.W_mag[l] = np.maximum(net.W_mag[l], 0.0)

# ───────── 勾配蓄積（平均）─────────
def accum_grads(net: EDLA.EDLA, samples):
    # samples: list[(activ, e_scalar)]
    G = [np.zeros_like(W) for W in net.W_mag]
    for activ, e_scalar in samples:
        for l in reversed(range(net.L)):
            a_post = activ[l + 1]
            a_prev = activ[l]
            sign_prev = net.sign_layers[l]
            g_post = a_post * (1.0 - a_post)
            grad = -(e_scalar * g_post)[:, None] * (sign_prev * a_prev)[None, :]
            G[l] += grad
    n = max(len(samples), 1)
    for l in range(net.L): G[l] /= n
    return G

# ───────── 1シード学習 ─────────
def train_one_seed_time_adam(
    seed: int,
    time_limit_sec: float,
    env_id: str = "CartPole-v1",
    hid: int = 256,
    lr_actor: float = 3e-4,
    lr_critic: float = 7e-4,
    batch_ep: int = 10,
    gamma: float = 0.99,
    ret_scale: float = 500.0,
    beta1: float = 0.9,
    beta2: float = 0.999,
    grad_clip: float | None = 0.5,
    eps: float = 1e-8,
    entropy_coef: float = 0.0,
):
    np.random.seed(seed)
    env = gym.make(env_id)
    env.reset(seed=seed)
    obs_n = env.observation_space.shape[0]

    actor  = EDLA.EDLA([obs_n, hid, 1], seed=seed)
    critic = EDLA.EDLA([obs_n, hid, 1], seed=seed)
    opt_a, opt_c = adam_init(actor), adam_init(critic)

    buf, lens = [], []
    ten_means, ten_times, ep_times = [], [], []
    t0 = time.time()

    while True:
        # rollout 1 ep（初期状態を固定）
        _, _ = env.reset(seed=seed)
        env.unwrapped.state = np.array([0.0, 0.0, 0.02, 0.0])
        s = scale(env.unwrapped.state)

        S, A, R, P = [], [], [], []
        done = False
        while not done:
            p = float(actor.forward(s)[-1][0])   # π(a=1|s)
            a = 1 if np.random.rand() < p else 0
            s2, r, term, trunc, _ = env.step(a)
            done = term or trunc
            S.append(s); A.append(a); R.append(r); P.append(p)
            s = scale(s2)

        buf.append((S, A, R, P))
        lens.append(len(R))
        elapsed = time.time() - t0
        ep_times.append(elapsed)

        if len(buf) == batch_ep:
            # 1) 目標とadv
            traj, adv_list = [], []
            for S, A, R, P in buf:
                Gs = disc(R, gamma)
                for s, a, G, p in zip(S, A, Gs, P):
                    Gn = min(G / ret_scale, 1.0)
                    v = float(critic.forward(s)[-1][0])
                    traj.append((s, a, p, Gn, v))
                    adv_list.append(Gn - v)
            adv = np.array(adv_list, np.float32)
            mu, sd = float(adv.mean()), float(adv.std() + 1e-8)

            # 2) 勾配サンプル
            samples_c, samples_a = [], []
            for (s, a, p, Gn, v), ad in zip(traj, adv_list):
                adv_z = (ad - mu) / sd
                e_c = Gn - v
                samples_c.append((critic.forward(s), e_c))

                e_a = (a - p) * adv_z
                if entropy_coef > 0.0:
                    e_a += entropy_coef * (0.5 - p)
                samples_a.append((actor.forward(s), e_a))

            # 3) バッチ平均勾配
            Gc = accum_grads(critic, samples_c)
            Ga = accum_grads(actor,  samples_a)

            # 4) 1回のAdam更新
            adam_step_batch(critic, Gc, opt_c, lr_critic, beta1, beta2, eps, grad_clip)
            adam_step_batch(actor,  Ga, opt_a, lr_actor,  beta1, beta2, eps, grad_clip)

            buf.clear()

        if len(lens) % 10 == 0:
            ten_means.append(float(np.mean(lens[-10:])))
            ten_times.append(elapsed)

        if elapsed >= time_limit_sec:
            break

    env.close()
    return {
        "seed": seed,
        "ten_ep_means": np.array(ten_means, np.float32),
        "ten_ep_times": np.array(ten_times, np.float32),
        "ep_end_times": np.array(ep_times, np.float32),
    }

# ───────── 複数シード実行＋描画 ─────────
def run_time_axis_adam(
    seeds=(0,1,2,3,4,5,6,7,8,9),
    time_limit_sec: float = 60.0,
    hid: int = 256,
    lr_actor: float = 3e-4,
    lr_critic: float = 7e-4,
    batch_ep: int = 10,
    beta1: float = 0.9,
    beta2: float = 0.999,
    grad_clip: float | None = 0.5,
    entropy_coef: float = 0.0,
    save_path: str = "adam_batch_time.png",
):
    results = {}
    for sd in seeds:
        results[sd] = train_one_seed_time_adam(
            seed=sd, time_limit_sec=time_limit_sec,
            hid=hid, lr_actor=lr_actor, lr_critic=lr_critic,
            batch_ep=batch_ep, beta1=beta1, beta2=beta2,
            grad_clip=grad_clip, entropy_coef=entropy_coef,
        )

    plt.figure()
    for sd, res in results.items():
        plt.plot(res["ten_ep_times"], res["ten_ep_means"], label=f"seed_{sd}")
    plt.xlabel("Elapsed time [s]"); plt.ylabel("10-episode mean return")
    plt.title("EDLA Learning (ADAM, batch)")
    plt.legend(); plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()
    return results

if __name__ == "__main__":
    run_time_axis_adam()
