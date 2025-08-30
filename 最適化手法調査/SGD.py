# rl_edla_time_sgd_batch.py
# CartPole-v1 × EDLA。SGDを「逐次」→「バッチ平均→1回更新」に変更。
import time
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import EDLA  # 同ディレクトリの EDLA.py を使用

# ───────── util ─────────
def scale(obs):
    x, x_d, th, th_d = obs
    return np.array([x/4.8, x_d/4., th/0.418, th_d/4.], np.float32)

def disc(rs, gamma=0.99):
    R = 0.0
    out = []
    for r in rs[::-1]:
        R = r + gamma * R
        out.append(R)
    return out[::-1]

# ───────── SGD: 勾配蓄積（平均）と一括step ─────────
def accum_grads_sgd(net: EDLA.EDLA, samples):
    """samples: list[(activations, e_scalar)]"""
    G = [np.zeros_like(W) for W in net.W_mag]
    for activ, e_scalar in samples:
        for l in reversed(range(net.L)):
            a_post = activ[l + 1]
            a_prev = activ[l]
            sign_prev = net.sign_layers[l]
            g_post = a_post * (1.0 - a_post)
            # “負勾配”を蓄積（元SGD実装と同じ定義）
            grad = -(e_scalar * g_post)[:, None] * (sign_prev * a_prev)[None, :]
            G[l] += grad
    n = max(len(samples), 1)
    for l in range(net.L):
        G[l] /= n
    return G

def sgd_step_batch(net: EDLA.EDLA, G, lr: float, grad_clip: float | None = 0.5):
    """平均勾配 G に対して W -= lr * G。非負制約を維持。"""
    for l in range(net.L):
        g = G[l]
        if grad_clip is not None:
            np.clip(g, -grad_clip, grad_clip, out=g)
        net.W_mag[l] -= lr * g
        net.W_mag[l] = np.maximum(net.W_mag[l], 0.0)

# ───────── 1シード学習（時間制限・SGDバッチ）─────────
def train_one_seed_sgd_batch(
    seed: int,
    time_limit_sec: float = 60.0,
    env_id: str = "CartPole-v1",
    hid: int = 256,
    lr_actor: float = 1e-3,
    lr_critic: float = 2e-3,
    batch_ep: int = 10,
    gamma: float = 0.99,
    ret_scale: float = 500.0,
    grad_clip: float | None = 0.5,
    entropy_coef: float = 0.0,
):
    np.random.seed(seed)
    env = gym.make(env_id)
    env.reset(seed=seed)
    obs_n = env.observation_space.shape[0]

    actor  = EDLA.EDLA([obs_n, hid, 1], seed=seed)
    critic = EDLA.EDLA([obs_n, hid, 1], seed=seed)

    buf = []
    lens = []
    ten_means, ten_times, ep_times = [], [], []
    t0 = time.time()

    while True:
        # 初期状態固定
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

        # 学習（batch_epエピソードごとに一括更新）
        if len(buf) == batch_ep:
            traj, adv_list = [], []
            for S, A, R, P in buf:
                Gs = disc(R, gamma)
                for s, a, G, p in zip(S, A, Gs, P):
                    G_norm = min(G / ret_scale, 1.0)
                    v = float(critic.forward(s)[-1][0])
                    traj.append((s, a, p, G_norm, v))
                    adv_list.append(G_norm - v)

            adv = np.array(adv_list, dtype=np.float32)
            mu, sd = float(adv.mean()), float(adv.std() + 1e-8)

            samples_c, samples_a = [], []
            for (s, a, p, G_norm, v), ad in zip(traj, adv_list):
                adv_z = (ad - mu) / sd

                # critic: e = target - value
                e_c = G_norm - v
                samples_c.append((critic.forward(s), e_c))

                # actor: e = (a - p) * advantage_z ＋ エントロピー項(任意)
                e_a = (a - p) * adv_z
                if entropy_coef > 0.0:
                    e_a += entropy_coef * (0.5 - p)
                samples_a.append((actor.forward(s), e_a))

            Gc = accum_grads_sgd(critic, samples_c)
            Ga = accum_grads_sgd(actor,  samples_a)
            sgd_step_batch(critic, Gc, lr_critic, grad_clip)
            sgd_step_batch(actor,  Ga, lr_actor,  grad_clip)
            buf.clear()

        # 10-ep平均と経過秒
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

# ───────── 10シード時間軸描画 ─────────
def run_time_axis_sgd_batch(
    seeds=(0,1,2,3,4,5,6,7,8,9),
    time_limit_sec: float = 60.0,
    hid: int = 256,
    lr_actor: float = 1e-3,
    lr_critic: float = 2e-3,
    batch_ep: int = 10,
    grad_clip: float | None = 0.5,
    entropy_coef: float = 0.0,
    save_path: str = "sgd_batch_time.png",
):
    results = {}
    for sd in seeds:
        results[sd] = train_one_seed_sgd_batch(
            seed=sd, time_limit_sec=time_limit_sec, hid=hid,
            lr_actor=lr_actor, lr_critic=lr_critic, batch_ep=batch_ep,
            grad_clip=grad_clip, entropy_coef=entropy_coef,
        )

    plt.figure()
    for sd, res in results.items():
        plt.plot(res["ten_ep_times"], res["ten_ep_means"], label=f"seed_{sd}")
    plt.xlabel("Elapsed time [s]")
    plt.ylabel("10-episode mean return")
    plt.title("EDLA Learning (SGD, batch)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    return results

# ───────── 実行例 ─────────
if __name__ == "__main__":
    run_time_axis_sgd_batch()
