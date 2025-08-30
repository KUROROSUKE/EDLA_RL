# rl_edla_multiseed_time_edla.py
# 複数シード × 秒数制限 × 各エピソード終了時刻の記録
# 学習更新は純EDLA（誤差拡散）で実装。逆伝播とAdamは不使用。
import time
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import EDLA  # 同フォルダの EDLA.py を利用

# ───────── 1) util ─────────
def scale(obs):
    """観測のスケーリング（CartPole標準）"""
    x, x_d, th, th_d = obs
    return np.array([x/4.8, x_d/4., th/0.418, th_d/4.], np.float32)

def disc(rs, gamma=0.99):
    """割引和リターン"""
    R = 0.0
    out = []
    for r in rs[::-1]:
        R = r + gamma * R
        out.append(R)
    return out[::-1]

# ───────── 2) EDLA 更新ルール ─────────
def edla_update(net: EDLA.EDLA, activations, e_scalar: float, lr: float):
    """
    EDLAの重み更新を1サンプル分だけ適用します。
    - activations: net.forward(s) の返り値
    - e_scalar   : スカラー誤差（t - o 等）
    - lr         : 学習率
    """
    for l in reversed(range(net.L)):
        a_post = activations[l + 1]                 # (n_post,)
        a_prev = activations[l]                     # (n_pre,)
        sign_prev = net.sign_layers[l]              # (n_pre,)
        g_post = a_post * (1.0 - a_post)            # σ'(u), (n_post,)
        dW = (lr * e_scalar * g_post)[:, None] * (sign_prev * a_prev)[None, :]  # (n_post,n_pre)
        net.W_mag[l] += dW
        net.W_mag[l] = np.maximum(net.W_mag[l], 0.0)  # 非負制約を維持

# ───────── 3) 初期条件 ─────────
INIT_STATE  = np.array([0.0, 0.0, 0.02, 0.0])
INIT_SPREAD = np.array([0.00, 0.00, 0.00, 0.00])   # 乱数幅（±）。0で固定
def reset_with_init(env, seed=None):
    """希望初期状態＋乱数（任意）でCartPoleの内部状態を設定"""
    s, _ = env.reset(seed=seed)
    noise = np.random.uniform(-INIT_SPREAD, INIT_SPREAD)
    env.unwrapped.state = INIT_STATE + noise
    return env.unwrapped.state

# ───────── 4) 1シード学習（時間制限・純EDLA）─────────
def train_one_seed_time_edla(
    seed: int,
    time_limit_sec: float,
    env_id: str = "CartPole-v1",
    hid: int = 256,
    lr_actor: float = 1e-3,
    lr_critic: float = 2e-3,
    batch_ep: int = 10,
    gamma: float = 0.99,
    ret_scale: float = 500.0,   # 価値の出力(0..1)と整合させるためのリターンスケール
):
    """
    戻り値:
      dict {
        'seed': int,
        'ten_ep_means': np.ndarray,   # 10エピソード移動平均（報酬）
        'ten_ep_times': np.ndarray,   # その記録の経過秒
        'ep_end_times': np.ndarray,   # 各エピソード終了時の経過秒
      }
    """
    np.random.seed(seed)
    env = gym.make(env_id)
    env.reset(seed=seed)
    obs_n = env.observation_space.shape[0]

    # ネット構造は EDLA（符号固定＋大きさ学習）
    actor  = EDLA.EDLA([obs_n, hid, 1], seed=seed)
    critic = EDLA.EDLA([obs_n, hid, 1], seed=seed)

    buf = []          # (S, A, R, P) のエピソードを batch_ep 本ためる
    lens = []         # 各エピソード長（報酬）
    ten_ep_means = []
    ten_ep_times = []
    ep_end_times = []

    t0 = time.time()

    while True:
        # -------- rollout 1 episode --------
        s = reset_with_init(env, seed=seed)
        s = scale(s)
        S, A, R, P = [], [], [], []
        done = False
        while not done:
            p = float(actor.forward(s)[-1][0])   # 方策の確率（0..1）
            a = 1 if np.random.rand() < p else 0
            s2, r, term, trunc, _ = env.step(a)
            done = term or trunc
            S.append(s); A.append(a); R.append(r); P.append(p)
            s = scale(s2)

        buf.append((S, A, R, P))
        lens.append(len(R))

        # 時刻を記録（エピソード終了直後）
        elapsed = time.time() - t0
        ep_end_times.append(elapsed)

        # -------- batch_ep 本まとまったら更新（純EDLA）--------
        if len(buf) == batch_ep:
            # まず各軌跡の割引和を計算し，critic のターゲットを [0,1] に正規化
            traj = []       # (s, a, p, G_norm, v) を並べる
            adv_list = []
            for S, A, R, P in buf:
                Gs = disc(R, gamma)
                for s, a, G, p in zip(S, A, Gs, P):
                    G_norm = min(G / ret_scale, 1.0)    # 価値出力(0..1)に整合
                    v = float(critic.forward(s)[-1][0])
                    traj.append((s, a, p, G_norm, v))
                    adv_list.append(G_norm - v)         # advantage の元

            # advantage を z-score 正規化（方策の安定化）
            adv = np.array(adv_list, dtype=np.float32)
            mu, std = float(adv.mean()), float(adv.std() + 1e-8)

            # 各サンプルごとに EDLA 更新を適用（critic→actor の順で更新）
            for (s, a, p, G_norm, v), adv_raw in zip(traj, adv_list):
                adv_z = (adv_raw - mu) / std

                # critic： e_c = (target - output)
                e_c = G_norm - v
                actv_c = critic.forward(s)
                edla_update(critic, actv_c, e_c, lr_critic)

                # actor：確率出力 p を上げ下げするスカラー誤差
                #       e_a = (a - p) * adv_z  （PGの符号に整合）
                e_a = (a - p) * adv_z
                actv_a = actor.forward(s)
                edla_update(actor, actv_a, e_a, lr_actor)

            buf.clear()

        # 10-ep mean と対応時刻
        if len(lens) % 10 == 0:
            ten_ep_means.append(float(np.mean(lens[-10:])))
            ten_ep_times.append(elapsed)

        # 秒数制限（エピソード境界で判定）
        if elapsed >= time_limit_sec:
            break

    env.close()
    return {
        "seed": seed,
        "ten_ep_means": np.array(ten_ep_means, dtype=np.float32),
        "ten_ep_times": np.array(ten_ep_times, dtype=np.float32),
        "ep_end_times": np.array(ep_end_times, dtype=np.float32),
    }

# ───────── 5) 複数シード実行と描画 ─────────
def run_multiseed_time_and_plot_edla(
    seeds=(0, 1, 2, 3, 4),
    time_limit_sec: float = 600.0,
    env_id: str = "CartPole-v1",
    hid: int = 256,
    lr_actor: float = 1e-3,
    lr_critic: float = 2e-3,
    batch_ep: int = 10,
    gamma: float = 0.99,
    ret_scale: float = 500.0,
    save_path: str = "multiseed_10ep_mean_edla.png",
    x_axis: str = "episode",  # "episode" または "time"
):
    """複数シードで学習し，10-ep mean を重ね描きします。"""
    results = {}
    for sd in seeds:
        results[sd] = train_one_seed_time_edla(
            seed=sd,
            time_limit_sec=time_limit_sec,
            env_id=env_id,
            hid=hid,
            lr_actor=lr_actor,
            lr_critic=lr_critic,
            batch_ep=batch_ep,
            gamma=gamma,
            ret_scale=ret_scale,
        )

    plt.figure()
    for sd, res in results.items():
        y = res["ten_ep_means"]
        if x_axis == "time":
            x = res["ten_ep_times"]
            plt.xlabel("Elapsed time [s]")
        else:
            x = np.arange(10, 10 * len(y) + 1, 10)
            plt.xlabel("Episode")
        plt.plot(x, y, label=f"seed_{sd}")  # 凡例名を seed_*
    plt.ylabel("10-episode mean return")
    plt.title("EDLA Learning")              # タイトル
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    return results

# ───────── 5') 時間軸描画ラッパ ─────────
def run_time_axis_edla(
    seeds=(0, 1, 2, 3, 4),
    time_limit_sec: float = 600.0,
    env_id: str = "CartPole-v1",
    hid: int = 256,
    lr_actor: float = 1e-3,
    lr_critic: float = 2e-3,
    batch_ep: int = 10,
    gamma: float = 0.99,
    ret_scale: float = 500.0,
    save_path: str = "multiseed_10ep_mean_edla_time.png",
):
    """時間軸で10-ep mean曲線を描画します。"""
    return run_multiseed_time_and_plot_edla(
        seeds=seeds,
        time_limit_sec=time_limit_sec,
        env_id=env_id,
        hid=hid,
        lr_actor=lr_actor,
        lr_critic=lr_critic,
        batch_ep=batch_ep,
        gamma=gamma,
        ret_scale=ret_scale,
        save_path=save_path,
        x_axis="time",
    )

# ───────── 6) 実行例 ─────────
if __name__ == "__main__":
    # 例: 10シード, 60秒で停止, 時間軸で描画
    run_time_axis_edla(
        seeds=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        time_limit_sec=60.0,
    )
