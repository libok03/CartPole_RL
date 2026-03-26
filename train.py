# train.py
import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import imageio

from agent import DQNAgent, DDQNAgent, DuelingDQNAgent, QRDQNAgent
from cartpole3d_env import InvertedPendulumEnv

# ────────────────────────────────────────────────────────────────────────────────
# 설정
# ────────────────────────────────────────────────────────────────────────────────
CHECKPOINT_EPISODES = [1, 100, 1000, 10000, 30000, 50000, 100000, 300000]
VIDEO_DIR = "videos"            # GIF/MP4 저장 폴더
CKPT_DIR = "checkpoints"        # 가중치 저장 폴더
RESULTS_CSV = "training_results.csv"
LEARNING_PNG = "learning_curves.png"
SMOOTH_WINDOW = 100             # 이동평균 창(선택)

# MP4 저장을 원하면 imageio-ffmpeg가 필요합니다.
SAVE_GIF = True
SAVE_MP4 = False  # True로 바꾸면 mp4도 저장

os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# ────────────────────────────────────────────────────────────────────────────────
# 유틸
# ────────────────────────────────────────────────────────────────────────────────
def epsilon_by_episode(ep, total_episodes, eps_start=1.0, eps_end=0.05, half_life_ratio=0.5):
    """지수 감쇠 스케줄: 절반 시점에서 epsilon이 크게 줄도록."""
    eps_decay = total_episodes * half_life_ratio
    return eps_end + (eps_start - eps_end) * np.exp(-ep / eps_decay)

def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)

def save_checkpoint(agent, agent_name, episode):
    ensure_dir(os.path.join(CKPT_DIR, agent_name))
    ckpt_path = os.path.join(CKPT_DIR, agent_name, f"ep_{episode:06d}.pt")
    # 에이전트가 state_dict()/load_state_dict()를 제공한다고 가정
    state = agent.state_dict()
    try:
        import torch
        torch.save(state, ckpt_path)
    except ImportError:
        # torch 없이도 numpy로 저장하는 등 대체 가능하지만, 일반적으로 torch 사용
        np.save(ckpt_path + ".npy", state)
    return ckpt_path

def load_checkpoint(agent, ckpt_path):
    try:
        import torch
        state = torch.load(ckpt_path, map_location="cpu")
    except ImportError:
        state = np.load(ckpt_path + ".npy", allow_pickle=True).item()
    agent.load_state_dict(state)

def render_episode(agent, filename, max_steps=1000, fps=30):
    """현재 agent로 1회 에피소드 실행을 렌더하여 GIF/MP4 저장."""
    env = InvertedPendulumEnv(render_mode="rgb_array")
    obs, _ = env.reset()
    frames = []
    done = False
    steps = 0

    while not done and steps < max_steps:
        # 탐욕 정책으로 실행
        action = agent.select_action(obs, eps=0.0) if "eps" in agent.select_action.__code__.co_varnames \
                 else agent.select_action(obs, epsilon=0.0)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        # 프레임 수집
        frame = env.render()  # rgb_array를 반환해야 함
        if frame is not None:
            frames.append(frame)
        obs = next_obs
        steps += 1

    env.close()

    if len(frames) == 0:
        print(f"[WARN] No frames captured for {filename}. Check env.render_mode='rgb_array'.")
        return

    if SAVE_GIF:
        imageio.mimsave(filename + ".gif", frames, duration=1 / fps)
    if SAVE_MP4:
        imageio.mimsave(filename + ".mp4", frames, fps=fps)

def train_agent(agent_cls, state_dim, action_dim, episodes, agent_name):
    env = InvertedPendulumEnv()
    agent = agent_cls(state_dim=state_dim, action_dim=action_dim)

    rewards = []
    eps_history = []

    # 체크포인트 목록 정리(요청한 회차 중 총 에피소드 이하만)
    ckpts_to_save = sorted([ep for ep in CHECKPOINT_EPISODES if ep <= episodes])

    for ep in range(1, episodes + 1):
        obs, _ = env.reset()
        total_r, done = 0.0, False
        eps = epsilon_by_episode(ep, episodes)
        eps_history.append(eps)

        while not done:
            action = agent.select_action(obs, eps)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.push(obs, action, reward, next_obs, done)
            agent.learn()
            obs = next_obs
            total_r += reward

        rewards.append(total_r)

        # 체크포인트 저장 + 즉시 렌더
        if ep in ckpts_to_save:
            ckpt_path = save_checkpoint(agent, agent_name, ep)
            print(f"[{agent_name}] Saved checkpoint @ episode {ep}: {ckpt_path}")
            # 렌더 저장
            out_dir = os.path.join(VIDEO_DIR, agent_name)
            ensure_dir(out_dir)
            outfile = os.path.join(out_dir, f"{agent_name}_ep_{ep:06d}")
            try:
                render_episode(agent, outfile, max_steps=1000, fps=30)
                print(f"[{agent_name}] Render saved: {outfile}.gif" + (" & .mp4" if SAVE_MP4 else ""))
            except Exception as e:
                print(f"[WARN] Render failed for {agent_name} @ {ep}: {e}")

    env.close()
    return rewards, eps_history

def moving_average(x, w):
    w = int(w)
    if w <= 1:
        return np.array(x)
    cumsum = np.cumsum(np.insert(x, 0, 0))
    return (cumsum[w:] - cumsum[:-w]) / float(w)

# ────────────────────────────────────────────────────────────────────────────────
# 실행
# ────────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 요청하신 30000/50000 체크포인트를 쓰려면 episodes를 충분히 크게 설정하세요.
    episodes = 300000  # 필요 시 10000 → 50000으로 확장
    state_dim, action_dim = 4, 2

    agents = {
        "DQN": DQNAgent,
        "DDQN": DDQNAgent,
        "DuelingDQN": DuelingDQNAgent,
        "QRDQN": QRDQNAgent
    }

    # 1) 학습 및 결과 수집
    results = {}
    eps_logs = {}
    for name, cls in agents.items():
        print(f"Training {name}...")
        rewards, eps_hist = train_agent(cls, state_dim, action_dim, episodes, name)
        results[name] = rewards
        eps_logs[name] = eps_hist

    # 2) DataFrame 생성 및 저장
    df = pd.DataFrame({name: vals for name, vals in results.items()})
    df.insert(0, "episode", np.arange(1, len(df) + 1))
    df.to_csv(RESULTS_CSV, index=False)
    print(f"Saved episode rewards to {RESULTS_CSV}")

    # (선택) Epsilon 로그도 저장
    df_eps = pd.DataFrame({name: eps for name, eps in eps_logs.items()})
    df_eps.insert(0, "episode", np.arange(1, len(df_eps) + 1))
    df_eps.to_csv("epsilon_schedule.csv", index=False)
    print("Saved epsilon schedule to epsilon_schedule.csv")

    # 3) 학습 곡선(원본)
    plt.figure()
    for name in agents:
        plt.plot(df["episode"], df[name], label=name)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Learning Curves on CartPole3D (raw)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(LEARNING_PNG)
    print(f"Learning curves saved to {LEARNING_PNG}")
    plt.close()

    # 4) (선택) 이동평균 스무딩 곡선 추가 저장
    plt.figure()
    for name in agents:
        smoothed = moving_average(df[name].values, SMOOTH_WINDOW)
        episodes_sm = np.arange(1, len(smoothed) + 1)
        plt.plot(episodes_sm, smoothed, label=f"{name} (MA{SMOOTH_WINDOW})")
    plt.xlabel("Episode")
    plt.ylabel(f"Total Reward (MA{SMOOTH_WINDOW})")
    plt.title(f"Learning Curves (Moving Average {SMOOTH_WINDOW})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"learning_curves_ma{SMOOTH_WINDOW}.png")
    print(f"Smoothed learning curves saved to learning_curves_ma{SMOOTH_WINDOW}.png")
    plt.close()
