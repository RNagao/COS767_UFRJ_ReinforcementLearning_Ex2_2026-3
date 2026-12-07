import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import numpy as np
from torch import nn
from tqdm import tqdm
from sklearn.manifold import TSNE

from breakout_dqn.dqn import CNNQNetwork, DQNConfig, MLPQNetwork, train
from breakout_dqn.env import PreprocessStackObs, make_env

def main():
    # test_metrics_5_final_evaluation()
    # task_1()
    # task_2()

    # path = Path("task_1")
    # plot_train_data(path)
    # path = Path("task_2")
    # plot_train_data(path)

    # task_3(Path("task_1"), Path("task_2"), "Compacto (MLP)", "Bruto (CNN)")
    # task_3d()
    task_extra()

def test_metrics_5_final_evaluation():
    q_net = MLPQNetwork(114, 4).to("cuda")
    scores = metrics_5_final_evaluation(q_net)
    print(np.mean(scores))

def metrics_5_final_evaluation(q_net: nn.Module, compact: bool = True, bricks: bool = True):
    n_eps = 30
    epsilon = 0.05
    seed = 42
    n_frames = 18_000
    max_ep_steps = n_frames // 4
    device = "cuda" if torch.cuda.is_available() else "cpu"
    q_net = q_net.to(device)
    if compact:
        env = make_env(kind="compact", seed=seed, max_episode_steps=max_ep_steps, bricks=bricks)
    else:
        env = PreprocessStackObs(make_env(kind="raw", seed=seed, max_episode_steps=max_ep_steps))
    rand = np.random.default_rng(seed)
    scores = []

    for ep in range(n_eps):
        obs, info = env.reset(seed=seed) if ep == 0 else env.reset()
        score = 0
        done = False
        n_NOOPs = rand.integers(31)
        t = 0

        while not done:
            if t < n_NOOPs:
                a = 0
            elif rand.random() < epsilon:
                a = rand.integers(env.action_space.n)
            else:
                with torch.no_grad():
                    a = q_net(torch.as_tensor(obs).to(device).unsqueeze(0)).argmax(dim=1).item()

            t += 1
            next_obs, r, term, trunc, info = env.step(a)
            score += r
            obs = next_obs
            done = term or trunc

        scores.append(score)

    return scores

def task_1():
    print("\n\nTASK 1\n\n")
    seed = 0
    env = make_env(kind="compact", seed=seed)
    q_net = MLPQNetwork(n_inputs=env.observation_space.shape[0], n_actions=env.action_space.n)
    path = Path("task_1")
    cfg = DQNConfig(
        total_steps=500_000,
        device= "cuda" if torch.cuda.is_available() else "cpu"
    )
    q_net, train_data = train(env, q_net, cfg, path)
    scores = metrics_5_final_evaluation(q_net)

    random_play = 1.7 # from DQNs table 2 article
    human_play = 31.8
    eval_results = {
        "scores": scores,
        "score_mean": np.mean(scores),
        "score_std": np.std(scores),
        "score_norm": 100 * (np.mean(scores) - random_play) / (human_play - random_play)
    }
    print(eval_results)
    with open(path / "final_eval.json", "w") as f:
        json.dump(eval_results, f)

    plot_train_data(path)

def task_2():
    print("\n\nTASK 2\n\n")
    seed = 0
    env = PreprocessStackObs(make_env(kind="raw", seed=seed))
    q_net = CNNQNetwork(in_shape=env.observation_space.shape, n_actions=env.action_space.n)
    path = Path("task_2")
    cfg = DQNConfig(
        total_steps=500_000,
        buffer_size=50_000,
        device= "cuda" if torch.cuda.is_available() else "cpu"
    )
    q_net, train_data = train(env, q_net, cfg, path)
    scores = metrics_5_final_evaluation(q_net, compact=False)

    random_play = 1.7 # from DQNs table 2 article
    human_play = 31.8
    eval_results = {
        "scores": scores,
        "score_mean": np.mean(scores),
        "score_std": np.std(scores),
        "score_norm": 100 * (np.mean(scores) - random_play) / (human_play - random_play)
    }
    print(eval_results)
    with open(path / "final_eval.json", "w") as f:
        json.dump(eval_results, f)

    plot_train_data(path)



def plot_train_data(imgs_path: Path):
    with open(imgs_path / "train_data.json", "r") as f:
        train_data = json.load(f)

    with open(imgs_path / "final_eval.json", "r") as f:
        eval_data = json.load(f)

    scores = train_data["ep_rewards"]
    ep_steps = train_data["ep_finish_step"]
    ep_times = train_data["ep_time"]
    q_mean = train_data["q_mean"]
    q_steps = train_data["q_finish_step"]
    q_times = train_data["q_time"]

    plot_train_scores_steps(scores, ep_steps, imgs_path)

    plot_train_scores_times(scores, ep_times, imgs_path)

    plot_train_q_mean_steps(q_mean, q_steps, imgs_path)

    plot_train_q_mean_times(q_mean, q_times, imgs_path)

    plot_final_eval(eval_data, imgs_path)


def plot_train_scores_steps(scores: np.ndarray, steps: np.ndarray, save_path: Path):
    scatter_plot(x=np.asarray(steps) * 4, y=scores,
                   xlabel="Quadros de treino", ylabel="Pontuação por episodio",
                   title="Pontuação por quadros de treino", save_path=save_path, filename="score_frames.png",
                   ma_window=100)

def plot_train_scores_times(scores: np.ndarray, times: np.ndarray, save_path: Path):
    scatter_plot(x=np.asarray(times), y=scores,
                       xlabel="Tempo de treino (s)", ylabel="Pontuação por episodio",
                       title="Pontuação por tempo de treino", save_path=save_path, filename="score_times.png",
                       ma_window=100)

def plot_train_q_mean_steps(q_mean: np.ndarray, steps: np.ndarray, save_path: Path):
    scatter_plot(x=np.asarray(steps) * 4, y=q_mean,
                       xlabel="Quadros de treino", ylabel="Q médio (estados fixos)",
                       title="Q médio (estados fixos) por quadros de treino", save_path=save_path, filename="q_frames.png")

def plot_train_q_mean_times(q_mean: np.ndarray, times: np.ndarray, save_path: Path):
    scatter_plot(x=np.asarray(times), y=q_mean,
                           xlabel="Tempo de treino (s)", ylabel="Q médio (estados fixos)",
                           title="Q médio (estados fixos) por tempo de treino", save_path=save_path, filename="q_times.png")

def plot_final_eval(eval_data: np.ndarray, save_path: Path):
    fig, ax = plt.subplots()

    scores = eval_data["scores"]
    mean = eval_data["score_mean"]
    std = eval_data["score_std"]
    norm = eval_data["score_norm"]
    bins = np.arange(min(scores) - 0.5, max(scores) + 1.5, 1)

    ax.hist(scores, bins=bins,  edgecolor="black", label="episódios da avaliação")
    ax.axvline(mean, linestyle="--", color="tab:red", label=f"média = {mean:.2f}")
    ax.set_xlabel("Pontuação")
    ax.set_ylabel("Episódios")
    ax.set_title(f"Avaliação final 30 episódios: Mean: {mean:.2f}, Std: {std:.2f}, Pontuação Normalizada: {norm:.2f}")
    ax.legend()

    fig.savefig(save_path / "final_eval_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def scatter_plot(x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, title: str, save_path: Path, filename: str, ma_window: int | None = None):
    fig, ax = plt.subplots()

    if ma_window is not None and len(y) > ma_window:
        ax.scatter(x, y, s=4, alpha=0.3, color="tab:blue", label="cada ponto = 1 episódio")
        filter_window = np.ones(ma_window) / ma_window
        y_ma = np.convolve(y, filter_window, mode="valid")
        x_ma = x[ma_window - 1:]
        ax.plot(x_ma, y_ma, color="tab:red", linewidth=2, label=f"média móvel ({ma_window} episódios)")
    else:
        ax.scatter(x, y, s=4, alpha=0.3, color="tab:blue", label="cada ponto = 5000 passos")
        ax.plot(x, y, color="tab:red", linewidth=2, label="Q médio (estados fixos)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()

    fig.savefig(save_path / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)

def task_3(data_path_0: Path, data_path_1: Path, name_0: str, name_1: str):
    save_path = Path("task_3")
    save_path.mkdir(parents=True, exist_ok=True)

    with open(data_path_0 / "train_data.json", "r") as f:
        train_data = json.load(f)
    scores_0 = train_data["ep_rewards"]
    ep_steps_0 = train_data["ep_finish_step"]
    ep_times_0 = train_data["ep_time"]
    q_mean_0 = train_data["q_mean"]
    q_steps_0 = train_data["q_finish_step"]
    q_times_0 = train_data["q_time"]

    with open(data_path_1 / "train_data.json", "r") as f:
        train_data = json.load(f)

    scores_1 = train_data["ep_rewards"]
    ep_steps_1 = train_data["ep_finish_step"]
    ep_times_1 = train_data["ep_time"]
    q_mean_1 = train_data["q_mean"]
    q_steps_1 = train_data["q_finish_step"]
    q_times_1 = train_data["q_time"]

    compare_plot_train_scores_steps(scores_0, ep_steps_0, name_0, scores_1, ep_steps_1, name_1, save_path=save_path)
    compare_plot_train_scores_times(scores_0, ep_times_0, name_0, scores_1, ep_times_1, name_1, save_path=save_path)
    compare_plot_train_q_mean_steps(q_mean_0, q_steps_0, name_0, q_mean_1, q_steps_1, name_1, save_path=save_path)
    compare_plot_train_q_mean_times(q_mean_0, q_times_0, name_0, q_mean_1, q_times_1, name_1, save_path=save_path)


def compare_plot_train_scores_steps(scores_0: np.ndarray, steps_0: np.ndarray, name_0: str, scores_1: np.ndarray, steps_1: np.ndarray, name_1: str, save_path: Path):
    compare_scatter_plot(np.asarray(steps_0) * 4, np.asarray(steps_1) * 4, scores_0, scores_1, name_0, name_1,
                            xlabel="Quadros de treino", ylabel="Pontuação por episodio",
                            title="Pontuação por quadros de treino", save_path=save_path, filename="compare_score_frames.png",
                            ma_window=100)

def compare_plot_train_scores_times(scores_0: np.ndarray, times_0: np.ndarray, name_0: str, scores_1: np.ndarray, times_1: np.ndarray, name_1: str, save_path: Path):
    compare_scatter_plot(np.asarray(times_0), np.asarray(times_1), scores_0, scores_1, name_0, name_1,
                            xlabel="Tempo de treino (s)", ylabel="Pontuação por episodio",
                            title="Pontuação por tempo de treino", save_path=save_path, filename="compare_score_times.png",
                            ma_window=100)

def compare_plot_train_q_mean_steps(q_mean_0: np.ndarray, steps_0: np.ndarray, name_0: str, q_mean_1: np.ndarray, steps_1: np.ndarray, name_1: str, save_path: Path):
    compare_scatter_plot(np.asarray(steps_0) * 4, np.asarray(steps_1) * 4, q_mean_0, q_mean_1, name_0, name_1,
                            xlabel="Quadros de treino", ylabel="Q médio (estados fixos)",
                            title="Q médio (estados fixos) por quadros de treino", save_path=save_path, filename="compare_q_frames.png")

def compare_plot_train_q_mean_times(q_mean_0: np.ndarray, times_0: np.ndarray, name_0: str, q_mean_1: np.ndarray, times_1: np.ndarray, name_1: str, save_path: Path):
    compare_scatter_plot(np.asarray(times_0), np.asarray(times_1), q_mean_0, q_mean_1, name_0, name_1,
                            xlabel="Tempo de treino (s)", ylabel="Q médio (estados fixos)",
                            title="Q médio (estados fixos) por tempo de treino", save_path=save_path, filename="compare_q_times.png")


def compare_scatter_plot(x_0: np.ndarray, x_1: np.ndarray, y_0: np.ndarray, y_1: np.ndarray, name_0: str, name_1: str, xlabel: str, ylabel: str, title: str, save_path: Path, filename: str, ma_window: int | None = None):
    fig, ax = plt.subplots()

    for x, y, name, color in [(x_0, y_0, name_0, "tab:blue"), (x_1, y_1, name_1, "tab:red")]:
        if ma_window is not None and len(y) > ma_window:
            filter = np.ones(ma_window) / ma_window
            y_ma = np.convolve(y, filter, mode="valid")
            x_ma = x[ma_window - 1:]
            ax.plot(x_ma, y_ma, color=color, linewidth=2, label=f"{name} (média móvel {ma_window} ep.)")
        else:
            ax.plot(x, y, color=color, linewidth=2, label=name)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()

    fig.savefig(save_path / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)

def task_3d():
    path = Path("task_3d")
    # task_3d_generate_samples(path)
    task_3d_compare_tsne(path)


def task_3d_generate_samples(path: Path):
    seed = 0
    device= "cuda" if torch.cuda.is_available() else "cpu"

    env_c = make_env("compact", seed=seed)
    env_r = PreprocessStackObs(make_env("raw", seed=seed))
    mlp_net = MLPQNetwork(n_inputs=env_c.observation_space.shape[0], n_actions=env_c.action_space.n)
    mlp_net.load_state_dict(torch.load("task_1/model.pth", map_location=device))
    mlp_net.to(device)
    mlp_net.eval()

    cnn_net = CNNQNetwork(in_shape=env_r.observation_space.shape, n_actions=env_r.action_space.n)
    cnn_net.load_state_dict(torch.load("task_2/model.pth", map_location=device))
    cnn_net.to(device)
    cnn_net.eval()

    
    obs_c, info_c = env_c.reset(seed=seed)
    obs_r, info_r = env_r.reset(seed=seed)

    mlp_states = []
    mlp_hiddens = []
    mlp_qs = []
    mlp_actions = []
    cnn_states = []
    cnn_hiddens = []
    cnn_qs = []
    cnn_actions = []

    total_steps = 300_000
    for _ in tqdm(range(total_steps), desc="Task 3d"):
        with torch.no_grad():
            mlp_hidden =  mlp_net.hidden_layers(torch.as_tensor(obs_c).to(device).unsqueeze(0))
            cnn_hidden =  cnn_net.hidden_layers(torch.as_tensor(obs_r).to(device).unsqueeze(0))

            mlp_Q = mlp_net.linear_2(mlp_hidden)
            cnn_Q = cnn_net.linear_1(cnn_hidden)

            mlp_a = mlp_Q.argmax(dim=1).item()
            cnn_a = cnn_Q.argmax(dim=1).item()

            mlp_states.append(env_c.unwrapped.ale.getRAM().copy())
            mlp_hiddens.append(mlp_hidden.squeeze(0).cpu().numpy().copy())
            mlp_qs.append(mlp_Q.max(dim=1).values.item())
            mlp_actions.append(mlp_a)
            cnn_states.append(env_r.unwrapped.ale.getRAM().copy())
            cnn_hiddens.append(cnn_hidden.squeeze(0).cpu().numpy().copy())
            cnn_qs.append(cnn_Q.max(dim=1).values.item())
            cnn_actions.append(cnn_a)

            next_obs_c, r_c, term_c, trunc_c, info_c = env_c.step(mlp_a)
            next_obs_r, r_r, term_r, trunc_r, info_r = env_r.step(cnn_a)


            obs_c = next_obs_c
            obs_r = next_obs_r

            if term_c or trunc_c:
                obs_c, info_c = env_c.reset()

            if term_r or trunc_r:
                obs_r, info_r = env_r.reset()

    path.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        path / "mlp_samples.npz",
        hidden=np.stack(mlp_hiddens),
        q=np.array(mlp_qs),
        action=np.array(mlp_actions),
        state=np.stack(mlp_states),
    )

    np.savez_compressed(
        path / "cnn_samples.npz",
        hidden=np.stack(cnn_hiddens),
        q=np.array(cnn_qs),
        action=np.array(cnn_actions),
        state=np.stack(cnn_states),
    )

    return

def task_3d_compare_tsne(path: Path):
    mlp_data = np.load(path / "mlp_samples.npz")
    mlp_states = mlp_data["state"]
    _, mlp_uniq_states_idx = np.unique(mlp_states, axis=0, return_index=True)
    mlp_uniq_states_data = {key: mlp_data[key][mlp_uniq_states_idx] for key in mlp_data.files}

    cnn_data = np.load(path / "cnn_samples.npz")
    cnn_states = cnn_data["state"]
    _, cnn_uniq_states_idx = np.unique(cnn_states, axis=0, return_index=True)
    cnn_uniq_states_data = {key: cnn_data[key][cnn_uniq_states_idx] for key in cnn_data.files}

    data = {
        "mlp": mlp_uniq_states_data,
        "cnn": cnn_uniq_states_data
    }
    rand = np.random.default_rng(0)

    mlp_index = {state.tobytes(): i for i, state in enumerate(mlp_uniq_states_data["state"])}
    cnn_index = {state.tobytes(): i for i, state in enumerate(cnn_uniq_states_data["state"])}
    common = sorted(mlp_index.keys() & cnn_index.keys())

    print(f"States in common = {len(common)}")

    i_models = {
        "mlp": np.array([mlp_index[k] for k in common]),
        "cnn": np.array([cnn_index[k] for k in common])
    }

    tsne = TSNE(n_components=2, perplexity=30, init="pca", random_state=0)
    p = min(30, (len(common) - 1) // 3)
    tsne_same_states = TSNE(n_components=2, perplexity=p, init="pca", random_state=0)

    results = {}
    results_same_states = {}

    num_samples_model = {}
    for model in ("mlp", "cnn"):
        n = len(data[model]["state"])
        num_samples = min(10_000, n)
        num_samples_model[model] = num_samples
        idx = rand.choice(n, size=num_samples, replace=False)
        model_filtered_data = {key: v[idx] for key, v in data[model].items()}
        emb = tsne.fit_transform(model_filtered_data["hidden"])
        results[model] = (emb, model_filtered_data["action"], model_filtered_data["q"])

        emb_same_states = tsne_same_states.fit_transform(data[model]["hidden"][i_models[model]])
        results_same_states[model] = (emb_same_states, data[model]["action"][i_models[model]], data[model]["q"][i_models[model]])

    plot_tsne(results, path, "10_000_random_states_models_tsne.png", f"T-SNE: estados aleatorios para cada modelo ({num_samples_model["mlp"]} MLP - {num_samples_model["cnn"]} CNN)")

    plot_tsne(results_same_states, path, "tsne_same_states.png", f"T-SNE: mesmos estados ({len(common)}) para ambos os modelos", s=20)

    return


def plot_tsne(results: dict, save_path: Path, filename: str, title: str, s: float = 3):
    actions = ["NOOP", "FIRE", "RIGHT", "LEFT"]
    labels = {"mlp": "MLP (compacto)", "cnn": "CNN (bruto)"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))

    q_all = np.concatenate([results["mlp"][2], results["cnn"][2]])
    v_min, v_max = np.percentile(q_all, [1, 99])

    for col, model in enumerate(("mlp", "cnn")):
        emb, action, q = results[model]
        for a, name in enumerate(actions):
            m = action == a
            axes[0, col].scatter(emb[m, 0], emb[m, 1], s=s, alpha=0.6, label=f"{name} ({m.sum()})")
        legend = axes[0, col].legend(markerscale=2, loc="lower left")
        for h in legend.legend_handles:
            h.set_alpha(1)
        axes[0, col].set_title(f"{labels[model]} – ação gulosa")

        i = np.argsort(q)
        q_scatter = axes[1, col].scatter(emb[i, 0], emb[i, 1], c=q[i], cmap="viridis", vmin=v_min, vmax=v_max, s=s)
        fig.colorbar(q_scatter, ax=axes[1, col], label="max Q(s, a)")
        axes[1, col].set_title(f"{labels[model]} – max Q")

    fig.suptitle(title)
    fig.savefig(save_path / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return


def task_extra():
    print("\n\nTASK EXTRA\n\n")
    seed = 0
    env = make_env(kind="compact", seed=seed, bricks=False)
    q_net = MLPQNetwork(n_inputs=env.observation_space.shape[0], n_actions=env.action_space.n)
    path = Path("task_extra")
    cfg = DQNConfig(
        total_steps=500_000,
        device= "cuda" if torch.cuda.is_available() else "cpu"
    )
    q_net, train_data = train(env, q_net, cfg, path)
    scores = metrics_5_final_evaluation(q_net, bricks=False)

    random_play = 1.7 # from DQNs table 2 article
    human_play = 31.8
    eval_results = {
        "scores": scores,
        "score_mean": np.mean(scores),
        "score_std": np.std(scores),
        "score_norm": 100 * (np.mean(scores) - random_play) / (human_play - random_play)
    }
    print(eval_results)
    with open(path / "final_eval.json", "w") as f:
        json.dump(eval_results, f)

    plot_train_data(path)
    
if __name__ == "__main__":
    main()