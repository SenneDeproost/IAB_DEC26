import gymnasium as gym
from tqdm import tqdm
import random
import torch
import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
import ipywidgets as w
import imageio
from IPython.display import Image, display, clear_output

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

def validate(controller, env_id, n_episodes, render_env=False):
    returns = []
    if render_env:
        env = gym.make(env_id, render_mode='human')
    else:
        env = gym.make(env_id)

    for i in range(n_episodes):
        obs, _ = env.reset(seed=i)
        r = 0
        controller.reset()
        terminated, truncated = False, False
        while not terminated or truncated:
            action = controller.predict(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            if render_env:
                env.render()
            r += reward

            if terminated or truncated:
                obs, _ = env.reset()
                returns.append(r)
                break
            else:
                obs = next_obs
    return returns

def plot_routing(model, env_id, seed=0):
    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)
    r = 0
    w = []
    model.reset()
    terminated, truncated = False, False
    while not terminated or truncated:
        action, weights = model._route(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        r += reward
        w.append(weights)

        if terminated or truncated:
            obs, _ = env.reset()
            break
        else:
            obs = next_obs

    w = np.array(w)
    for c in range(model.n_controllers):
        plt.plot(w[:, c], label=f"Controller {c}")

    plt.xlabel("Timestep")
    plt.ylabel("Routing weight")
    plt.legend()
    plt.show()


def create_rl_gif(controller, args, path, seed=0):
    img_env = gym.make(args.env_id, render_mode='rgb_array')
    obs, info = img_env.reset(seed=seed)
    done = False
    truncated = False

    frames = []
    # Capture initial frame
    frames.append(img_env.render())

    while not (done or truncated):
        action, _ = controller.predict(obs)
        obs, reward, done, truncated, info = img_env.step(action)
        frames.append(img_env.render())

    img_env.close()

    # Save the captured frames as a GIF that repeats (loop=0)
    gif_path = path
    imageio.mimsave(gif_path, frames, fps=30, loop=0)

    # Render GIF inline in the notebook
    display(Image(filename=gif_path))

def create_pid_gif(controller, args, path, seed=0):
    img_env = gym.make(args.env_id, render_mode='rgb_array')
    obs, info = img_env.reset(seed=seed)
    done = False
    truncated = False
    controller.reset_controllers()

    frames = []
    # Capture initial frame
    frames.append(img_env.render())

    while not (done or truncated):
        action = controller.predict(obs)
        obs, reward, done, truncated, info = img_env.step(action)
        frames.append(img_env.render())

    img_env.close()

    # Save the captured frames as a GIF that repeats (loop=0)
    gif_path = path
    imageio.mimsave(gif_path, frames, fps=30, loop=0)

    # Render GIF inline in the notebook
    display(Image(filename=gif_path))

def generate_gains_browser(gains, state_variables):

    GAIN_NAMES = ("Kp", "Ki", "Kd")

    def _flat(x):
        return np.asarray(x, dtype=float).ravel()

    def controller_table(g: dict) -> pd.DataFrame:
        """Rows = Kp/Ki/Kd, columns = input index."""
        cols = {k: pd.Series(_flat(g[k])) for k in GAIN_NAMES}
        n = max(len(s) for s in cols.values())
        df = pd.DataFrame({k: s.reindex(range(n)) for k, s in cols.items()}).T
        df.columns = state_variables
        return df


    def all_table(gains: dict) -> pd.DataFrame:
        """Rows = controllers, columns = (gain, input)."""
        rows = {}
        for cid, g in gains.items():
            for k in GAIN_NAMES:
                for i, v in enumerate(_flat(g[k])):
                    rows.setdefault(cid, {})[(k, state_variables[i])] = float(v)
        df = pd.DataFrame.from_dict(rows, orient="index")
        df.columns = pd.MultiIndex.from_tuples(df.columns)
        return df[list(GAIN_NAMES)]


    def gains_browser(gains: dict, precision: int = 4):
        ids = list(gains.keys())

        view = w.ToggleButtons(options=["Single controller", "All controllers"],
                                style={"button_width": "150px"})
        search = w.Text(placeholder="filter ids…", layout=w.Layout(width="160px"))
        dropdown = w.Dropdown(options=ids, layout=w.Layout(width="220px"))
        prev_b = w.Button(description="◀", layout=w.Layout(width="50px"))
        next_b = w.Button(description="▶", layout=w.Layout(width="50px"))
        counter = w.Label()
        prec = w.IntSlider(value=precision, min=1, max=8, description="decimals",
                        continuous_update=False, layout=w.Layout(width="260px"))
        out = w.Output()

        def filtered_ids():
            q = search.value.strip().lower()
            return [i for i in ids if q in str(i).lower()]

        def render(*_):
            p = prec.value
            with out:
                clear_output(wait=True)
                if view.value == "Single controller":
                    cid = dropdown.value
                    if cid is None:
                        print("no controller matches the filter")
                        return
                    df = controller_table(gains[cid])
                    display(df.style.format(f"{{:.{p}f}}", na_rep="")
                            .set_caption(f"{cid}"))
                else:
                    df = all_table(gains).loc[filtered_ids()]
                    display(df.style.format(f"{{:.{p}f}}", na_rep="")
                            .set_caption(f"{len(df)} controllers"))
            opts = dropdown.options
            counter.value = (f"{opts.index(dropdown.value) + 1} / {len(opts)}"
                            if dropdown.value in opts else "0 / 0")

        def on_search(*_):
            f = filtered_ids()
            dropdown.options = f if f else [None]
            render()

        def step(d):
            opts = list(dropdown.options)
            if dropdown.value in opts:
                dropdown.value = opts[(opts.index(dropdown.value) + d) % len(opts)]

        prev_b.on_click(lambda _: step(-1))
        next_b.on_click(lambda _: step(+1))
        search.observe(on_search, "value")
        for wid in (view, dropdown, prec):
            wid.observe(render, "value")

        def toggle_nav(*_):
            single = view.value == "Single controller"
            for wid in (dropdown, prev_b, next_b, counter):
                wid.layout.display = "" if single else "none"
        view.observe(toggle_nav, "value")

        ui = w.VBox([
            w.HBox([view, prec]),
            w.HBox([search, prev_b, dropdown, next_b, counter],
                layout=w.Layout(align_items="center", gap="6px")),
            out,
        ])
        toggle_nav()
        render()
        return ui

    return gains_browser(gains)