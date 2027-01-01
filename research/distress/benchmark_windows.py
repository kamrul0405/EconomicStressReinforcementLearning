"""Figure 3: two summaries of the same five completed PPO training runs."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "results/study"
OUT = HERE / "results/benchmark_windows"
WIDTH = 4096
EPISODES = 100
TRAINER = "326dd8678bf9cc51abec833eb551ef2409a3804d604b689e1f0a084eca41f655"
PAPER = "e78feadadbdbb0b601b3c2bcc81404722cd431a489b307545f9b7bea1e8c4f5b"
ARGS = dict(env_id="InvertedPendulum-v4", cuda=False, total_timesteps=131072,
            num_envs=1, num_steps=2048, num_minibatches=32, minibatch_size=64,
            num_iterations=64, update_epochs=10, learning_rate=0.0003,
            anneal_lr=True, gamma=0.99, gae_lambda=0.95, clip_coef=0.2,
            ent_coef=0.0, norm_adv=True, clip_vloss=True)
LOG_LINE = re.compile(r"global_step=(\d+), episodic_return=\[\s*([\d.]+)\s*\]")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_source(data, reference):
    """Optional: recover the purple PPO trace in the published PDF, page 7."""
    import fitz  # PyMuPDF, only needed for the original-source cross-check.
    check(hashlib.sha256(data).hexdigest() == PAPER, "Expected the arXiv v2 PDF")
    with fitz.open(stream=data, filetype="pdf") as paper:
        paths = paper[6].get_drawings()
    # PDF points measured on the two vertical and six horizontal grid lines.
    left, right, bottom, top = 428.16568, 513.52155, 261.71436, 191.55920
    traces = [p for p in paths if p["type"] == "s" and p["color"]
              and np.allclose(p["color"], (0.505882, 0.447059, 0.698039), atol=1e-5)
              and np.allclose((p["rect"][0], p["rect"][2]), (left, right), atol=0.001)
              and top <= p["rect"][1] < bottom]
    check(len(traces) == 1, "Could not isolate the published PPO trace")
    items = traces[0]["items"]
    check(all(seg[0] == "l" for seg in items), "Unexpected source geometry")
    x, y = np.asarray([items[0][1]] + [seg[2] for seg in items]).T
    check((np.diff(x) > 0).all(), "Source path is not monotone in time")
    steps = (x-left) * 1e6 / (right-left)
    returns = (bottom-y) * 1000 / (bottom-top)
    estimates = np.interp(reference.step, steps, returns)
    np.testing.assert_array_equal(np.rint(estimates), reference.approximate_plotted_return)
    print("Published vector curve (interpolated):", np.round(estimates, 2))


def seed_history(seed, horizon):
    stem = STUDY / "raw" / f"pendulum-{seed}"
    run = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    for key, value in dict(ARGS, seed=seed).items():
        check(run["args"][key] == value, f"Seed {seed}: unexpected {key}")
    check(run["steps"] == horizon, f"Seed {seed}: incomplete run")
    log = stem.with_suffix(".log").read_text(encoding="utf-8")
    episodes = LOG_LINE.findall(log)
    check(len(episodes) == log.count("episodic_return="), "Unparsed episode")
    end, reward = np.asarray(episodes, dtype=float).T
    # In this task each step earns one point; the final episode can be unfinished.
    np.testing.assert_array_equal(reward.cumsum(), end)
    check((reward > 0).all() and (reward <= 1000).all()
          and horizon-1000 < end[-1] <= horizon, f"Seed {seed}: invalid episode history")
    records = []
    for step in range(WIDTH, horizon+1, WIDTH):
        lo, hi = np.searchsorted(end, [step-WIDTH, step], side="right")
        check(hi >= EPISODES and hi > lo, f"Incomplete window: {seed}, {step}")
        block = reward[lo:hi]
        tail = reward[hi-EPISODES:hi]
        records.append((seed, step, hi, len(block), block.mean(), tail.mean(),
                        int(tail.sum()), int(step-end[hi-1])))
    return records, (len(end), reward[:EPISODES].mean(), reward[-EPISODES:].mean())


def summarise(reference):
    trainer = (ROOT / "vendor/ppo_continuous_action.py").read_text(encoding="utf-8")
    check(hashlib.sha256(trainer.encode()).hexdigest() == TRAINER, "Trainer differs from CleanRL")
    cfg = json.loads((ROOT / "configs/study.json").read_text(encoding="utf-8"))
    check(cfg["seeds"] == list(range(11, 16)) and cfg["env"] == ARGS["env_id"]
          and cfg["benchmark_steps"] == ARGS["total_timesteps"]
          and cfg["end_window"] == EPISODES, "Unexpected benchmark configuration")
    original = pd.read_csv(STUDY / "replication.csv").set_index("seed")
    rows = []
    for seed in cfg["seeds"]:
        history, endpoint = seed_history(seed, cfg["benchmark_steps"])
        rows.extend(history)
        np.testing.assert_allclose(endpoint, original.loc[seed, ["episodes", "first100", "last100"]])
    records = pd.DataFrame(rows, columns=["seed", "step", "completed", "bin_episodes",
                                          "bin_return", "tail100_return", "tail100_steps",
                                          "unfinished_steps"])
    names = ["bin_episodes", "bin_return", "tail100_return", "tail100_steps"]
    means = records.groupby("step")[names].agg(["mean", "min", "max"])
    means.columns = ["_".join(c) for c in means.columns]
    means = means.reset_index()
    comparison = means.merge(reference, on="step", validate="one_to_one")
    previous = pd.read_csv(STUDY / "landmarks.csv")
    np.testing.assert_allclose(comparison[["step", "bin_return_mean", "approximate_plotted_return"]],
                               previous[["step", "local_mean", "paper_approx"]])
    return {"by_seed": records, "windows": means, "landmarks": comparison}


def draw(tables):
    navy, teal, rust, grey = "#18334D", "#087C78", "#B54E32", "#91A7B7"
    face = "Times New Roman" if any(f.name == "Times New Roman" for f in fontManager.ttflist) else "STIXGeneral"
    mpl.rcParams.update({"font.family": face, "font.size": 9, "legend.fontsize": 8.5,
                         "text.color": navy, "axes.edgecolor": navy, "axes.labelcolor": navy,
                         "xtick.color": navy, "ytick.color": navy, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.linewidth": .65,
                         "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
    fig = plt.figure(figsize=(488/72, 157/72))
    a = fig.add_axes([.091, .22, .49, .654])
    b = fig.add_axes([.701, .22, .265, .654])
    for ax, tag in ((a, "(a)"), (b, "(b)")):
        ax.text(0, 1.04, tag, transform=ax.transAxes, va="bottom", weight="bold", fontsize=9.5)
        ax.tick_params(length=2.6, width=.65)
    summary, ref = tables["windows"], tables["landmarks"]
    steps = summary.step / 1000
    for prefix, color, style, label in [("bin_return", teal, "-", "4,096-step bins"),
                                        ("tail100_return", navy, (0, (4, 2)), "Last 100 episodes")]:
        a.fill_between(steps, summary[prefix+"_min"], summary[prefix+"_max"], color=color,
                       alpha=.15, lw=0)
        a.plot(steps, summary[prefix+"_mean"], color=color, lw=1.5, ls=style, label=label)
    a.plot(ref.step / 1000, ref.approximate_plotted_return, "D", color=rust, markeredgecolor="white",
           markeredgewidth=.45, ms=4.5, label="Schulman et al., Fig. 3", zorder=4)
    a.set(xlim=(0, 135), ylim=(0, 1060), xticks=[0, 32, 64, 96, 128], yticks=[0, 250, 500, 750, 1000],
          xlabel="Environment steps (thousands)", ylabel="Mean episode return")
    key = a.legend(loc="lower right", handlelength=2.0, handletextpad=.55, borderaxespad=.16,
                   labelspacing=.27)
    for handle, marker, fill in zip(key.get_lines(), ["s", "o"], ["white", navy]):
        handle.set_marker(marker)
        handle.set_markerfacecolor(fill)
        handle.set_markersize(4 if marker == "s" else 3)
    a.grid(axis="y", color=grey, alpha=.18, lw=.55)
    end = tables["by_seed"].query("step == step.max()").reset_index(drop=True)
    for i, row in end.iterrows():
        b.plot([row.tail100_return, row.bin_return], [i, i], c=grey, lw=1.2, zorder=1)
        b.plot(row.bin_return, i, "s", ms=4.7, mec=teal, mfc="white", mew=1.1)
        b.plot(row.tail100_return, i, "o", ms=3.0, color=navy)
        b.text(1019, i, f"{row.tail100_return:.2f}", va="center", ha="right", fontsize=8.5)
    b.set(xlim=(961, 1020), ylim=(4.5, -.5), xticks=[970, 980, 990, 1000],
          yticks=range(5), yticklabels=[f"Seed {s}" for s in end.seed], xlabel="Final mean episode return")
    fig.savefig(OUT / "replication.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recompute and check tables without writing")
    parser.add_argument("--source-pdf", type=Path, help="Optional local Schulman et al. arXiv v2 PDF")
    args = parser.parse_args()
    reference = pd.read_csv(STUDY / "figure3_reference.csv")
    if args.source_pdf:
        verify_source(args.source_pdf.read_bytes(), reference)
    tables = summarise(reference)
    if not args.verify:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        path = OUT / f"{name}.csv"
        if args.verify:
            pd.testing.assert_frame_equal(data, pd.read_csv(path), rtol=1e-10, atol=1e-10)
        else:
            data.to_csv(path, index=False)
    if args.verify:
        figure = OUT / "replication.pdf"
        if figure.exists():  # Public code releases can omit the paper's rendered chart.
            pdf = figure.read_bytes()
            check(pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
                  and re.search(rb"/MediaBox\s*\[\s*0\s+0\s+488\s+157\s*\]", pdf)
                  and b"/CIDFontType2" in pdf, "Invalid Figure 3 PDF or unexpected layout")
    else:
        draw(tables)
    print(tables["landmarks"][["step", "bin_episodes_mean", "bin_return_mean",
                               "tail100_return_mean", "approximate_plotted_return"]].to_string(index=False))


if __name__ == "__main__":
    main()
