import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection

import data
import dre_model
import evaluation

sys.path.append(str(data.DATA.parents[1]))
from src.figures import TEXT_WIDTH_IN, ColorGroup, draw_colorbar, label_level_edges, level_cmap, level_norm

RESULTS = data.DATA.parent / "results"
FIGURES = data.DATA.parent / "figures"
FIGURES.mkdir(exist_ok=True)

SAMPLES = ((139, r"$\mu_\mathrm{high}$"), (138, r"$\mu_\mathrm{low}$"))
FIELD_TIMES = (0.4, 0.8, 1.2)
DOMAIN = (-0.2, 1.2)


def latex_style(size, packages):
    preamble = "".join(rf"\usepackage{{{package}}}" for package in packages)
    return plt.rc_context(
        {"text.usetex": True, "font.family": "serif", "font.size": size, "text.latex.preamble": preamble,
         "axes.linewidth": 1.5}
    )


def draw_legend(file_name, handles, labels, ncol, fontsize):
    fig = plt.figure()
    fig.legend(handles, labels, ncol=ncol, fontsize=fontsize, loc="center")
    fig.savefig(file_name, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def plot_errors_in_time():
    errors = np.load(RESULTS / "dre_seed0" / "errors.npz")
    with latex_style(24, ("bm", "amsmath")):
        for variable, name, y_max in (("p", "p", 0.5), ("S", "s", 5)):
            err, times = evaluation.paper_windows(errors[variable], errors["times"])
            fig, ax = plt.subplots()
            curves = (
                (err.mean(axis=0), r"$\epsilon^{rel} \ \%$", "-", 1.5, "black"),
                (np.percentile(err, 95, axis=0), r"$\epsilon_{P95}^{rel} \ \%$", "--", 0.8, "darkorange"),
                (np.percentile(err, 5, axis=0), r"$\epsilon_{P5}^{rel} \ \%$", "--", 0.8, (0.2, 0.2, 1.0)),
            )
            for values, label, style, width, color in curves:
                ax.plot(times, 100 * values, label=label, linestyle=style, linewidth=width, color=color)
            ax.plot([evaluation.T_TRAIN_END] * 2, [0, y_max], linestyle="--", color=(0.6, 0.6, 0.6))
            ax.set_ylim(0, y_max)
            ax.set_xlabel("time", fontsize=24)
            ax.set_xticks([0, 0.5, 1, 1.34])
            ax.grid(linestyle="--", alpha=0.5)
            fig.savefig(FIGURES / f"case_2_err_{name}.pdf", dpi=150, bbox_inches="tight", pad_inches=0.2)
            draw_legend(FIGURES / "case_2_err_P_label_ver.pdf", *ax.get_legend_handles_labels(), 1, 24)
            plt.close(fig)


def plot_loss():
    history = np.load(RESULTS / "dre_seed0" / "history.npz")
    training, validation = history["training"][::10], history["validation"]
    epochs = 10 * np.arange(len(validation))
    names = (r"$\mathscr{N}^1$", r"$\mathscr{N}^2$", r"$\mathscr{N}^\text{reg}$")
    colors = ((0, 0, 0), (0.5, 0.7, 0), (0.2, 0.6, 1))
    with latex_style(24, ("bm", "amsmath", "mathrsfs")):
        fig, ax = plt.subplots()
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontsize(18)
        for i, (name, color) in enumerate(zip(names, colors)):
            ax.plot(epochs, training[:, i], label="training - " + name, linestyle="--", color=color)
            ax.plot(epochs, validation[:, i], label="validation - " + name, linestyle="-", color=color)
        ax.set_xticks([0, 200, 400, 501])
        ax.set_yscale("log")
        ax.set_xlabel("epochs", fontsize=18)
        ax.grid(linestyle="--", alpha=0.5)
        fig.savefig(FIGURES / "case_2_loss_components_double.pdf", dpi=150, bbox_inches="tight", pad_inches=0.2)
        draw_legend(FIGURES / "case_2_loss_components_label_double.pdf", *ax.get_legend_handles_labels(), 3, 18)
        plt.close(fig)


def plot_online_time():
    milliseconds = np.loadtxt(RESULTS / "online_time_ms.txt")
    mean = np.mean(milliseconds)
    with latex_style(18, ("bm", "amsmath", "mathrsfs", "amsfonts")):
        fig, ax = plt.subplots()
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontsize(20)
        ax.boxplot(milliseconds, sym="")
        ax.set_ylabel("[ms]", fontsize=22)
        ax.set_xticks([])
        box = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
        ax.text(1.15, mean, f"Mean = {mean:.5f}", fontsize=18, va="center", ha="left", bbox=box)
        fig.savefig(FIGURES / "case_2_time_boxplot.pdf", dpi=150, bbox_inches="tight", pad_inches=0.2)
        plt.close(fig)


def draw_domain(ax, geometry, values, norm):
    offset, triangles, segments = int(geometry["offset_2d"]), geometry["triangles"], geometry["segments"]
    cmap = level_cmap("viridis")
    cells = PolyCollection(
        triangles,
        array=values[offset : offset + len(triangles)],
        cmap=cmap,
        norm=norm,
        edgecolors="face",
        linewidths=0.3,
        rasterized=True,
    )
    ax.add_collection(cells)
    ax.add_collection(LineCollection(segments, colors="k", linewidths=1.3))
    ax.add_collection(
        LineCollection(segments, array=values[geometry["segment_cells"]], cmap=cmap, norm=norm, linewidths=0.7)
    )
    ax.set_xlim(*DOMAIN)
    ax.set_ylim(*DOMAIN)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    return cells


def load_geometry(run_id):
    return np.load(data.DATA / "geometry" / f"geometry_{run_id}.npz")


def plot_fields():
    params, scaling = dre_model.load(RESULTS / "dre_seed0")
    times = data.training_times()
    solutions, geometries = {}, {}
    for run_id, _ in SAMPLES:
        fom, mu = data.load_runs([run_id], times)
        fom = fom.astype(np.float32)
        dre = dre_model.rollout(params, scaling, data.timestep(), fom[:, 0], mu.astype(np.float32), len(times) - 1)
        solutions[run_id] = {"FOM": fom[0], "DRE": np.asarray(dre)[:, 0]}
        geometries[run_id] = load_geometry(run_id)

    def field(run_id, variable, model, time):
        n_cells = int(geometries[run_id]["num_cells_total"])
        values = solutions[run_id][model][np.argmin(np.abs(times - time))]
        return values[:n_cells] if variable == "p" else values[n_cells:]  # [p, S_0]

    models = ("FOM", "DRE")
    pressures = [field(i, "p", model, t) for i, _ in SAMPLES for model in models for t in FIELD_TIMES]
    with plt.rc_context({"text.usetex": True, "font.family": "serif", "font.size": 9}):
        norms = {
            "S": matplotlib.colors.Normalize(0.0, 1.0),
            "p": level_norm(min(p.min() for p in pressures), max(p.max() for p in pressures)),
        }
        fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.1 * len(models) + 1.2), layout="constrained")
        blocks = fig.subfigures(2, 2, wspace=0.04, width_ratios=(1.1, 1), height_ratios=(1, 1.15))
        colorbars = []
        for col, (variable, label) in enumerate((("S", r"$S_0$"), ("p", r"$p$"))):
            for row, (run_id, mu_label) in enumerate(SAMPLES):
                axes = blocks[row, col].subplots(len(models), len(FIELD_TIMES), squeeze=False)
                for i, model in enumerate(models):
                    for j, time in enumerate(FIELD_TIMES):
                        values = field(run_id, variable, model, time)
                        cells = draw_domain(axes[i, j], geometries[run_id], values, norms[variable])
                        if row == 0 and i == 0:
                            axes[i, j].set_title(f"$t = {time:g}$")
                    if col == 0:
                        axes[i, 0].set_ylabel(model)
                if col == 0:
                    blocks[row, col].supylabel(mu_label)
                if row == 0:
                    blocks[row, col].suptitle(label)
            colorbar = blocks[1, col].colorbar(cells, ax=axes, location="bottom", shrink=0.9, aspect=30, pad=0.02)
            colorbar.set_label(label)
            colorbars.append(colorbar)
        label_level_edges(fig, colorbars)
        fig.savefig(FIGURES / "case_2_fields.pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
        plt.close(fig)


def plot_initial_condition():
    geometry = load_geometry(138)
    offset, triangles = int(geometry["offset_2d"]), geometry["triangles"]
    saturation = np.zeros(int(geometry["num_cells_total"]))
    saturation[offset : offset + len(triangles)] = triangles.mean(axis=1)[:, 1] >= 0.5
    saturation[geometry["segment_cells"]] = geometry["segments"].mean(axis=1)[:, 1] >= 0.5
    side = 0.215 * TEXT_WIDTH_IN
    fig = plt.figure(figsize=(side, side))
    draw_domain(fig.add_axes([0.0, 0.0, 1.0, 1.0]), geometry, saturation, matplotlib.colors.Normalize(0.0, 1.0))
    fig.savefig(FIGURES / "case_2_ic.png", dpi=600)
    plt.close(fig)
    group = ColorGroup("viridis", r"$S_0$", (0.0, 1.0))
    with plt.rc_context():
        draw_colorbar(FIGURES / "case_2_ic_cbar.pdf", group, group.value_range, side, vertical=True)


plot_errors_in_time()
plot_loss()
plot_online_time()
plot_fields()
plot_initial_condition()
