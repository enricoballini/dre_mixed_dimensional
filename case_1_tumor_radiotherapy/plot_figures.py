import sys

import matplotlib

matplotlib.use("Agg")
import jax
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

import data
import dre_model
from evaluation import SEEDS, statistics

sys.path.append(str(data.CASE.parent))
from src.figures import TEXT_WIDTH_IN, ColorGroup, contourf_levels, label_level_edges, level_norm

FIGURES = data.CASE / "figures"
FIGURES.mkdir(exist_ok=True)

SAMPLES = (255, 256, 257)  # graph 86 pruned by 0, 30, 60%
DISTANCE = ColorGroup("Reds_r", r"distance from $\Lambda$", (0.0, 0.1))
DOMAIN_WIDTH_IN = 2.68
FIELD_FRACTIONS = {"pO2": (0, 1, 5), "log10_SF": (1, 5, 15)}
FIELD_MODELS = (("fom", "FOM"), ("dre", "DRE"))
FIELD_GROUPS = {
    "pO2": ColorGroup("cividis", r"$p_{O_2}$ [mmHg]", (0.0, None)),
    "log10_SF": ColorGroup("viridis", r"$\log_{10}\mathrm{SF}$"),
}
STYLES = {
    "mean": dict(linestyle="-", linewidth=1.5, color=[0, 0, 0.0]),
    "P95": dict(linestyle="--", linewidth=0.8, color="darkorange"),
    "P75": dict(linestyle="-.", linewidth=1.2, color="darkorange"),
    "P25": dict(linestyle="-.", linewidth=1.2, color=[0.2, 0.2, 1.0]),
    "P5": dict(linestyle="--", linewidth=0.8, color=[0.2, 0.2, 1.0]),
    "reference": dict(linestyle=":", linewidth=1.5, color=[0.45, 0.45, 0.45]),
}
REFERENCE_LABEL = r"$\|\mathrm{SF}\|_V / \|1\|_V$"


def latex_style(size, packages=()):
    preamble = "".join(rf"\usepackage{{{package}}}" for package in packages)
    return plt.rc_context(
        {"text.usetex": True, "font.family": "serif", "font.size": size, "text.latex.preamble": preamble}
    )


def plane_distance(points, distance):
    xs = np.unique(np.round(points[:, 0], 6))
    ys = np.unique(np.round(points[:, 1], 6))
    ix = np.searchsorted(xs, np.round(points[:, 0], 6))
    iy = np.searchsorted(ys, np.round(points[:, 1], 6))
    squared = distance**2 - points[:, 2] ** 2
    high = np.full((ys.size, xs.size), -np.inf)
    np.maximum.at(high, (iy, ix), squared)
    return xs, ys, np.sqrt(np.maximum(high, 0.0))


def draw_domain(file_name):
    inputs = data.SNAPSHOTS / "inputs"
    points = data.points()
    tetrahedra = np.load(inputs / "vtk_tetrahedra.npy")
    distance = np.load(inputs / "distance_extravascular.npy").astype(np.float64)
    xs, ys, grid = plane_distance(points, distance[SAMPLES[0]])
    low, high = points.min(axis=0), points.max(axis=0)

    faces = np.concatenate([tetrahedra[:, f] for f in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])])
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = faces[first[count == 1]]
    centers = points[boundary].mean(axis=1)
    visible = boundary[np.isclose(centers[:, 1], low[1]) | np.isclose(centers[:, 0], high[0])]
    edges = np.concatenate([visible[:, [0, 1]], visible[:, [1, 2]], visible[:, [0, 2]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    segments = points[edges]
    z_ends = segments[:, :, 2]
    crossing = (z_ends.min(axis=1) < 0) & (z_ends.max(axis=1) > 0)
    t = -z_ends[crossing, 0] / (z_ends[crossing, 1] - z_ends[crossing, 0])
    start, end = segments[crossing, 0], segments[crossing, 1]
    middle = start + t[:, None] * (end - start)
    pieces = np.concatenate(
        [segments[~crossing], np.stack([start, middle], axis=1), np.stack([middle, end], axis=1)]
    )
    lower = pieces[pieces[:, :, 2].max(axis=1) <= 1e-12]
    upper = pieces[pieces[:, :, 2].min(axis=1) >= -1e-12]

    def box_faces(z_low, z_high):
        x0, y0, x1, y1 = low[0], low[1], high[0], high[1]
        return {
            "visible": [
                [(x0, y0, z_low), (x1, y0, z_low), (x1, y0, z_high), (x0, y0, z_high)],
                [(x1, y0, z_low), (x1, y1, z_low), (x1, y1, z_high), (x1, y0, z_high)],
            ],
            "hidden": [
                [(x0, y1, z_low), (x1, y1, z_low), (x1, y1, z_high), (x0, y1, z_high)],
                [(x0, y0, z_low), (x0, y1, z_low), (x0, y1, z_high), (x0, y0, z_high)],
            ],
            "top": [[(x0, y0, z_high), (x1, y0, z_high), (x1, y1, z_high), (x0, y1, z_high)]],
        }

    fig = plt.figure(figsize=(5.0, 4.0))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d", computed_zorder=False)

    def add(collection, zorder):
        collection.set_zorder(zorder)
        ax.add_collection3d(collection)

    add(Poly3DCollection(box_faces(low[2], 0.0)["visible"], facecolor="0.9", edgecolor="none"), 0)
    add(Line3DCollection(lower, colors="0.45", linewidths=0.15), 1)
    plane = contourf_levels(
        ax,
        xs,
        ys,
        grid,
        DISTANCE.cmap,
        matplotlib.colors.Normalize(*DISTANCE.value_range),
        extend="max",
        zdir="z",
        offset=0.0,
    )
    plane.set_zorder(2)
    upper_faces = box_faces(0.0, high[2])
    add(
        Poly3DCollection(
            upper_faces["hidden"] + upper_faces["visible"] + upper_faces["top"],
            facecolor=(0.85, 0.85, 0.85, 0.12),
            edgecolor="none",
        ),
        3,
    )
    add(Line3DCollection(upper, colors="0.6", linewidths=0.12), 3)

    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    hidden_corner = np.array([low[0], high[1], low[2]])
    for a in range(8):
        for b in range(a + 1, 8):
            if np.sum(corners[a] != corners[b]) != 1:
                continue
            ends = np.stack([corners[a], corners[b]])
            if not (ends == hidden_corner).all(axis=1).any():
                ax.plot(*ends.T, color="0.15", linewidth=0.7, zorder=4)
    back_edge = np.array([[low[0], high[1], 0.0], [low[0], high[1], high[2]]])
    ax.plot(*back_edge.T, color="0.55", linewidth=0.5, zorder=4)
    plane_edges = np.array(
        [
            [low[0], low[1], 0.0],
            [high[0], low[1], 0.0],
            [high[0], high[1], 0.0],
            [low[0], high[1], 0.0],
            [low[0], low[1], 0.0],
        ]
    )
    ax.plot(*plane_edges.T, color="0.15", linewidth=0.5, zorder=4)

    origin = np.array([low[0] - 0.12, low[1] - 0.12, low[2]])
    tips = origin + np.eye(3) * 0.13
    for tip in tips:
        ax.quiver(*origin, *(tip - origin), color="k", linewidth=0.6, arrow_length_ratio=0.3, zorder=5)
    labels = [(origin + 1.5 * (tip - origin), f"${name}$", "center") for tip, name in zip(tips, "xyz")]
    labels += [
        (np.array([low[0] - 0.03, 0.5 * high[1], high[2]]), r"$\Omega$", "right"),
        (np.array([high[0] + 0.07, low[1], 0.0]), r"$z = 0$", "left"),
    ]
    texts = [ax.text(*anchor, label, ha=ha, va="center", zorder=5) for anchor, label, ha in labels]
    anchors = np.concatenate([corners, origin[None, :], tips] + [[anchor] for anchor, _, _ in labels])
    probe = ax.plot(*anchors.T, linestyle="none")[0]

    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_zlim(low[2], high[2])
    ax.set_proj_type("persp", focal_length=0.5)
    ax.view_init(elev=28, azim=-58)
    ax.set_axis_off()

    def drawing_extent():
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        projected = probe.get_transform().transform(np.column_stack(probe.get_data()))
        boxes = [matplotlib.transforms.Bbox([projected.min(axis=0), projected.max(axis=0)])]
        for text, anchor in zip(texts, projected[-len(texts) :]):
            width, height, _ = renderer.get_text_width_height_descent(
                text.get_text(), text.get_fontproperties(), ismath="TeX"
            )
            shift = {"left": 0.0, "center": 0.5, "right": 1.0}[text.get_horizontalalignment()]
            boxes.append(
                matplotlib.transforms.Bbox.from_bounds(anchor[0] - shift * width, anchor[1] - 0.5 * height, width, height)
            )
        return matplotlib.transforms.Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())

    ax.set_box_aspect(high - low, zoom=1.0)
    ax.set_box_aspect(high - low, zoom=DOMAIN_WIDTH_IN / drawing_extent().width)
    fig.savefig(file_name, bbox_inches=drawing_extent().padded(0.03))
    plt.close(fig)


def mid_plane(points, values):
    xs = np.unique(np.round(points[:, 0], 6))
    ys = np.unique(np.round(points[:, 1], 6))
    zs = np.unique(np.round(points[:, 2], 6))
    ix = np.searchsorted(xs, np.round(points[:, 0], 6))
    iy = np.searchsorted(ys, np.round(points[:, 1], 6))
    iz = np.searchsorted(zs, np.round(points[:, 2], 6))
    layers = np.full((zs.size, ys.size, xs.size), np.nan)
    layers[iz, iy, ix] = values
    middle = zs.size // 2
    return xs, ys, 0.5 * (layers[middle - 1] + layers[middle])


def draw_fields(file_name):
    jax.config.update("jax_default_matmul_precision", "highest")
    solve = dre_model.online_rom(*dre_model.load(data.RESULTS / "dre_seed0"), data.lq_coefficients())
    manifest = data.manifest()
    points = data.points()
    n_nodes = points.shape[0]
    states, parameters = np.load(data.DATA / "states.npy", mmap_mode="r"), np.load(data.DATA / "parameters.npy")
    planes = {}
    for idx_mu in SAMPLES:
        u = {"fom": np.asarray(states[idx_mu])}
        u["dre"] = np.asarray(solve(u["fom"][0], parameters[idx_mu]))
        for k in sorted({k for fractions in FIELD_FRACTIONS.values() for k in fractions}):
            for model, _ in FIELD_MODELS:
                for name, dofs in (("log10_SF", slice(0, n_nodes)), ("pO2", slice(n_nodes, None))):
                    xs, ys, planes[idx_mu, name, model, k] = mid_plane(points, u[model][k, dofs])

    def norm(name, fractions):
        values = [planes[idx_mu, name, model, k] for idx_mu in SAMPLES for model, _ in FIELD_MODELS for k in fractions]
        low = min(np.nanmin(v) for v in values)
        high = max(np.nanmax(v) for v in values)
        return level_norm(low, high, FIELD_GROUPS[name].value_range)

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 5.7), layout="constrained")
    blocks = fig.subfigures(len(SAMPLES), 2, wspace=0.04, width_ratios=(1.125, 1), height_ratios=(1.27, 1, 1.33))
    colorbars = []
    for col, (name, group) in enumerate(FIELD_GROUPS.items()):
        fractions = FIELD_FRACTIONS[name]
        middle_column = len(fractions) // 2
        common_scale = name == "pO2"
        norms = [norm(name, fractions if common_scale else (k,)) for k in fractions]
        bands = {}
        for row, idx_mu in enumerate(SAMPLES):
            axes = blocks[row, col].subplots(len(FIELD_MODELS), len(fractions), squeeze=False)
            for i, (model, model_label) in enumerate(FIELD_MODELS):
                for j, k in enumerate(fractions):
                    values = np.clip(planes[idx_mu, name, model, k], norms[j].vmin, norms[j].vmax)  # DRE pO2 slightly below 0
                    bands[j] = contourf_levels(axes[i, j], xs, ys, values, group.cmap, norms[j])
                    axes[i, j].set_aspect("equal")
                    axes[i, j].set_xticks([])
                    axes[i, j].set_yticks([])
                    axes[i, j].set_frame_on(False)
                    if row == 0 and i == 0:
                        title = "before RT" if k == 0 else f"fraction {k}"
                        if j == middle_column:
                            title = f"{group.label}\n{title}"
                        axes[i, j].set_title(title, linespacing=1.8)
                if col == 0:
                    axes[i, 0].set_ylabel(model_label)
            if col == 0:
                blocks[row, col].supylabel(f"pruning ${manifest[idx_mu]['pruning_percent']}\\%$")
        if common_scale:
            colorbar = blocks[-1, col].colorbar(
                bands[0], ax=axes, location="bottom", shrink=0.9, aspect=36, pad=0.02
            )
            colorbar.set_label(group.label)
            colorbars.append(colorbar)
            continue
        for j in range(len(fractions)):
            colorbar = blocks[-1, col].colorbar(
                bands[j], ax=axes[:, j], location="bottom", shrink=0.9, aspect=12, pad=0.02
            )
            if j == middle_column:
                colorbar.set_label(group.label)
            colorbars.append(colorbar)
    label_level_edges(fig, colorbars)
    fig.savefig(file_name, bbox_inches="tight", pad_inches=0.01, dpi=300)
    plt.close(fig)


def curves_of_the_seeds(errors):
    return [errors.mean(axis=1)] + [np.percentile(errors, q, axis=1) for q in (95, 75, 25, 5)]


def upper_band(curve):
    return curve.mean(axis=0) + curve.std(axis=0, ddof=1)


def limit_above_p95(bands):
    top = upper_band(bands[1])
    x = 1.1 * top[np.isfinite(top)].max()
    power = 10 ** np.floor(np.log10(x))
    return np.ceil(2 * x / power) / 2 * power


def plot_errors_in_time(file_name, bands, y_label, y_lim, reference=None):
    fractions = np.arange(data.NUMBER_OF_FRACTIONS + 1.0)
    fig, ax = plt.subplots()
    for band, style in zip(bands, ("mean", "P95", "P75", "P25", "P5")):
        mean, std = band.mean(axis=0), band.std(axis=0, ddof=1)
        ax.fill_between(fractions, mean - std, mean + std, color=STYLES[style]["color"], alpha=0.2, linewidth=0)
    for band, style in zip(bands, ("mean", "P95", "P75", "P25", "P5")):
        ax.plot(fractions, band.mean(axis=0), **STYLES[style], marker="")
    if reference is None:
        ax.set_ylim(bottom=0, top=y_lim)
    else:
        ax.plot(fractions, reference, **STYLES["reference"], marker="")
        ax.set_yscale("log")
        lowest = bands[-1].mean(axis=0)
        y_low = np.min(lowest[np.isfinite(lowest) & (lowest > 0)])
        ax.set_ylim(bottom=10 ** np.floor(np.log10(y_low)), top=y_lim)
    ax.set_xlabel("fraction", fontsize=24)
    ax.set_ylabel(y_label, fontsize=24)
    ax.set_xticks(np.arange(0.0, data.NUMBER_OF_FRACTIONS + 1, 5))
    ax.grid(linestyle="--", alpha=0.5)
    fig.savefig(file_name, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def draw_errors():
    errors = [dict(np.load(data.RESULTS / f"dre_seed{seed}" / "errors.npz")) for seed in SEEDS]
    bands = {
        key: curves_of_the_seeds(np.stack([e[f"test_{key}"] for e in errors]))
        for key in ("log10", "relative", "absolute")
    }
    bands["relative"] = [100 * curve for curve in bands["relative"]]
    volumes = data.volumes()
    sf = 10.0 ** data.load_runs("test")[0][..., : volumes.size]
    sf_rms = statistics(np.sqrt(sf**2 @ (volumes / volumes.sum())))[0]

    plot_errors_in_time(
        FIGURES / "case_3_err_log10_SF.pdf",
        bands["log10"],
        r"$\epsilon_\text{test}$ [decades]",
        limit_above_p95(bands["log10"]),
    )
    plot_errors_in_time(
        FIGURES / "case_3_err_SF.pdf",
        bands["relative"],
        r"$\epsilon_\text{test}^\text{rel}$ [\%]",
        limit_above_p95(bands["relative"]),
    )
    y_lim = 10 ** np.ceil(np.log10(max(np.max(upper_band(bands["absolute"][1])), np.max(sf_rms))))
    plot_errors_in_time(
        FIGURES / "case_3_err_SF_abs.pdf",
        bands["absolute"],
        r"$\epsilon_\text{test}^\text{abs}$",
        y_lim,
        reference=sf_rms,
    )

    labels = ["mean", "P95", "P75", "P25", "P5", REFERENCE_LABEL + " of the FOM"]
    fig = plt.figure()
    fig.legend(
        [matplotlib.lines.Line2D([], [], **style) for style in STYLES.values()],
        labels,
        fontsize=24,
        loc="center",
        ncol=len(labels),
    )
    fig.savefig(FIGURES / "case_3_err_label_hor.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_losses():
    history = np.load(data.RESULTS / "dre_seed0" / "history.npz")
    training, validation = history["training"][::10], history["validation"]
    epochs = 10 * np.arange(len(training))
    number_of_epochs = len(history["training"])
    losses = (
        (r"$\mathscr{N}^1$", [0, 0, 0]),
        (r"$\mathscr{N}^2$", [0.5, 0.7, 0]),
        (r"$\mathscr{N}^\text{reg}$", [0.2, 0.6, 1]),
    )
    fig, ax = plt.subplots()
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontsize(18)
    for i, (name, color) in enumerate(losses):
        ax.plot(epochs, training[:, i], label="training - " + name, linestyle="--", color=color, marker="")
        ax.plot(epochs, validation[:, i], label="validation - " + name, linestyle="-", color=color, marker="")
    ax.set_xticks([0, number_of_epochs // 2, number_of_epochs])
    ax.set_yscale("log")
    ax.set_xlabel("epochs", fontsize=18)
    ax.grid(linestyle="--", alpha=0.5)
    fig.savefig(FIGURES / "case_3_loss_components_double.pdf", dpi=150, bbox_inches="tight", pad_inches=0.2)
    handles, labels = ax.get_legend_handles_labels()
    plt.close(fig)

    fig = plt.figure()
    fig.legend(handles, labels, fontsize=18, loc="center", ncol=len(losses))
    fig.savefig(FIGURES / "case_3_loss_components_label_double.pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


with latex_style(9):
    draw_domain(FIGURES / "case_3_domain_3d.pdf")
    draw_fields(FIGURES / "case_3_fields.pdf")
with latex_style(24, ("bm", "amsmath")), plt.rc_context({"axes.linewidth": 1.5}):
    draw_errors()
with latex_style(24, ("bm", "amsmath", "mathrsfs")), plt.rc_context({"axes.linewidth": 1.5}):
    draw_losses()
