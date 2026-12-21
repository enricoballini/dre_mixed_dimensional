import math
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXT_WIDTH_IN = 6.69

COLOR_LEVELS = 10


@dataclass(frozen=True)
class ColorGroup:
    cmap: str
    label: str
    value_range: tuple = (None, None)

ROUND_WIDTHS = (1.0, 1.2, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)


def level_range(low, high, fixed=(None, None), n_levels=COLOR_LEVELS):
    fixed_low, fixed_high = fixed
    low = low if fixed_low is None else fixed_low
    high = high if fixed_high is None else fixed_high
    if fixed_low is not None and fixed_high is not None:
        return [low, high]
    span = max(high - low, 1e-12)
    tol = 1e-9 * span
    exponent = math.floor(math.log10(span / n_levels))
    for power in (exponent, exponent + 1):
        for width in (w * 10.0**power for w in ROUND_WIDTHS):
            if fixed_high is not None:
                bounds = [fixed_high - n_levels * width, fixed_high]
            elif fixed_low is not None:
                bounds = [fixed_low, fixed_low + n_levels * width]
            else:
                start = math.floor((low + tol) / width) * width
                bounds = [start, start + n_levels * width]
            if bounds[0] <= low + tol and bounds[1] >= high - tol:
                return [round(bound, 12) for bound in bounds]
    raise AssertionError("no round width found")


def level_cmap(name):
    return matplotlib.colormaps[name].resampled(COLOR_LEVELS)


def level_norm(low, high, fixed=(None, None)):
    return matplotlib.colors.Normalize(*level_range(low, high, fixed))


def level_edges(norm):
    return np.linspace(norm.vmin, norm.vmax, COLOR_LEVELS + 1)


def contourf_levels(ax, xs, ys, values, cmap, norm, **kwargs):
    bands = ax.contourf(
        xs,
        ys,
        values,
        levels=level_edges(norm),
        cmap=level_cmap(cmap),
        norm=norm,
        **kwargs,
    )
    bands.set_edgecolor("face")
    bands.set_linewidth(0.3)
    return bands


ROUND_SPACINGS = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def round_labels(labels):
    if len(labels) < 2:
        return False
    spacing = labels[1] - labels[0]
    mantissa = spacing / 10.0 ** np.floor(np.log10(spacing))
    ratios = labels / spacing
    return np.isclose(mantissa, ROUND_SPACINGS).any() and np.allclose(
        ratios, np.round(ratios), rtol=0.0, atol=1e-6
    )


def label_level_edges(fig, colorbars):
    fig.draw_without_rendering()
    for colorbar in colorbars:
        box = colorbar.ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        vertical = colorbar.orientation == "vertical"
        length_in, label_in = (box.height, 0.2) if vertical else (box.width, 0.35)
        max_labels = max(2, int(length_in / label_in))
        edges = level_edges(colorbar.norm)
        candidates = [
            edges[offset::step]
            for step in range(1, COLOR_LEVELS + 1)
            if COLOR_LEVELS % step == 0
            for offset in range(step)
            if len(edges[offset::step]) <= max_labels
        ]

        def key(labels):
            at_ends = np.isclose(labels[:, None], edges[[0, -1]]).any(axis=1).sum()
            return (not round_labels(labels), -len(labels), at_ends)

        colorbar.set_ticks(min(candidates, key=key))


def draw_colorbar(file_name, group, value_range, length_in, vertical=False, extend="neither"):
    plt.rc("text", usetex=True)
    plt.rc("font", family="serif", size=9)
    fig = plt.figure(figsize=(0.12, length_in) if vertical else (length_in, 0.12))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    mappable = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(*value_range), cmap=level_cmap(group.cmap)
    )
    colorbar = fig.colorbar(
        mappable,
        cax=ax,
        orientation="vertical" if vertical else "horizontal",
        extend=extend,
    )
    colorbar.set_label(group.label)
    label_level_edges(fig, [colorbar])
    fig.savefig(file_name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
