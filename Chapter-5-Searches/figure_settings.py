"""Figure style of the notebooks: TealRose colours and Physical Review sizes."""

import pylab
from palettable.cartocolors.diverging import TealRose_7

__all__ = ["PHI", "TEALROSE", "TEALROSE_COLORMAP", "new_rcParams"]

PHI = 1.618033988749895
TEALROSE = TealRose_7.mpl_colors
TEALROSE_COLORMAP = TealRose_7.mpl_colormap


def new_rcParams(width="column", aspect_ratio=PHI):
    """The rcParams of a figure that is one ``column`` or one ``page`` wide."""
    scale_factor = 2
    if width == "column":
        fig_width_pt, font_size = scale_factor * 246.0, scale_factor * 7.96
    else:
        fig_width_pt, font_size = scale_factor * 510.0, scale_factor * 9
    fig_width = fig_width_pt / 72.27
    return {
        "figure.figsize": (fig_width, fig_width / aspect_ratio),
        "font.size": font_size,
        "text.usetex": False,
        "axes.labelsize": "medium",
        "font.family": "stixgeneral",
        "mathtext.fontset": "stix",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "legend.fontsize": "medium",
        "legend.handlelength": 1.5,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.color": "#bbbbbb",
        "axes.linewidth": 1.0,
        "axes.prop_cycle": pylab.cycler(color=TEALROSE),
    }
