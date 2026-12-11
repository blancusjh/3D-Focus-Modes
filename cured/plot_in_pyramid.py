import numpy as np
import matplotlib.pyplot as plt


def plot_in_pyramid(
    modes,
    Lmax,
    extent,
    suptitle,
    cmap="RdBu_r",
    xlabel="x",
    ylabel="z",
    save_path=None,
    show=True,
):
    """Plot (l, m, U) mode maps in a centered pyramid layout."""
    nrows = Lmax + 1
    ncols = 2 * Lmax + 1
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(2.5 * ncols, 2.5 * nrows), constrained_layout=True
    )

    if nrows == 1:
        axes = np.array([axes])

    for ax in axes.flat:
        ax.axis("off")

    modes_by_l = {}
    for l, m, U in modes:
        modes_by_l.setdefault(l, []).append((m, U))

    for l in range(Lmax + 1):
        row = sorted(modes_by_l.get(l, []), key=lambda item: item[0])
        start_col = Lmax - l
        for i, (m, U) in enumerate(row):
            ax = axes[l, start_col + i]
            vmax = np.max(np.abs(U)) + 1e-14
            ax.imshow(
                U,
                extent=[-extent, extent, -extent, extent],
                origin="lower",
                cmap=cmap,
                vmin=-vmax,
                vmax=vmax,
                interpolation="bilinear",
            )
            ax.set_title(rf"$\ell={l},\,m={m}$", fontsize=10)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_aspect("equal")
            ax.axis("on")

    fig.suptitle(suptitle, fontsize=14)
    if save_path is not None:
        fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    else:
        plt.close(fig)
