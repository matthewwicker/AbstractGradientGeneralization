# %%
import matplotlib.pyplot as plt
import numpy as np

import script_utils


# %%

subplots = (1, 1)

fig, axs = plt.subplots(*subplots, layout="tight", dpi=300)
ks = np.arange(0, 50)

beta = 0.01
k_star = 16
lw = 1.5
color = script_utils.colours["red"]
axs.plot(ks[k_star:], np.exp(-beta * ks[k_star:]), lw=lw, color=color)
axs.vlines(k_star, ymin=0, ymax=np.exp(-beta * k_star), lw=lw, color=color)
axs.plot(
    ks[: k_star + 1],
    np.zeros_like(ks[: k_star + 1]),
    lw=lw,
    color=color,
)
axs.text(
    0.5,
    0.20,
    r"$\text{LS}(\mathcal{T}^{\  p}_{k}, x)\exp(-\beta k)$",
    color=color,
    transform=axs.transAxes,
)
axs.set_xlabel(r"$k$")

color = script_utils.colours["green"]
axs.vlines(k_star, ymin=0, ymax=1, color=color, linestyle=":", label=r"$\text{LS}(\mathcal{T}^\star_{k}, x)$")
axs.plot(ks[k_star:], np.ones_like(ks[k_star:]), color=color, linestyle=":")
axs.plot(ks[: k_star + 1], np.zeros_like(ks[: k_star + 1]), color=color, linestyle=":")
axs.text(0.6, 0.7, r"$\text{LS}(\mathcal{T}^{\ p}_{k}, x)$", color=color, transform=axs.transAxes)

color = script_utils.colours["blue"]
axs.plot(ks, np.exp(-beta * ks), color=color, linestyle=":", label=r"$\exp(-\beta k)$")
axs.text(0.05, 0.85, r"$\exp(-\beta k)$", color=color, transform=axs.transAxes)

axs.set_xticks([k_star])
axs.set_xticklabels([r"$k^\star$"])
axs.hlines(np.exp(-beta * k_star), xmin=0, xmax=k_star, color=script_utils.colours["grey"], linestyle=":", alpha=0.5)
axs.tick_params("both", color="black", reset=True, top=False, right=False)
axs.tick_params(axis="both", which="both", length=0)
axs.set_ylim(-0.05, 1.2)
axs.set_xlim(0, 49)
axs.set_yticks([0, np.exp(-beta * k_star), 1])
axs.set_yticklabels(["0", r"$\bar{S}^{\beta}_{\mathcal{D}}(x)$", "1"])


script_utils.apply_figure_size(fig, script_utils.set_size(0.45, subplots, shrink_height=0.8), dpi=300)
_, _, _, fig_dir = script_utils.make_dirs()
plt.savefig(f"{fig_dir}/appendix_smooth_sens.pdf", dpi=300)

# %%
