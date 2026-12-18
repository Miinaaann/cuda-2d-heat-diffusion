import math
import numpy as np
import matplotlib.pyplot as plt

# 1. Baca data grid awal & akhir dari binary float32
init_raw = np.fromfile("heat_init.bin", dtype=np.float32)
final_raw = np.fromfile("heat_final.bin", dtype=np.float32)
grid_n = int(math.isqrt(init_raw.size))

heat_init = init_raw.reshape((grid_n, grid_n))
heat_final = final_raw.reshape((grid_n, grid_n))

# 2. Plot Heatmap Kondisi Awal vs Akhir
fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

axes[0].imshow(heat_init, cmap="inferno", vmin=20.0, vmax=100.0)
axes[0].set_title(f"Kondisi Awal (t = 0) - Grid {grid_n}x{grid_n}")
axes[0].set_xlabel("Kolom (X)")
axes[0].set_ylabel("Baris (Y)")

im1 = axes[1].imshow(heat_final, cmap="inferno", vmin=20.0, vmax=100.0)
axes[1].set_title("Setelah Difusi Panas (t = 10000 steps)")
axes[1].set_xlabel("Kolom (X)")
axes[1].set_ylabel("Baris (Y)")

fig.colorbar(im1, ax=axes, shrink=0.9, label="Suhu (°C)")
fig.suptitle("Simulasi Penyebaran Panas 2D (5-Point Stencil CUDA)", fontsize=13, fontweight="bold")
plt.savefig("heat_diffusion_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
