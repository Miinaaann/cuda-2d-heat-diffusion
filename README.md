# CUDA C++ 2D Heat Diffusion Simulation (CPU vs GPU Benchmark)

![CUDA](https://img.shields.io/badge/CUDA-C%2B%2B-76B900?style=flat-square&logo=nvidia&logoColor=white)
![GPU](https://img.shields.io/badge/Tested%20On-NVIDIA%20L4%20(SM%208.9)-76B900?style=flat-square)
![Speedup](https://img.shields.io/badge/Speedup-222.01x%20(Kernel)-orange?style=flat-square)
![Stencil](https://img.shields.io/badge/Method-5--Point%20Stencil%20PDE-blue?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

A GPU-accelerated **2D Heat Diffusion PDE simulation** implemented in **CUDA C++** using an explicit **5-Point Stencil** finite-difference solver (`512 × 512` grid over `10,000` time steps), benchmarking three execution strategies:

1. **CPU Serial** (`std::swap` double-buffering baseline)
2. **CUDA Global Memory** (`const float * __restrict__` read-only cache path, `16 × 16` thread blocks / `32 × 32` grid)
3. **CUDA Shared Memory** (tiled `16 × 16` + 1-cell halo padding with `__syncthreads()`)

---

## Simulation Parameters

| Parameter | Configuration |
| :--- | :--- |
| **Grid Resolution (`NX × NY`)** | `512 × 512` (`262,144` total cells; `260,100` interior cells) |
| **Time Steps (`STEPS`)** | `10,000` iterations (~2.601 billion stencil evaluations) |
| **Thermal Diffusivity (`ALPHA`)** | `0.20` (satisfies 2D explicit stability criterion $\alpha \le 0.25$) |
| **Heat Source & Boundary** | Constant `100.0 °C` circular source (`radius = 30` at `(256, 256)`), initial & Dirichlet boundary `20.0 °C` |
| **CUDA Thread Layout** | Block `16 × 16` (`256` threads / `8` warps) · Grid `32 × 32` (`1,024` blocks) |

---

## Benchmark Results (NVIDIA L4 — Ada Lovelace / SM 8.9)

Measured on **NVIDIA L4** (`58` SMs, `22.03 GB` VRAM, `48 MB` L2 cache, CUDA `13.0`, compiled with `nvcc -O2 -arch=native`):

| Execution Mode | Kernel Time | Total Time (incl. H2D/D2H) | Speedup vs CPU | Validation (`Tol 1e-3`) |
| :--- | :---: | :---: | :---: | :--- |
| **CPU Serial** | — | `7,620.977 ms` | `1.00×` | Reference baseline |
| **GPU Global Memory** | **`34.327 ms`** | **`36.441 ms`** | **`222.01×`** (Kernel) / `209.13×` (Total) | `0` errors (`Max Error = 1.144409e-05`) |
| **GPU Shared Memory** | `48.963 ms` | `50.406 ms` | `155.65×` (Kernel) / `151.19×` (Total) | `0` errors (`Max Error = 1.144409e-05`) |

- **Physical Sanity Check**: Center `(256, 256)` stays at `100.0000 °C`, while sample `(256, 306)` outside the source radius rises from `20.00 °C` to `67.9367 °C`.
- **Why Global Memory (`34.3 ms`) Outperforms Shared Memory (`49.0 ms`) on L4**: A `512 × 512` `float32` grid occupies only `~1 MB`, fitting completely inside the Ada Lovelace **48 MB L2 cache**. With `__restrict__` read-only caching, Global Memory enjoys full L2 residency without the conditional halo-loading branches and `__syncthreads()` barrier overhead of tiled Shared Memory.

---

## Thermal Diffusion Heatmap (`t = 0` vs `t = 10,000`)

![2D Heat Diffusion Heatmap](assets/heat_diffusion_heatmap.png)

---

## Repository Structure

```text
cuda-2d-heat-diffusion/
├── src/
│   └── heat_diffusion_2d.cu        # CPU Serial + CUDA Global & Shared Memory solver
├── scripts/
│   └── plot_heatmap.py             # Generates 2D heatmap comparison from binary grid dumps
├── notebooks/
│   └── heat_diffusion_2d.ipynb     # Interactive notebook with NVIDIA L4 outputs & analysis
├── assets/
│   └── heat_diffusion_heatmap.png  # Rendered t=0 vs t=10000 heatmap visualization
├── LICENSE
└── README.md
```

---

## Build & Run

1. **Compile and Run CUDA Benchmark** (outputs `heat_init.bin` and `heat_final.bin`):
   ```bash
   nvcc -O2 -arch=native -o heat_diffusion_2d src/heat_diffusion_2d.cu
   ./heat_diffusion_2d
   ```
2. **Generate Heatmap Visualization**:
   ```bash
   python scripts/plot_heatmap.py
   ```
   Or open [`notebooks/heat_diffusion_2d.ipynb`](notebooks/heat_diffusion_2d.ipynb) directly in Google Colab with a GPU runtime.

---

## Authors & Credits

- **Muhammad Minanur Rohman**
- **Samuel Fransjemima**
- **Daniel Jalayar Ananda**

## License

Licensed under the [MIT License](LICENSE).
