# Mandelbrot — Arbitrary-Precision Fractal Explorer

A fast, zero-build, arbitrary-precision Mandelbrot fractal explorer built with **WebGL2** and **Web Workers**, formatted to host directly from `main` via **GitHub Pages**.

## Architecture & Optimizations

### Split CPU + GPU Pipeline
- **CPU Web Worker (`src/worker/orbitWorker.js`)**
  - **Arbitrary-Precision Fixed-Point (`src/math/bigfixed.js`)**: Dynamic-precision `BigInt` fixed-point arithmetic scaling automatically with zoom depth ($96\text{-bit} \to 1000\text{+-bit}$) using **2-multiply complex squaring** (`Re = (x+y)(x-y)`, `Im = 2xy`).
  - **Newton-Raphson Period Finding**: Atom-domain ball-arithmetic search combined with arbitrary-precision Newton-Raphson refinement ($c_{k+1} = c_k - z_p(c_k)/dz_p(c_k)$) to locate deep periodic nuclei for optimal reference orbits.
  - **Bilinear Approximation (BLA) Tree**: Constructs a power-of-2 binary tree of linear approximations ($\delta_{m+L} \approx A\delta_m + B\Delta c$) with viewport-bounded validity radii in extended-exponent `FloatExp`, enabling GPU threads to skip up to thousands of iterations in a single step.
- **WebGL2 GPU Compute & Shading (`src/gpu/shaders.js`, `src/gpu/renderer.js`)**
  - **Fast Shallow Path (`zoom < 2,000×`)**: Direct GPU evaluation with analytical **cardioid & period-2 bulb** early interior bailout, **3-multiply complex squaring**, and **Brent's periodicity/cycle detection**.
  - **Deep Arbitrary-Precision Path (`zoom >= 2,000×` up to `10^1000+`)**: Full perturbation theory with **Zhuoran single-reference automatic rebasing** (glitch-free), **BLA binary-tree iteration skipping**, and IEEE-754 bit-manipulated **`FloatExp2`** (mantissa + integer exponent) to eliminate `float32` exponent underflow past $10^{38}$.

### Responsive Navigation & Live Progressive Rendering
- **Viewport Caching & Pan Pixel Reuse**: Active pan/zoom gestures transform the cached viewport snapshot at 60 FPS with zero blanking. On pan release, a GPU reprojection pass copies all overlapping completed pixels straight into the new buffer so only newly exposed edges compute.
- **Even-Distribution Bayer Progressive Grid**: Partitions the screen into an 8×8 Bayer sub-grid atlas (`8×8 → 4×4 → 2×2 → 1×1 → SSAA`), delivering an immediate full-color, gap-free low-resolution image while smoothly increasing pixel density with zero duplicate pixel work.
- **Live Divergence Streaming**: Time-budgeted ping-pong MRT state textures (`RGBA32F` + `RGBA32I`) update the screen every frame as pixels reach divergence, paired with asynchronous WebGL2 `ANY_SAMPLES_PASSED_CONSERVATIVE` occlusion queries for zero-stall tier advancement.

### Shader & Gradient Customization
- **Interactive Gradient Editor**: Click the gradient bar to add handles, drag handles horizontally, edit stop colors/positions, delete/reverse/randomize stops, and toggle smooth vs. linear interpolation.
- **9 Curated Presets**, **Gradient Scale & Offset** (with optional live cycle animation), **Log / Sqrt / Linear** mapping curves, **Cyclic / Mirror** wrap modes, **3D Blinn-Phong Relief Shading**, and **Interior Color**.
- **Explorer Controls**: Max iterations (with auto-scaling), Resolution scale (`0.5×`–`2×`), progressive **SSAA** (`Off`, `2×2`, `4×4`), curated deep bookmarks up to `10^60`, arbitrary-precision coordinate jump/copy, shareable URL hashes, and PNG export.

## Hosting on GitHub Pages
This repository requires **no build step** and uses relative paths with standard static ES modules:
1. Push to the `main` branch.
2. In your GitHub repository, open **Settings → Pages**.
3. Under **Build and deployment**, select **Deploy from a branch**, choose `main` and `/ (root)`, and save.
