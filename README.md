# Kolmogorov Flow: 2D Pseudo-Spectral Navier–Stokes Solver

This is 2D incompressible Navier–Stokes solver written in python for doubly periodic, sinusoidally forced Kolmogorov flow. It runs on the GPU with CuPy or on the CPU with NumPy, using the same code, and can show the vorticity field live or save it as an animation/video.

## Method

- Fourier pseudo-spectral discretisation in space, with 2/3-rule dealiasing
- Classical RK4 time stepping, with an adaptive $\Delta t$ set by a CFL condition
- Initial condition: the laminar Kolmogorov profile plus band-limited random seeded noise

## Requirements

- Python ≥ 3.10, NumPy, SciPy, Matplotlib
- **GPU (optional):** a NVIDIA GPU and CuPy
- **Video (optional):** ffmpeg, either on your PATH or via `imageio-ffmpeg`. Without it, the output is saved as a GIF.

```bash
# Required
pip install matplotlib
pip install numpy
pip install scipy

# Optional for Running on Nvidia GPU
pip install cupy
# If you already have Cuda Toolkit
conda install -c conda-forge cupy cuda-version=<your version>

# Optional for Saving Animations to Disk
pip install imageio-ffmpeg
```

Set `cuda-version` to the "CUDA Version" that `nvidia-smi` reports for your driver, or to an older version. Leave out `cupy` and `cuda-version` for a CPU-only install. The only major difference on GPU runs is the computation speed.

## Usage

Edit the `PARAMETERS` block at the top of `kolsim_animation.py`, then run:

```bash
python kolsim_animation.py
```

## Notes

- With classical RK4 and spectral derivatives, CFL ≲ 1 is required, 0.5 is safe choice if using single precision.
- Double precision should only be used if you have a GPU without hardware support for f64 and want an even greater speedup.
- Single and double precision runs agree closely early on. As the flow develops they separate over time there may be variance.
- GPU runs may be slightly non-determenistic, however statistical convergence should remain the same over enough time.
