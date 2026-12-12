# Author: jcsnyds
# Version 1.2
# Last Updated: 12/12/2026

# MIT License

# 2D forced Navier-Stokes, pseudo-spectral with RK4 time stepping
# Runs on GPU (CuPy) or CPU (NumPy)

import os
import numpy as np

# --- Run options
BACKEND     = "auto"    # "auto" (GPU if it works, else CPU) | "cupy" | "numpy"
PRECISION   = "single"  # "double" (float64) | "single"
OUTPUT      = "live"    # "live" (live animation) | "save" (file only) | "both"
COLOR_SCALE = "fixed"   # "fixed" (+/- color_factor*U*n_f) | "auto" (rescale each frame)

# --- Physics
N     = 256     # Grid Points Per side
nu    = 5e-3     # viscosity
amp   = 0.1      # forcing amplitude
alpha = 0.0      # Ekman Drag
n_f   = 4        # forcing wavenumber
seed  = 0        # random seed for the initial perturbation
noise_level = 0.1  # perturbation size relative to the base flow

# --- Time stepping
t_end = 50.0
CFL   = 0.5

plot_every   = 1 
color_factor = 1.2
cmap         = "RdBu"
fig_size     = (6, 5.5)
save_path    = "vorticity.mp4"
fps          = 30
bitrate      = 2400
ffmpeg_path  = None



BACKEND, PRECISION, OUTPUT, COLOR_SCALE = (s.lower() for s in
                                           (BACKEND, PRECISION, OUTPUT, COLOR_SCALE))
if OUTPUT not in ("live", "save", "both"):
    raise ValueError(f"OUTPUT must be 'live', 'save' or 'both', got {OUTPUT!r}")
if COLOR_SCALE not in ("fixed", "auto"):
    raise ValueError(f"COLOR_SCALE must be 'fixed' or 'auto', got {COLOR_SCALE!r}")

import matplotlib
if OUTPUT == "save":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter

if PRECISION in ("double", "float64", "fp64"):
    RDT, CDT = np.float64, np.complex128
elif PRECISION in ("single", "float32", "fp32"):
    RDT, CDT = np.float32, np.complex64
else:
    raise ValueError(f"PRECISION must be 'double' or 'single', got {PRECISION!r}")


def _select_backend(name):
    if name in ("auto", "cupy"):
        try:
            import cupy
            import cupyx.scipy.fft as cufft
            a = cupy.arange(8, dtype=cupy.float64) * 0.5
            float(cufft.fft2(a.reshape(2, 4)).real.sum())
            cupy.cuda.Device().synchronize()
            return cupy, cufft, "cupy"
        except Exception as err:
            if name == "cupy":
                raise RuntimeError(f"CuPy backend requested but unavailable: {err}")
            print(f"CuPy unavailable ({type(err).__name__}: {str(err).splitlines()[0]})"
                  " -> falling back to NumPy")
    try:
        import scipy.fft as sfft
        from functools import partial

        class _SciPyFFT:
            fft2 = staticmethod(partial(sfft.fft2, workers=-1))
            ifft2 = staticmethod(partial(sfft.ifft2, workers=-1))
            fftfreq = staticmethod(sfft.fftfreq)
        return np, _SciPyFFT, "numpy (scipy.fft)"
    except ImportError:
        return np, np.fft, "numpy (numpy.fft)"


xp, _fft, backend_name = _select_backend(BACKEND)
print(f"Backend: {backend_name}, precision: {np.dtype(RDT).name}/{np.dtype(CDT).name}")


def fft2(a):
    return _fft.fft2(a).astype(CDT, copy=False)


def ifft2(a):
    return _fft.ifft2(a).astype(CDT, copy=False)


def to_cpu(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


L = 2.0 * np.pi
dx = L / N
x = xp.arange(N, dtype=RDT) * RDT(dx)
X, Y = xp.meshgrid(x, x)

k = xp.asarray(np.fft.fftfreq(N, d=1.0 / N), dtype=RDT)
KX, KY = xp.meshgrid(k, k)
K2 = KX**2 + KY**2
K2_safe = xp.where(K2 == 0.0, 1.0, K2)

k_cut = N / 3
mask = (xp.abs(KX) <= k_cut) & (xp.abs(KY) <= k_cut)

U = amp / (nu * n_f**2)
print(f"U = {U:.2f}, Re = {U / (nu * n_f):.0f}")

w_fixed = color_factor * U * n_f

F_hat = fft2(-amp * n_f * xp.cos(n_f * Y))


iKX = 1j * KX
iKY = 1j * KY
lin = nu * K2 + alpha


def velocity(w_hat):
    psi_hat = w_hat / K2_safe
    u = ifft2(iKY * psi_hat).real
    v = ifft2(-iKX * psi_hat).real
    return u, v


def dw_hat_dt(w_hat):
    u, v = velocity(w_hat)
    dw_dx = ifft2(iKX * w_hat).real
    dw_dy = ifft2(iKY * w_hat).real
    advection_hat = fft2(u * dw_dx + v * dw_dy) * mask
    return -advection_hat - lin * w_hat + F_hat


def rungekutta_4(w_hat, dt):
    k1 = dw_hat_dt(w_hat)
    k2 = dw_hat_dt(w_hat + 0.5 * dt * k1)
    k3 = dw_hat_dt(w_hat + 0.5 * dt * k2)
    k4 = dw_hat_dt(w_hat + dt * k3)
    return (w_hat + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)) * mask


def step_solver(w_hat, t):
    u, v = velocity(w_hat)
    u_max = float(xp.maximum(xp.abs(u).max(), xp.abs(v).max()))
    dt = min(CFL * dx / u_max, t_end - t)
    w_hat = rungekutta_4(w_hat, dt)
    t += dt
    return w_hat, t, dt, u, v


rng = np.random.default_rng(seed)
white = xp.asarray(rng.standard_normal((N, N)), dtype=RDT)
noise_hat = fft2(white) * mask * xp.exp(-K2 / 20.0)
noise = ifft2(noise_hat).real
noise = noise / xp.abs(noise).max()

w0 = -U * n_f * xp.cos(n_f * Y) + noise_level * U * n_f * noise
w_hat = fft2(w0) * mask
w_hat[0, 0] = 0.0
t = 0.0
step = 0

w_init = ifft2(w_hat).real
w_lim = w_fixed if COLOR_SCALE == "fixed" else max(float(xp.abs(w_init).max()), 1e-12)


fig, ax = plt.subplots(figsize=fig_size)
image = ax.imshow(to_cpu(w_init), origin="lower", extent=[0, L, 0, L],
                  cmap=cmap, vmin=-w_lim, vmax=w_lim)
fig.colorbar(image, label="vorticity")
ax.set_xlabel("x")
ax.set_ylabel("y")
title = ax.set_title(f"t = {t:.2f}")


import time

_live_window = False
_stop = False


def _keep_gui_alive():
    global _stop, _last_gui
    if not _live_window:
        return
    now = time.perf_counter()
    if now - _last_gui < 0.1:
        return
    _last_gui = now
    if not plt.fignum_exists(fig.number):
        _stop = True
        return
    fig.canvas.flush_events()


_last_gui = 0.0


def frame_generator():
    global w_hat, t, step
    t_wall = time.perf_counter()
    while t < t_end - 1e-12 and not _stop:
        w_hat, t, dt, u, v = step_solver(w_hat, t)
        step += 1
        _keep_gui_alive()
        if step % plot_every == 0 or t >= t_end - 1e-12:
            w_cur = ifft2(w_hat).real
            lim = max(float(xp.abs(w_cur).max()), 1e-12)
            energy = 0.5 * float(xp.mean(u**2 + v**2))
            now = time.perf_counter()
            print(f"step {step:6d}  t = {t:7.3f}  dt = {dt:.2e}  "
                  f"energy = {energy:.4f}  ({now - t_wall:.2f} s/frame)")
            t_wall = now
            yield to_cpu(w_cur), lim, t


def update(frame_data):
    data, lim, t_cur = frame_data
    image.set_data(data)
    if COLOR_SCALE != "fixed":
        image.set_clim(-lim, lim)
    title.set_text(f"t = {t_cur:.2f}")
    return image, title


def _find_ffmpeg():
    import shutil
    candidates = [ffmpeg_path, shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def _make_writer(path):
    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe:
        plt.rcParams["animation.ffmpeg_path"] = ffmpeg_exe
        print(f"Using ffmpeg: {ffmpeg_exe}")
        return FFMpegWriter(fps=fps, bitrate=bitrate,
                            extra_args=["-pix_fmt", "yuv420p"]), path
    print("ffmpeg not found, writing gif instead")
    return PillowWriter(fps=fps), os.path.splitext(path)[0] + ".gif"


def run():
    live = OUTPUT in ("live", "both")
    save = OUTPUT in ("save", "both")

    global _live_window
    if live:
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()
        _live_window = True

    from contextlib import nullcontext
    if save:
        writer, out_path = _make_writer(save_path)
        ctx = writer.saving(fig, out_path, dpi=fig.dpi)
    else:
        writer, out_path, ctx = None, None, nullcontext()

    with ctx:
        if save:
            writer.grab_frame()
        for frame in frame_generator():
            update(frame)
            if save:
                writer.grab_frame()
            if live:
                if _stop or not plt.fignum_exists(fig.number):
                    print("Window closed, stopping.")
                    break
                fig.canvas.draw()
                fig.canvas.flush_events()
        if _stop:
            print("Window closed, stopping.")

    if save:
        print(f"Saved {os.path.abspath(out_path)}")
    if live and plt.fignum_exists(fig.number):
        plt.ioff()
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run()
