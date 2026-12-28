# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # OFDM
#
# Orthogonal frequency-division multiplexing (OFDM) sends data on many slow, closely spaced carriers instead of one fast one.
# It's the basis of modern communication standards, such as Wi-Fi, LTE and 5G.
# This notebook builds an OFDM link from scratch, one idea at a time, with plots you can change.
#
# **How to use this notebook:** run all cells once (Run > Run All Cells), then move the sliders. The code is editable, so feel free to experiment.

# %%
# Setup
import sys
# Only in the browser (Pyodide/JupyterLite) must ipywidgets be installed first;
# Colab and a local Jupyter already have it, so nothing is installed there.
if sys.platform == "emscripten" or "pyodide" in sys.modules:
    import piplite
    await piplite.install(["ipywidgets"])
import functools
import warnings
import numpy as np
import matplotlib.pyplot as plt
from ipywidgets import (interact, interactive_output, FloatSlider, IntSlider, Dropdown, Checkbox,
                        HBox, VBox, Label, Layout)
from IPython.display import display


def finish(fig):
    """Show a finished figure (and free it). Under the non-interactive Agg backend just close it."""
    if plt.get_backend().lower() == "agg":
        plt.close(fig)
    else:
        plt.show()


def _noreturn(f):
    """Wrap a plot function for interact(): same signature, but returns None so no return value is printed."""
    def wrapper(*args, **kwargs):
        f(*args, **kwargs)
    return functools.wraps(f)(wrapper)


def spectrum(x, fs):
    """Return (f, X): fft-shifted frequency axis in Hz and X = fftshift(fft(x)) / fs."""
    x = np.asarray(x)
    f = np.fft.fftshift(np.fft.fftfreq(len(x), d=1.0 / fs))
    X = np.fft.fftshift(np.fft.fft(x)) / fs
    return f, X


def _pam_levels(M):
    k = int(round(np.sqrt(M)))
    if k * k != M or M not in (4, 16, 64):
        raise ValueError("M must be 4, 16 or 64")
    return k, np.arange(-(k - 1), k, 2)


def _gray(n):
    return n ^ (n >> 1)


def qam_alphabet(M):
    """Square QAM grid with odd-integer coordinates, not normalised."""
    _, levels = _pam_levels(M)
    return (levels[None, :] + 1j * levels[:, None]).ravel()


def qam_mod(bits, M):
    """Map bits (0/1, length multiple of log2(M)) to Gray-coded QAM symbols."""
    k, levels = _pam_levels(M)
    m = int(np.log2(k))
    bits = np.asarray(bits).reshape(-1, 2 * m)
    weights = 1 << np.arange(m - 1, -1, -1)
    gi = np.dot(bits[:, :m], weights)
    gq = np.dot(bits[:, m:], weights)
    # Gray label g -> level index n with gray(n) == g
    inverse = np.zeros(k, dtype=int)
    for n in range(k):
        inverse[_gray(n)] = n
    return levels[inverse[gi]] + 1j * levels[inverse[gq]]


def qam_demod(symbols, M):
    """Nearest-neighbour decisions, returns a flat array of bits."""
    k, levels = _pam_levels(M)
    m = int(np.log2(k))
    symbols = np.asarray(symbols)

    def to_bits(v):
        n = np.abs(v[:, None] - levels[None, :]).argmin(axis=1)
        g = _gray(n)
        return (g[:, None] >> np.arange(m - 1, -1, -1)) & 1

    return np.hstack([to_bits(symbols.real), to_bits(symbols.imag)]).ravel()


def ofdm_tx(X, n_cp=0):
    """X has shape (n_symbols, n_fft); returns the serialised signal with n_cp prefix samples per symbol."""
    x = np.fft.ifft(np.asarray(X), axis=1)
    if n_cp > 0:
        x = np.hstack([x[:, -n_cp:], x])
    return x.ravel()


def ofdm_rx(y, n_fft, n_cp=0):
    """Inverse of ofdm_tx, returns shape (n_symbols, n_fft)."""
    y = np.asarray(y).reshape(-1, n_fft + n_cp)
    return np.fft.fft(y[:, n_cp:], axis=1)


def run_link(n_fft=64, M=4, snr_db=None, n_cp=0, channel=(1.0,), equalize=False, n_symbols=20, seed=0):
    """Simulate bits -> QAM -> IFFT -> channel (+ noise) -> FFT -> (equaliser) -> QAM -> bits.

    snr_db=None means no noise; otherwise complex white Gaussian noise at that SNR relative to the
    mean power of the transmitted signal. Returns a dict with bits, tx, rx_symbols, bits_hat, ber, evm.
    """
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, n_symbols * n_fft * int(np.log2(M)))
    X = qam_mod(bits, M).reshape(n_symbols, n_fft)
    tx = ofdm_tx(X, n_cp)
    rx = np.convolve(tx, np.asarray(channel))[:len(tx)]
    if snr_db is not None:
        sigma2 = np.mean(np.abs(tx) ** 2) / 10 ** (snr_db / 10)
        noise = rng.standard_normal(len(rx)) + 1j * rng.standard_normal(len(rx))
        rx = rx + np.sqrt(sigma2 / 2) * noise
    rx_symbols = ofdm_rx(rx, n_fft, n_cp)
    if equalize:
        rx_symbols = rx_symbols / np.fft.fft(np.asarray(channel), n_fft)
    bits_hat = qam_demod(rx_symbols.ravel(), M)
    ber = float(np.mean(bits_hat != bits))
    evm = float(np.sqrt(np.mean(np.abs(rx_symbols - X) ** 2) / np.mean(np.abs(X) ** 2)))
    return dict(bits=bits, tx=tx, rx_symbols=rx_symbols, bits_hat=bits_hat, ber=ber, evm=evm)


# %% tags=["hidden-test"]
rng = np.random.default_rng(0)
assert set(qam_alphabet(4)) == {1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j}
for M in (4, 16, 64):
    b = rng.integers(0, 2, 600)
    assert np.array_equal(qam_demod(qam_mod(b, M), M), b)
X = rng.standard_normal((3, 64)) + 1j * rng.standard_normal((3, 64))
np.testing.assert_allclose(ofdm_rx(ofdm_tx(X, 16), 64, 16), X, atol=1e-12)
f, S = spectrum(np.ones(100), 100.0)
assert np.isclose(np.abs(S).max(), 1.0) and np.isclose(f[np.abs(S).argmax()], 0.0)

# %% [markdown]
# ## 1. Why OFDM? The problem with short pulses
#
# A digital signal is a train of pulses, one per symbol. Below, 8 symbols are sent as rectangles of length $T$ seconds using classic 4-PAM (pulse-amplitude modulation):
# every pulse takes one of the four levels $+3, +1, -1, -3$ and so carries 2 bits (Gray-coded: neighbouring levels differ in one bit).
# Multi-level PAM like 4-PAM is used in Ethernet PHYs, for example in automotive and gigabit copper Ethernet.
# The shorter $T$ is, the more symbols we send per second. What does that cost? To answer, we need to look at the signal in frequency.

# %%
def plot_pam(T=1.0):
    levels = np.array([3, 1, -1, -3])
    bits = ("10", "11", "01", "00")
    s = np.array([3, 1, -1, -3, 1, 3, -3, -1])
    edges = T * np.arange(9)
    fig, ax = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    for lv in levels:
        ax.axhline(lv, color="gray", linestyle=":", linewidth=1)
    ax.step(edges, np.append(s, s[-1]), where="post")
    for x0, v in zip(edges[:-1], s):
        ax.text(x0 + T / 2, v + 0.3, bits[int(np.flatnonzero(levels == v)[0])],
                ha="center", va="bottom", fontsize=9)
    ax.annotate("", xy=(edges[1], 4.3), xytext=(edges[0], 4.3),
                arrowprops=dict(arrowstyle="<->"))
    ax.text(T / 2, 4.5, "$T$", ha="center")
    ax.set_xlim(0, edges[-1])
    ax.set_ylim(-4, 5.2)
    ax.set_yticks(levels)
    ax.set_yticklabels(["+3", "+1", "-1", "-3"])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude (V)")
    ax.set_title(f"4-PAM: 8 rectangular pulses with levels +3, +1, -1, -3 (2 bits each), T = {T:g} s")
    ax.grid(True, axis="x")
    finish(fig)


_ = plot_pam()

# %% [markdown]
# Any signal is a sum of sinusoids, and the **spectrum** is the list of those sinusoids with their amplitudes.
# A square wave needs the odd harmonics with amplitudes $\frac{4}{\pi k}$ (k = 1, 3, 5, ...): $x(t) = \frac{4}{\pi}\sum_{k\ \mathrm{odd}} \frac{1}{k}\sin(2\pi k t)$.
# Add more terms and the sum approaches the square wave.

# %%
def plot_fourier_sum(n_terms=5):
    t = np.linspace(0, 2, 1000)
    ks = np.arange(1, 2 * n_terms, 2)
    amps = 4 / (np.pi * ks)
    x = np.sum(amps[:, None] * np.sin(2 * np.pi * ks[:, None] * t[None, :]), axis=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    a1.plot(t, np.sign(np.sin(2 * np.pi * t)), "--", color="gray", label="square wave")
    a1.plot(t, x, label=f"sum of {n_terms} sinusoids")
    a1.set_ylim(-1.9, 1.9)
    a1.set_xlabel("time (s)")
    a1.set_ylabel("amplitude (V)")
    a1.legend(loc="upper right", fontsize=8)
    a1.grid(True)
    a2.stem(ks, amps)
    a2.set_xlim(0, 50)
    a2.set_ylim(0, 1.5)
    a2.set_xlabel("frequency (Hz)")
    a2.set_ylabel("amplitude (V)")
    a2.set_title("spectrum: one line per sinusoid")
    a2.grid(True)
    finish(fig)


_ = plot_fourier_sum()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_fourier_sum),
             n_terms=IntSlider(value=5, min=1, max=25, step=1, continuous_update=False, description="n_terms"))

# %% [markdown]
# Now the spectrum of a single rectangular pulse of length $T$ and height 1, centred at 0:
# $X(f) = T\,\mathrm{sinc}(fT)$ with $\mathrm{sinc}(x) = \frac{\sin(\pi x)}{\pi x}$.
# It has zeros at $f = n/T$, and the main lobe has width $B = 2/T$. Drag the slider and watch the lobe widen when the pulse gets shorter.

# %%
def plot_rect_spectrum(T=1.0):
    fs, n = 100.0, 2**14
    t = (np.arange(n) - n // 2) / fs
    edge = np.abs(t) - T / 2
    x = np.where(edge < -1e-9, 1.0, np.where(edge <= 1e-9, 0.5, 0.0))
    f, X = spectrum(np.fft.ifftshift(x), fs)
    sel = np.abs(f) <= 10
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    a1.plot(t, x)
    a1.set_xlim(-1.5, 1.5)
    a1.set_ylim(-0.1, 1.2)
    a1.set_xlabel("time (s)")
    a1.set_ylabel("amplitude (V)")
    a1.set_title(f"pulse, T = {T:g} s")
    a1.grid(True)
    a2.axvspan(-1 / T, 1 / T, alpha=0.15, label="main lobe")
    a2.plot(f[sel], X.real[sel], label="numerical FFT")
    a2.plot(f[sel], T * np.sinc(f[sel] * T), "--", label=r"$T\,\mathrm{sinc}(fT)$")
    k = np.arange(1, int(np.floor(10 * T + 1e-9)) + 1)
    fn = np.concatenate([k / T, -k / T])
    a2.plot(fn, np.zeros_like(fn), "ro", label=r"zeros at $n/T$")
    a2.set_xlim(-10, 10)
    a2.set_ylim(-0.7, 2.1)
    a2.set_xlabel("frequency (Hz)")
    a2.set_ylabel("amplitude (V s)")
    a2.set_title(f"spectrum, main lobe B = 2/T = {2 / T:.1f} Hz")
    a2.legend(loc="upper right", fontsize=8)
    a2.grid(True)
    finish(fig)


_ = plot_rect_spectrum()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_rect_spectrum),
             T=FloatSlider(value=1.0, min=0.2, max=2.0, step=0.1, continuous_update=False, description="T (s)"))

# %% tags=["hidden-test"]
fs, n = 100.0, 2**14
t = (np.arange(n) - n // 2) / fs
x = np.where(np.abs(t) < 0.5 - 1e-9, 1.0, np.where(np.abs(t) <= 0.5 + 1e-9, 0.5, 0.0))
f, X = spectrum(np.fft.ifftshift(x), fs)
sel = np.abs(f) <= 10
assert np.max(np.abs(X[sel] - 1.0 * np.sinc(f[sel] * 1.0))) < 2e-2
assert np.abs(X[np.argmin(np.abs(f - 1.0))]) < 2e-2

# %% [markdown]
# Halving $T$ doubles the bandwidth. Signalling fast with one carrier needs a wide spectrum, and OFDM avoids exactly that.

# %% tags=["hidden-test"]
with warnings.catch_warnings():
    warnings.simplefilter("error")
    plot_pam()
    for n_terms in (1, 25):
        plot_fourier_sum(n_terms)
    for T in (0.2, 2.0):
        plot_rect_spectrum(T)
plt.close("all")

# %% [markdown]
# ## 2. IQ modulation and QAM
#
# A cosine with a fixed phase carries only one real number: its amplitude. But two carriers at the same frequency, shifted by 90 degrees, do not disturb each other.
# That gives us two numbers per symbol: I (in-phase, the cosine amplitude) and Q (quadrature, the sine amplitude).

# %% [markdown]
# ### 2.1 Two carriers, 90° apart
#
# $s(t) = I\cos(2\pi f_0 t) - Q\sin(2\pi f_0 t) = \mathrm{Re}\{(I + jQ)\,e^{j2\pi f_0 t}\}$ with $f_0 = 5$ Hz.
# The top plot is the cosine part, the middle one the sine part, and the bottom one their sum, which is what is transmitted.
# The minus sign is the usual convention. Some texts use $+\sin$, which gives the complex conjugate of everything below.

# %%
def plot_iq(I=1.0, Q=-1.0):
    f0 = 5.0
    t = np.linspace(0, 1, 1000, endpoint=False)
    i_part = I * np.cos(2 * np.pi * f0 * t)
    q_part = -Q * np.sin(2 * np.pi * f0 * t)
    fig, axes = plt.subplots(3, 1, figsize=(9, 5.5), sharex=True, constrained_layout=True)
    parts = (
        (i_part, rf"I part: $I\cos(2\pi f_0 t)$, I = {I:g}", "tab:blue"),
        (q_part, rf"Q part: $-Q\sin(2\pi f_0 t)$, Q = {Q:g}", "tab:orange"),
        (i_part + q_part, "sum $s(t)$", "tab:green"),
    )
    for ax, (y, title, color) in zip(axes, parts):
        ax.plot(t, y, color=color)
        ax.set_ylim(-4.5, 4.5)
        ax.set_ylabel("amplitude (V)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(True)
    axes[-1].set_xlabel("time (s)")
    finish(fig)


_ = plot_iq()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_iq),
             I=FloatSlider(value=1.0, min=-3, max=3, step=0.5, continuous_update=False, description="I"),
             Q=FloatSlider(value=-1.0, min=-3, max=3, step=0.5, continuous_update=False, description="Q"))

# %% [markdown]
# ### 2.2 Why they do not mix: orthogonality
#
# The product is $\cos(2\pi f_0 t)\sin(2\pi f_0 t) = \tfrac12\sin(4\pi f_0 t)$. Over one period the positive and the negative area cancel exactly.
# Likewise $\cos^2$ and $\sin^2$ both average to $\tfrac12$.
# So averaging $s(t)\cos(2\pi f_0 t)$ over a second returns $I/2$ and averaging $s(t)\sin(2\pi f_0 t)$ returns $-Q/2$. The receiver can separate I and Q, signs included.

# %%
def plot_orthogonality():
    f0 = 5.0
    t = np.linspace(0, 1 / f0, 500, endpoint=False)
    y = np.cos(2 * np.pi * f0 * t) * np.sin(2 * np.pi * f0 * t)
    fig, ax = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    ax.plot(t, y, color="black")
    ax.fill_between(t, y, 0, where=y >= 0, color="tab:green", alpha=0.4, label="positive area")
    ax.fill_between(t, y, 0, where=y < 0, color="tab:red", alpha=0.4, label="negative area")
    ax.set_xlabel("time (s), one period")
    ax.set_ylabel("cos · sin (V²)")
    ax.set_title(f"mean over one period = {round(float(y.mean()), 12) + 0.0:g}")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True)
    finish(fig)


_ = plot_orthogonality()

# %% [markdown]
# **Recovering I and Q in practice.** A receiver gets only $s(t) = I\cos(2\pi f_0 t) - Q\sin(2\pi f_0 t)$. It multiplies $s(t)$ once by $\cos(2\pi f_0 t)$ and once by $-\sin(2\pi f_0 t)$ (coherent demodulation: the receiver knows $f_0$ and the phase). With $\cos^2 x = \tfrac12(1+\cos 2x)$ and $\sin x\cos x = \tfrac12\sin 2x$ the two products expand completely to
#
# $$s(t)\cos(2\pi f_0 t) = I\cos^2 - Q\sin\cos = \tfrac12\Big(I + I\cos(4\pi f_0 t) - Q\sin(4\pi f_0 t)\Big)$$
#
# $$-s(t)\sin(2\pi f_0 t) = -I\sin\cos + Q\sin^2 = \tfrac12\Big(Q - Q\cos(4\pi f_0 t) - I\sin(4\pi f_0 t)\Big)$$
#
# Each product is a constant ($I/2$ resp. $Q/2$) plus terms at the double frequency $2f_0$. A low-pass filter (here: the average over whole periods) removes the double-frequency terms and leaves the constant. The factor 2 then restores $I$ and $Q$.
# The plot follows the signal flow from top to bottom. Change I and Q below: the recovered values always match the true ones.

# %%
def plot_iq_recovery(I=1.0, Q=-1.0):
    from matplotlib.patches import FancyArrowPatch
    f0 = 5.0
    t = np.linspace(0, 1, 1000, endpoint=False)
    c, s_ = np.cos(2 * np.pi * f0 * t), np.sin(2 * np.pi * f0 * t)
    s = I * c - Q * s_
    prods = (s * c, -s * s_)
    means = [float(p.mean()) for p in prods]
    I_hat, Q_hat = 2 * means[0], 2 * means[1]
    show = t <= 0.4
    fig = plt.figure(figsize=(7.4, 11))

    def arrow(p0, p1):
        fig.add_artist(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=18, color="k", linewidth=1.5))

    fig.text(0.5, 0.975, r"received signal  $s(t) = I\cos(2\pi f_0 t) - Q\sin(2\pi f_0 t)$"
             + f"   (I = {I:g}, Q = {Q:g})", ha="center", va="center", fontsize=11)
    a_s = fig.add_axes([0.2, 0.855, 0.6, 0.085])
    a_s.plot(t[show], s[show], color="tab:green")
    a_s.set_ylim(-4.8, 4.8)
    a_s.set_xlabel("time (s)")
    a_s.set_ylabel("s(t) (V)")
    a_s.grid(True)

    cols = (
        (0.11, r"multiply by $\cos(2\pi f_0 t)$", "tab:blue", 0, "I", I, I_hat,
         r"$\frac{1}{2}\left(I + I\cos(4\pi f_0 t) - Q\sin(4\pi f_0 t)\right)$"),
        (0.61, r"multiply by $-\sin(2\pi f_0 t)$", "tab:orange", 1, "Q", Q, Q_hat,
         r"$\frac{1}{2}\left(Q - Q\cos(4\pi f_0 t) - I\sin(4\pi f_0 t)\right)$"),
    )
    for x0, head, color, k, name, true, hat, expr in cols:
        xc = x0 + 0.17
        arrow((0.35 + 0.3 * k, 0.822), (xc, 0.793))
        fig.text(xc, 0.775, head, ha="center", va="center", fontsize=11, fontweight="bold")
        fig.text(xc, 0.74, "coherent demodulation:", ha="center", va="center", fontsize=9)
        fig.text(xc, 0.705, expr, ha="center", va="center", fontsize=11)
        ax = fig.add_axes([x0, 0.52, 0.34, 0.15])
        ax.plot(t[show], prods[k][show], color=color, label="product")
        ax.axhline(means[k], color="k", linestyle="--", label=f"mean = {means[k] + 0.0:.2f} V")
        ax.set_ylim(-6, 9)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("product (V)")
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        ax.grid(True)
        arrow((xc, 0.475), (xc, 0.40))
        fig.text(xc + 0.015, 0.4375, "low-pass filter\n(average over\nwhole periods)",
                 ha="left", va="center", fontsize=9)
        ax2 = fig.add_axes([x0, 0.20, 0.34, 0.15])
        ax2.plot(t[show], np.full(show.sum(), means[k]), color=color, linewidth=2)
        ax2.set_ylim(-2.5, 2.5)
        ax2.set_xlabel("time (s)")
        ax2.set_ylabel("filtered (V)")
        ax2.grid(True)
        fig.text(xc, 0.125,
                 rf"${name}/2 = {means[k] + 0.0:.2f}$  $\to$  $\times 2$  $\to$  ${name}_{{rec}} = {hat + 0.0:.2f}$",
                 ha="center", va="center", fontsize=11)
        fig.text(xc, 0.085, f"true {name} = {true:g}", ha="center", va="center", fontsize=11,
                 color="tab:green" if abs(hat - true) < 1e-6 else "tab:red")
    finish(fig)
    return I_hat, Q_hat


_ = plot_iq_recovery()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_iq_recovery),
             I=FloatSlider(value=1.0, min=-3, max=3, step=0.5, continuous_update=False, description="I"),
             Q=FloatSlider(value=-1.0, min=-3, max=3, step=0.5, continuous_update=False, description="Q"))

# %% tags=["hidden-test"]
for I_, Q_ in ((1, -1), (-3, 2.5), (2, 0.5), (0, 0)):
    I_hat, Q_hat = plot_iq_recovery(I_, Q_)
    assert abs(I_hat - I_) < 1e-6 and abs(Q_hat - Q_) < 1e-6

# %% [markdown]
# ### 2.3 Fourier analysis of the real signal
#
# The transmitted $s(t) = I\cos(2\pi f_0 t) - Q\sin(2\pi f_0 t)$ is real. Its Fourier transform $S(f)$ is complex and has two lines, at $+f_0$ and $-f_0$:
#
# $$S(+f_0) = \tfrac12 (I + jQ), \qquad S(-f_0) = \tfrac12 (I - jQ) = S^*(+f_0).$$
#
# A magnitude plot alone cannot show the phase, so the plot shows both: the **magnitude** $|S(f)|$ (both lines of height $A/2$ with $A = \sqrt{I^2+Q^2}$) and the **phase** $\arg S(f)$ ($+\varphi$ at $+f_0$ and $-\varphi$ at $-f_0$, with $\varphi = \mathrm{atan2}(Q, I)$).
# Magnitude and phase together give back $I + jQ$: **one frequency carries one complex amplitude, i.e. two numbers.**
# The bottom right panel shows the same lines as real and imaginary part. For every real signal $S(-f) = S^*(f)$ (conjugate symmetry): the real part is mirrored, the imaginary part flips sign.

# %%
def plot_signal_spectrum(I=1.0, Q=-1.0):
    f0, fs = 5.0, 1000.0
    A, phi = np.hypot(I, Q), np.arctan2(Q, I)
    t = np.arange(1000) / fs
    s = I * np.cos(2 * np.pi * f0 * t) - Q * np.sin(2 * np.pi * f0 * t)
    f, X = spectrum(s, fs)
    X = X / (len(t) / fs)  # line values instead of V s
    fl = np.array([-f0, f0])
    Xl = np.array([X[np.argmin(np.abs(f - v))] for v in fl])
    Xl = np.where(np.abs(Xl) < 1e-9, 0, Xl)
    ticks = ([-f0, 0, f0], [f"$-f_0$ = {-f0:g}", "0", f"$f_0$ = {f0:g}"])
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True)
    (a1, a2), (a3, a4) = axes
    a1.plot(t, s, color="tab:green")
    a1.set_xlim(0, 1)
    a1.set_ylim(-4.5, 4.5)
    a1.set_xlabel("time (s)")
    a1.set_ylabel("amplitude (V)")
    a1.set_title(f"(a) $s(t)$ with I = {I:g}, Q = {Q:g}", fontsize=10)
    a2.stem(fl, np.abs(Xl), basefmt=" ")
    for v, m in zip(fl, np.abs(Xl)):
        a2.annotate(f"{m:.2f}", (v, m), textcoords="offset points", xytext=(6, 2), fontsize=9)
    a2.set_ylim(0, 2.6)
    a2.set_ylabel("magnitude |S(f)| (V)")
    a2.set_title(f"(b) magnitude: two lines of height A/2 = {A / 2:.2f} V", fontsize=10)
    has_phase = A > 1e-9
    ph = np.angle(Xl) if has_phase else np.zeros(2)
    a3.stem(fl, ph, linefmt="C3-", markerfmt="C3o", basefmt=" ")
    if has_phase:
        for v, p in zip(fl, ph):
            a3.annotate(rf"{p:+.2f} rad ({np.degrees(p):+.0f}°)", (v, p), textcoords="offset points",
                        xytext=(6, 6 if p >= 0 else -14), fontsize=9)
        a3.set_title(rf"(c) phase: $+\varphi$ at $+f_0$, $-\varphi$ at $-f_0$, $\varphi$ = {phi:.2f} rad", fontsize=10)
    else:
        a3.set_title("(c) phase: undefined for I = Q = 0", fontsize=10)
    a3.set_ylim(-np.pi * 1.15, np.pi * 1.15)
    a3.set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    a3.set_yticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    a3.set_ylabel("phase arg S(f) (rad)")
    off = 0.35
    a4.stem(fl - off, Xl.real, linefmt="C0-", markerfmt="C0o", basefmt=" ", label="Re S(f)")
    a4.stem(fl + off, Xl.imag, linefmt="C1-", markerfmt="C1s", basefmt=" ", label="Im S(f)")
    a4.set_ylim(-2, 2)
    a4.set_ylabel("Re / Im of S(f) (V)")
    a4.set_title("(d) real and imaginary part: Im flips sign at $-f_0$", fontsize=10)
    a4.legend(loc="upper left", fontsize=8)
    for ax in (a2, a3, a4):
        ax.axhline(0, color="k", linewidth=0.8)
        ax.set_xlim(-10, 10)
        ax.set_xticks(*ticks)
        ax.set_xlabel("frequency (Hz)")
    for ax in axes.ravel():
        ax.grid(True)
    finish(fig)
    return A / 2, phi


_ = plot_signal_spectrum()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_signal_spectrum),
             I=FloatSlider(value=1.0, min=-3, max=3, step=0.5, continuous_update=False, description="I"),
             Q=FloatSlider(value=-1.0, min=-3, max=3, step=0.5, continuous_update=False, description="Q"))

# %% tags=["hidden-test"]
f0, fs = 5.0, 1000.0
t = np.arange(1000) / fs
for I_, Q_ in ((1, -1), (-3, 2.5), (2, 0.5)):
    s = I_ * np.cos(2 * np.pi * f0 * t) - Q_ * np.sin(2 * np.pi * f0 * t)
    f, X = spectrum(s, fs)
    line = X[np.argmin(np.abs(f - f0))]
    assert abs(line - (I_ + 1j * Q_) / 2) < 1e-9
    assert abs(abs(line) - np.hypot(I_, Q_) / 2) < 1e-9

# %% [markdown]
# ### 2.4 Amplitude and phase
#
# The same signal can be written as $I\cos(2\pi f_0 t) - Q\sin(2\pi f_0 t) = A\cos(2\pi f_0 t + \varphi)$ with $A = \sqrt{I^2+Q^2}$ and $\varphi = \mathrm{atan2}(Q, I)$.
# In pure phase modulation $A$ stays constant and only $\varphi$ carries data. In QAM both $A$ and $\varphi$ carry data.

# %%
def plot_amp_phase(I=1.0, Q=-1.0):
    f0 = 5.0
    A, phi = np.hypot(I, Q), np.arctan2(Q, I)
    t = np.linspace(0, 1, 1000, endpoint=False)
    s = I * np.cos(2 * np.pi * f0 * t) - Q * np.sin(2 * np.pi * f0 * t)
    y = A * np.cos(2 * np.pi * f0 * t + phi)
    fig, ax = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    ax.plot(t, s, linewidth=3, alpha=0.5, label=r"$I\cos - Q\sin$")
    ax.plot(t, y, "k--", label=r"$A\cos(2\pi f_0 t + \varphi)$")
    ax.set_ylim(-4.5, 4.5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude (V)")
    ax.set_title(rf"$A$ = {A:.2f}, $\varphi$ = {np.degrees(phi):.0f} degrees")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True)
    finish(fig)


_ = plot_amp_phase()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_amp_phase),
             I=FloatSlider(value=1.0, min=-3, max=3, step=0.5, continuous_update=False, description="I"),
             Q=FloatSlider(value=-1.0, min=-3, max=3, step=0.5, continuous_update=False, description="Q"))

# %% tags=["hidden-test"]
t = np.linspace(0, 1, 1000, endpoint=False)
for I_, Q_ in ((1, -1), (-3, 2.5), (0, 2), (-2, -2)):
    A_, phi_ = np.hypot(I_, Q_), np.arctan2(Q_, I_)
    lhs = I_ * np.cos(2 * np.pi * 5 * t) - Q_ * np.sin(2 * np.pi * 5 * t)
    rhs = A_ * np.cos(2 * np.pi * 5 * t + phi_)
    assert np.max(np.abs(lhs - rhs)) < 1e-12

# %% [markdown]
# ### 2.5 One complex number per symbol
#
# We bundle the two numbers into one complex number $X = I + jQ$, which is exactly the spectral line at $+f_0$ from 2.3 (up to the factor $\tfrac12$). Plotted in the complex plane, the possible values form the **constellation**.
# More points mean more bits per symbol, but at the same average power the points move closer together, so noise causes errors sooner. The plot below is normalised to unit average power.
# The bit labels of 4-QAM follow a Gray code: neighbouring points differ in exactly one bit.

# %%
def plot_constellation(M=4):
    pts = qam_alphabet(M)
    norm = pts / np.sqrt(np.mean(np.abs(pts) ** 2))  # unit average power
    fig, ax = plt.subplots(figsize=(4.5, 4.5), constrained_layout=True)
    ax.scatter(norm.real, norm.imag)
    if M == 4:
        for p, q in zip(pts, norm):
            bits = qam_demod(np.array([p]), 4)
            ax.annotate("".join(str(int(b)) for b in bits), (q.real, q.imag),
                        textcoords="offset points", xytext=(0, 10), ha="center")
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.set_xlabel("I (in-phase, normalised amplitude)")
    ax.set_ylabel("Q (quadrature, normalised amplitude)")
    ax.set_title(f"{M}-QAM, unit average power: {int(np.log2(M))} bits per symbol")
    ax.grid(True)
    finish(fig)


_ = plot_constellation()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_constellation),
             M=Dropdown(options=[4, 16, 64], value=4, description="M"))

# %% tags=["hidden-test"]
with warnings.catch_warnings():
    warnings.simplefilter("error")
    plot_orthogonality()
    for I_, Q_ in ((3, 3), (-3, -3), (0, 0), (3, -3), (-3, 3), (0, 3), (-3, 0)):
        plot_iq(I_, Q_)
        plot_signal_spectrum(I_, Q_)
        plot_iq_recovery(I_, Q_)
        plot_amp_phase(I_, Q_)
    for M_ in (4, 16, 64):
        plot_constellation(M_)
plt.close("all")

# %% [markdown]
# ## 3. From one carrier to many
#
# One carrier carries one symbol stream. To send many symbols at once, we use many carriers at different frequencies, each with its own symbol.
# The question is how closely we may pack them without them disturbing each other.

# %% [markdown]
# ### 3.1 The ideal case: an infinitely long sine wave
#
# An infinitely long sine wave, which does not exist in reality, has a single Dirac pulse as its Fourier transform: $\cos(2\pi f_0 t) \;\longleftrightarrow\; \tfrac{1}{2}\big[\delta(f-f_0) + \delta(f+f_0)\big]$.
# For a complex carrier the spectrum is just one pulse: $e^{j 2\pi f_0 t} \;\longleftrightarrow\; \delta(f-f_0)$.
# A cosine is even, so its two Diracs are real and point the same way. A sine is odd, $\sin(2\pi f_0 t) \;\longleftrightarrow\; \tfrac{1}{2j}\big[\delta(f-f_0) - \delta(f+f_0)\big]$: antisymmetric Diracs with the common factor $\tfrac{1}{2j}$, so purely imaginary. The bottom row draws them in units of $\tfrac{1}{2j}$, as textbooks do (up at $+f_0$, down at $-f_0$).
# Since $\tfrac{1}{2j} = -\tfrac{j}{2}$, the imaginary part has the opposite signs: $-\tfrac12$ at $+f_0$ and $+\tfrac12$ at $-f_0$.
# Reality, where the wave is cut off by a rectangle, follows in 3.2.

# %%
def plot_infinite_sine(f0=5.0):
    t = np.linspace(-1.0, 1.0, 2001)
    inner = np.abs(t) <= 0.6
    ticks = ([-f0, 0, f0], [f"$-f_0$ = {-f0:g}", "0", f"$f_0$ = {f0:g}"])
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2), gridspec_kw=dict(width_ratios=[1, 0.18, 1]),
                             constrained_layout=True)
    sine_weights = (-1.0, 1.0)
    rows = (
        (np.cos(2 * np.pi * f0 * t), r"infinitely long cosine $\cos(2\pi f_0 t)$", (0.5, 0.5),
         (r"$\frac{1}{2}\delta(f+f_0)$", r"$\frac{1}{2}\delta(f-f_0)$"), "C3",
         "X(f): weight of the pulse (V s)",
         r"Fourier transform: $\frac{1}{2}[\delta(f-f_0) + \delta(f+f_0)]$", 0.85),
        (np.sin(2 * np.pi * f0 * t), r"infinitely long sine $\sin(2\pi f_0 t)$", sine_weights,
         (r"$-\frac{1}{2j}$", r"$+\frac{1}{2j}$"), "C1",
         "X(f) in units of 1/(2j) (V s)",
         r"Fourier transform: $\frac{1}{2j}[\delta(f-f_0) - \delta(f+f_0)]$", 1.7),
    )
    lines = (-f0, f0)
    for (a1, am, a2), (x, title, weights, labels, color, ylabel, ftitle, ymax) in zip(axes, rows):
        a1.plot(t[inner], x[inner], color="C0", linewidth=1.5)
        for side in (t <= -0.6, t >= 0.6):
            a1.plot(t[side], x[side], "--", color="C0", alpha=0.3, linewidth=1.5)
        a1.annotate("", xy=(-0.98, 1.45), xytext=(-0.5, 1.45), arrowprops=dict(arrowstyle="->", color="gray"))
        a1.annotate("", xy=(0.98, 1.45), xytext=(0.5, 1.45), arrowprops=dict(arrowstyle="->", color="gray"))
        a1.text(0, 1.45, "... continues forever ...", ha="center", va="center", fontsize=8, color="gray")
        a1.set_xlim(-1, 1)
        a1.set_ylim(-1.3, 1.7)
        a1.set_xlabel("time (s)")
        a1.set_ylabel("amplitude (V)")
        a1.set_title(title, fontsize=10)
        a1.grid(True)
        am.axis("off")
        am.set_xlim(0, 1)
        am.set_ylim(0, 1)
        am.annotate("", xy=(1, 0.5), xytext=(0, 0.5), arrowprops=dict(arrowstyle="-|>", lw=2, color="k"))
        am.text(0.5, 0.58, "FT", ha="center", va="bottom", fontsize=11)
        for fl, w, lab in zip(lines, weights, labels):
            a2.annotate("", xy=(fl, w), xytext=(fl, 0), arrowprops=dict(arrowstyle="-|>", lw=2, color=color))
            a2.text(fl, w + (0.07 if w > 0 else -0.07) * ymax, lab, ha="center",
                    va="bottom" if w > 0 else "top", fontsize=11)
        a2.axhline(0, color="k", linewidth=0.8)
        a2.set_xlim(-10, 10)
        a2.set_ylim(-ymax, ymax)
        a2.set_xticks(*ticks)
        a2.set_xlabel("frequency (Hz)")
        a2.set_ylabel(ylabel, fontsize=9)
        a2.set_title(ftitle, fontsize=10)
        a2.grid(True)
    finish(fig)
    return lines, sine_weights


_ = plot_infinite_sine()

# %% tags=["hidden-test"]
t_long = np.arange(0, 200, 0.01)
f_long, X_long = spectrum(np.cos(2 * np.pi * 5.0 * t_long), 100.0)
f_peak = f_long[f_long > 0][np.argmax(np.abs(X_long[f_long > 0]))]
assert np.isclose(f_peak, 5.0) and plot_infinite_sine(5.0) == ((-5.0, 5.0), (-1.0, 1.0))
f_long, S_long = spectrum(np.sin(2 * np.pi * 5.0 * t_long), 100.0)
i_pos, i_neg = np.argmin(np.abs(f_long - 5.0)), np.argmin(np.abs(f_long + 5.0))
S_pos, S_neg = S_long[i_pos] / (len(t_long) / 100.0), S_long[i_neg] / (len(t_long) / 100.0)
assert np.isclose(S_pos, -0.5j, atol=1e-3) and np.isclose(S_neg, 0.5j, atol=1e-3)
assert np.isclose(S_pos * 2j, 1.0, atol=2e-3) and np.isclose(S_neg * 2j, -1.0, atol=2e-3)

# %% [markdown]
# Several carriers behave the same way: take three at 2, 5 and 8 Hz with amplitudes 1, 0.6 and 0.6.
# The sum looks messy in time, but the spectrum shows one separate line per carrier. (The signal is treated as running for all time, so each line is a very narrow peak; see 3.2.)

# %%
def plot_ideal_carriers():
    fs, t_end = 100.0, 10.0
    t = np.arange(int(fs * t_end)) / fs
    freqs = (2.0, 5.0, 8.0)
    amps = (1.0, 0.6, 0.6)
    parts = [a * np.cos(2 * np.pi * f * t) for f, a in zip(freqs, amps)]
    x = np.sum(parts, axis=0)
    f, X = spectrum(x, fs)
    sel = (f >= 0) & (f <= 10)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    show = t <= 2
    for p, fr in zip(parts, freqs):
        a1.plot(t[show], p[show], linewidth=1, label=f"{fr:g} Hz")
    a1.plot(t[show], x[show], "k", linewidth=2, label="sum")
    a1.set_xlabel("time (s)")
    a1.set_ylabel("amplitude (V)")
    a1.set_title("time-continuous signal (part of it shown)")
    a1.legend(loc="upper right", fontsize=8)
    a1.grid(True)
    a2.stem(f[sel], np.abs(X[sel]) * 2 / t_end)
    a2.set_xlim(0, 10)
    a2.set_ylim(0, 1.2)
    a2.set_xlabel("frequency (Hz)")
    a2.set_ylabel("amplitude (V)")
    a2.set_title("spectrum: three separate lines")
    a2.grid(True)
    finish(fig)


_ = plot_ideal_carriers()

# %% [markdown]
# ### 3.2 Reality: symbols change every T
#
# A carrier that carries data cannot run forever. It is switched to a new symbol every $T$ seconds, which means it is multiplied by a rectangular gate (window) of length $T$.
# Cutting the wave off like this turns the Dirac pulse of 3.1 into a sinc, and a short $T$ gives a wide sinc.
# Multiplication in time is convolution in frequency, so the single line is replaced by the spectrum of the rectangle, a sinc centred on the carrier:
# $X(f) \approx \frac{T}{2}\,\mathrm{sinc}\big((f - f_0)T\big)$ for $f_0 = 5$ Hz. The factor $\tfrac12$ is the same as in 2.3. Shorten $T$ and the sinc widens.

# %%
def plot_gated_carrier(T=1.0):
    f0, fs, n = 5.0, 100.0, 2**14
    t = (np.arange(n) - n // 2) / fs
    edge = np.abs(t) - T / 2
    gate = np.where(edge < -1e-9, 1.0, np.where(edge <= 1e-9, 0.5, 0.0))
    x = gate * np.cos(2 * np.pi * f0 * t)
    f, X = spectrum(np.fft.ifftshift(x), fs)
    sel = (f >= 0) & (f <= 10)
    model = 0.5 * T * (np.sinc((f[sel] - f0) * T) + np.sinc((f[sel] + f0) * T))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    a1.plot(t, x)
    a1.set_xlim(-1.5, 1.5)
    a1.set_ylim(-1.2, 1.2)
    a1.set_xlabel("time (s)")
    a1.set_ylabel("amplitude (V)")
    a1.set_title(f"5 Hz carrier gated to T = {T:g} s")
    a1.grid(True)
    a2.axvspan(f0 - 1 / T, f0 + 1 / T, alpha=0.15, label="main lobe")
    a2.plot(f[sel], X.real[sel], label="numerical FFT")
    a2.plot(f[sel], model, "--", label=r"$\frac{T}{2}\mathrm{sinc}((f-f_0)T)$")
    a2.set_xlim(0, 10)
    a2.set_ylim(-0.15 * T, 0.6 * T)
    a2.set_xlabel("frequency (Hz)")
    a2.set_ylabel("amplitude (V s)")
    a2.set_title("spectrum: a sinc centred at 5 Hz")
    a2.legend(loc="upper right", fontsize=8)
    a2.grid(True)
    finish(fig)


_ = plot_gated_carrier()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_gated_carrier),
             T=FloatSlider(value=1.0, min=0.2, max=2.0, step=0.1, continuous_update=False, description="T (s)"))

# %% [markdown]
# ### 3.3 The trick: spacing of exactly 1/T
#
# Now put many gated carriers next to each other. Every one has a sinc spectrum, and a sinc is zero at every multiple of $1/T$ away from its centre.
# So if the carrier spacing is exactly $1/T$, each sinc is zero at the centre frequency of every other carrier. At each carrier frequency the receiver sees only its own carrier, even though the sincs overlap strongly.
# Below, $T = 1$ s, so the spacing in Hz equals the spacing in units of $1/T$. Move the spacing away from 1 and watch the leakage appear.
# The title gives the worst-case leakage at a carrier frequency (the sum of the other sincs' magnitudes there), relative to the wanted peak of 1.

# %%
def plot_subcarrier_sincs(n_carriers=5, spacing=1.0):
    T = 1.0
    k = np.arange(n_carriers)
    fk = k * spacing / T
    f = np.linspace(-3, fk[-1] + 3, 3000)
    sincs = T * np.sinc((f[None, :] - fk[:, None]) * T)
    d = np.abs(np.sinc((k[:, None] - k[None, :]) * spacing))
    np.fill_diagonal(d, 0.0)
    leak = d.sum(axis=1).max()
    leak_txt = "0" if leak < 1e-9 else f"{leak:.2f}"
    fig, ax = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    for s in sincs:
        ax.plot(f, s, linewidth=1)
    ax.plot(f, sincs.sum(axis=0), "k--", linewidth=1.5, label="sum")
    ax.plot(fk, np.full(n_carriers, T), "ko", label="carrier frequencies")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("amplitude (V s)")
    ax.set_title(f"{n_carriers} carriers, spacing {spacing:g}/T: max leakage {leak_txt} (wanted peak = 1)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True)
    finish(fig)


_ = plot_subcarrier_sincs()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_subcarrier_sincs),
             n_carriers=IntSlider(value=5, min=1, max=12, step=1, continuous_update=False, description="n_carriers"),
             spacing=FloatSlider(value=1.0, min=0.5, max=2.0, step=0.1, continuous_update=False, description="spacing (1/T)"))

# %% tags=["hidden-test"]
def _leakage(n, spacing):
    k = np.arange(n)
    d = np.abs(np.sinc((k[:, None] - k[None, :]) * spacing))
    np.fill_diagonal(d, 0.0)
    return d.sum(axis=1).max()


assert _leakage(5, 1.0) < 1e-12
assert _leakage(5, 0.7) > 0.1

# %% [markdown]
# **The same in time.** Below, the subcarriers $\sin(2\pi k t/T)$ for $k = 1, 2, \dots$ over one symbol of length $T$, one per row, with their sum at the bottom.
# Every subcarrier fits an integer number of periods ($k$) into $T$; the shaded bands mark the individual periods (one positive and one negative lobe each). So they all start and end at zero at the symbol boundaries and meet again at $T/2$ (dashed lines).
# Not every zero crossing is shared (dots mark each carrier's own zeros). The key property is the integer number of periods: it makes the integral of the product of two different subcarriers over $T$ exactly zero, which is why they are orthogonal over $T$.
#
# In the interactive version below you can also give every carrier its own symbol: carrier $k$ then sends $x_k(t) = I_k\cos(2\pi k t/T) - Q_k\sin(2\pi k t/T)$ (the default $I_k = 0$, $Q_k = -1$ is the pure sine above).
# With any I and Q, each carrier still contains exactly $k$ full periods in $T$; only its zeros shift with the phase. The integer number of periods is all that orthogonality needs, so the carriers stay orthogonal.
# The sum row is what an OFDM symbol looks like in time.

# %%
def plot_subcarrier_time(n_carriers=4, I1=0, Q1=-1, I2=0, Q2=-1, I3=0, Q3=-1, I4=0, Q4=-1, I5=0, Q5=-1):
    T = 1.0
    t = np.linspace(0, T, 1000)
    iq = ((I1, Q1), (I2, Q2), (I3, Q3), (I4, Q4), (I5, Q5))[:n_carriers]
    rows = [I * np.cos(2 * np.pi * k * t / T) - Q * np.sin(2 * np.pi * k * t / T)
            for k, (I, Q) in enumerate(iq, start=1)]
    total = np.sum(rows, axis=0)
    amax = max(1.0, max(np.abs(x).max() for x in rows))

    def zero_crossings(x):
        """Zeros of the sampled waveform: exact zero samples plus linear interpolation at sign changes."""
        a = np.abs(x).max()
        if a < 1e-12:
            return np.array([])
        x = np.where(np.abs(x) < 1e-9 * a, 0.0, x)
        i = np.flatnonzero(x[:-1] * x[1:] < 0)
        between = t[i] - x[i] * (t[i + 1] - t[i]) / (x[i + 1] - x[i])
        return np.sort(np.concatenate([t[x == 0], between]))

    fig, axes = plt.subplots(n_carriers + 1, 1, figsize=(9, 1.3 * (n_carriers + 1) + 0.6), sharex=True,
                             constrained_layout=True)
    for row, (ax, x, (I, Q)) in enumerate(zip(axes[:-1], rows, iq)):
        k = row + 1
        zeros = zero_crossings(x)
        for p in range(k):
            ax.axvspan(p * T / k, (p + 1) * T / k, color=f"C{row}", alpha=0.12 if p % 2 == 0 else 0.04,
                       linewidth=0)
            ax.text((p + 0.5) * T / k, -1.2 * amax, f"period {p + 1}" if k <= 3 else f"{p + 1}", ha="center",
                    va="bottom", fontsize=7, color=f"C{row}")
        ax.plot(t, x, color=f"C{row}")
        ax.plot(zeros, np.zeros_like(zeros), "o", color=f"C{row}", markersize=4)
        ax.set_ylim(-1.35 * amax, 1.3 * amax)
        ax.set_ylabel("ampl. (V)")
        ax.set_title(f"k = {k}, I = {I:g}, Q = {Q:g}: {k} full period{'s' if k > 1 else ''} in T, "
                     f"frequency {k / T:g} Hz", loc="left", fontsize=9)
    tmax = np.abs(total).max() if np.abs(total).max() > 1e-9 else 1.0
    axes[-1].plot(t, total, "k")
    axes[-1].set_ylim(-1.15 * tmax, 1.15 * tmax)
    axes[-1].set_ylabel("ampl. (V)")
    axes[-1].set_title("sum of all subcarriers (one OFDM symbol in time)", loc="left", fontsize=9)
    marks = (0, T / 2, T) if all(I == 0 for I, _ in iq) else (0, T)
    for ax in axes:
        for ts in marks:
            ax.axvline(ts, color="gray", linestyle="--", linewidth=1)
        ax.axhline(0, color="k", linewidth=0.6)
        ax.grid(True, axis="y")
    axes[-1].set_xlim(0, T)
    axes[-1].set_xticks([0, T / 4, T / 2, 3 * T / 4, T])
    axes[-1].set_xlabel("time (s), one symbol T = 1 s")
    finish(fig)
    return t, rows, total


_ = plot_subcarrier_time()

# %% tags=["interactive"]
n_slider = IntSlider(value=4, min=2, max=5, step=1, continuous_update=False, description="n_carriers")
iq_sliders, iq_rows = {}, []
for k_ in range(1, 6):
    for name, value in (("I", 0), ("Q", -1)):
        iq_sliders[f"{name}{k_}"] = IntSlider(value=value, min=-3, max=3, step=1, continuous_update=False,
                                              description=name, layout=Layout(width="260px"))
    iq_rows.append(HBox([Label(f"Carrier {k_}:", layout=Layout(width="80px")),
                         iq_sliders[f"I{k_}"], iq_sliders[f"Q{k_}"]]))


def show_iq_rows(change=None):
    for k_, row_ in enumerate(iq_rows, start=1):
        row_.layout.display = "" if k_ <= n_slider.value else "none"


n_slider.observe(show_iq_rows, names="value")
show_iq_rows()
out = interactive_output(_noreturn(plot_subcarrier_time), dict(n_carriers=n_slider, **iq_sliders))
display(VBox([n_slider] + iq_rows), out)

# %% tags=["hidden-test"]
tt = np.arange(4000) / 4000
for k1 in range(1, 6):
    for k2 in range(1, 6):
        ip = np.mean(np.sin(2 * np.pi * k1 * tt) * np.sin(2 * np.pi * k2 * tt))
        assert np.isclose(ip, 0.5 if k1 == k2 else 0.0, atol=1e-12)
    assert np.allclose(np.sin(2 * np.pi * k1 * np.array([0, 0.5, 1.0])), 0, atol=1e-12)
t_sc, rows_sc, total_sc = plot_subcarrier_time(5)
assert np.isclose(t_sc[0], 0.0) and np.isclose(t_sc[-1], 1.0) and len(rows_sc) == 5
for k_sc, x_sc in enumerate(rows_sc, start=1):
    np.testing.assert_allclose(x_sc, np.sin(2 * np.pi * k_sc * t_sc), atol=1e-12)
    s_sc = np.sign(x_sc[1:-1])
    s_sc = s_sc[s_sc != 0]
    assert np.count_nonzero(np.diff(s_sc)) == 2 * k_sc - 1
iq_cases = (
    (2, dict(I1=3, Q1=-3, I2=-3, Q2=3)),
    (5, dict(I1=-3, Q1=-3, I2=3, Q2=3, I3=0, Q3=0, I4=3, Q4=0, I5=-1, Q5=2)),
    (4, dict(I1=1, Q1=0, I2=-1, Q2=3, I3=2, Q3=-2, I4=0, Q4=1)),
)
for n_sc, kw_sc in iq_cases:
    t_sc, rows_sc, total_sc = plot_subcarrier_time(n_sc, **kw_sc)
    assert len(rows_sc) == n_sc
    np.testing.assert_allclose(total_sc, np.sum(rows_sc, axis=0), atol=1e-12)
    dt_sc = t_sc[1] - t_sc[0]
    for a_ in range(n_sc):
        I_a, Q_a = kw_sc.get(f"I{a_ + 1}", 0), kw_sc.get(f"Q{a_ + 1}", -1)
        np.testing.assert_allclose(rows_sc[a_], I_a * np.cos(2 * np.pi * (a_ + 1) * t_sc)
                                   - Q_a * np.sin(2 * np.pi * (a_ + 1) * t_sc), atol=1e-12)
        for b_ in range(n_sc):
            ip = np.trapezoid(rows_sc[a_] * rows_sc[b_], dx=dt_sc)
            if a_ != b_:
                assert abs(ip) < 1e-9
            else:
                assert np.isclose(ip, (I_a ** 2 + Q_a ** 2) / 2, atol=1e-9)
plt.close("all")

# %% [markdown]
# ### 3.4 How much bandwidth does this save?
#
# We compare both schemes with the same symbol time $T$ and the same number $n$ of carriers.
# Classic frequency-division multiplexing (FDM) keeps the main lobes apart, so each carrier needs $2/T$ and $n$ carriers occupy $n \cdot 2/T$.
# With the spacing of $1/T$, OFDM lets the lobes overlap. The band runs from the first zero below the lowest carrier to the first zero above the highest one: $(n+1)/T$.
# For many carriers the ratio approaches 2, so OFDM needs about half the bandwidth. Real FDM systems also need guard bands, which widens the gap further.

# %%
def plot_fdm_vs_ofdm(n_carriers=8):
    T = 1.0
    k = np.arange(n_carriers)
    f = np.linspace(-3, 2 * n_carriers + 2, 4000)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, constrained_layout=True)
    results = []
    for ax, spacing in ((a1, 2.0), (a2, 1.0)):
        fk = k * spacing / T
        for fc in fk:
            s = T * np.sinc((f - fc) * T)
            ax.plot(f, s, linewidth=1)
            lobe = np.abs(f - fc) <= 1 / T
            ax.fill_between(f, s, 0, where=lobe, alpha=0.2)
        band = (fk[-1] - fk[0]) + 2 / T
        results.append(band)
        ax.annotate("", xy=(fk[0] - 1 / T, -0.45), xytext=(fk[-1] + 1 / T, -0.45),
                    arrowprops=dict(arrowstyle="<->"))
        ax.set_ylim(-0.6, 1.2)
        ax.set_ylabel("amplitude (V s)")
        ax.grid(True)
    a1.set_title(f"FDM, main lobes side by side: occupied {results[0]:.1f} Hz")
    a2.set_title(f"OFDM, spacing 1/T: occupied {results[1]:.1f} Hz, "
                 f"FDM / OFDM = {results[0] / results[1]:.2f}")
    a2.set_xlabel("frequency (Hz)")
    finish(fig)


_ = plot_fdm_vs_ofdm()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_fdm_vs_ofdm),
             n_carriers=IntSlider(value=8, min=1, max=32, step=1, continuous_update=False, description="n_carriers"))

# %% tags=["hidden-test"]
T, n = 1.0, 8
k = np.arange(n)
fdm_band = (k[-1] * 2 / T) + 2 / T
ofdm_band = (k[-1] * 1 / T) + 2 / T
assert np.isclose(fdm_band, 16.0) and np.isclose(ofdm_band, 9.0)

# %% tags=["hidden-test"]
with warnings.catch_warnings():
    warnings.simplefilter("error")
    plot_ideal_carriers()
    plot_infinite_sine()
    for T in (0.2, 2.0):
        plot_gated_carrier(T)
    for n_car in (1, 12):
        for sp in (0.5, 2.0):
            plot_subcarrier_sincs(n_car, sp)
    for n_car in (2, 5):
        plot_subcarrier_time(n_car)
        for v_ in (-3, 0, 3):
            plot_subcarrier_time(n_car, **{f"{c_}{k_}": v_ for c_ in "IQ" for k_ in range(1, 6)})
    for n_car in (1, 32):
        plot_fdm_vs_ofdm(n_car)
plt.close("all")

# %% [markdown]
# ## 4. Doing it with an IFFT
#
# Generating many oscillators with analogue hardware would be expensive. Luckily the whole bank of carriers can be computed in one step on sampled data.

# %% [markdown]
# ### 4.1 The naive transmitter: N oscillators
#
# Let $X[k]$ be the complex symbol of carrier $k$. Carrier $k$ makes $k$ full turns over $N$ samples: $\cos(2\pi k n/N) + j\sin(2\pi k n/N)$.
# One symbol lasts $T$, so carrier $k$ has frequency $k/T$ and neighbouring carriers are $1/T$ apart, exactly the spacing from 3.3.
# The transmit signal is the sum of all $N$ carriers, each weighted by its symbol. The code below does exactly that with two loops, here for $N = 8$ QPSK symbols (4-QAM).

# %%
rng = np.random.default_rng(0)
N = 8
X = qam_mod(rng.integers(0, 2, 2 * N), 4)
x = np.zeros(N, dtype=complex)
for n in range(N):
    for k in range(N):
        x[n] += X[k] * (np.cos(2 * np.pi * k * n / N) + 1j * np.sin(2 * np.pi * k * n / N)) / N
print(np.round(x, 3))

# %% [markdown]
# ### 4.2 This sum is the inverse DFT
#
# $$x[n] = \frac{1}{N}\sum_{k=0}^{N-1} X[k]\,e^{j2\pi kn/N} = \frac{1}{N}\sum_{k=0}^{N-1} X[k]\left(\cos\frac{2\pi kn}{N} + j\sin\frac{2\pi kn}{N}\right)$$
#
# That is the definition of the inverse discrete Fourier transform. The subcarrier frequencies $k/N$ are the sampling points of the spectrum, which is why one `np.fft.ifft` call replaces the whole oscillator bank.
# The plot compares the double loop (stems) with `np.fft.ifft` (crosses). They agree to rounding error.

# %%
def plot_ifft_equivalence(n_fft=8):
    rng = np.random.default_rng(0)
    X = qam_mod(rng.integers(0, 2, 2 * n_fft), 4)
    x_loop = np.zeros(n_fft, dtype=complex)
    for n in range(n_fft):
        for k in range(n_fft):
            x_loop[n] += X[k] * (np.cos(2 * np.pi * k * n / n_fft)
                                 + 1j * np.sin(2 * np.pi * k * n / n_fft)) / n_fft
    x_fft = np.fft.ifft(X)
    idx = np.arange(n_fft)
    err = np.max(np.abs(x_loop - x_fft))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for ax, loop, fast, part in ((a1, x_loop.real, x_fft.real, "real part"),
                                 (a2, x_loop.imag, x_fft.imag, "imaginary part")):
        ax.stem(idx, loop, label="double loop")
        ax.plot(idx, fast, "rx", markersize=9, label="np.fft.ifft")
        ax.set_xlabel("sample index n")
        ax.set_ylabel("amplitude (V)")
        ax.set_title(part)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True)
    fig.suptitle(f"N = {n_fft}: max difference {err:.1e}")
    finish(fig)


_ = plot_ifft_equivalence()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_ifft_equivalence),
             n_fft=IntSlider(value=8, min=4, max=64, step=4, continuous_update=False, description="n_fft"))

# %% tags=["hidden-test"]
rng = np.random.default_rng(0)
N = 8
X = qam_mod(rng.integers(0, 2, 2 * N), 4)
x_loop = np.zeros(N, dtype=complex)
for n in range(N):
    for k in range(N):
        x_loop[n] += X[k] * np.exp(2j * np.pi * k * n / N) / N
np.testing.assert_allclose(x_loop, np.fft.ifft(X), atol=1e-12)

# %% [markdown]
# ### 4.3 Why the FFT matters
#
# The double loop needs about $N^2$ complex multiplications. The fast Fourier transform (FFT) organises the same sum so that about $N\log_2 N$ are enough.
# For the 4096 carriers of a large OFDM symbol that is roughly 340 times less work, which is what makes OFDM cheap enough for a phone.

# %%
def plot_complexity():
    N = 2 ** np.arange(3, 13)
    naive = N.astype(float) ** 2
    fast = N * np.log2(N)
    fig, ax = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    ax.plot(N, naive, "o-", label=r"naive sum: $N^2$")
    ax.plot(N, fast, "s-", label=r"FFT: $N\log_2 N$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("number of carriers N")
    ax.set_ylabel("complex multiplications (count)")
    ax.set_title(f"N = {N[-1]}: factor {naive[-1] / fast[-1]:.0f} less work with the FFT")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True)
    finish(fig)


_ = plot_complexity()

# %% [markdown]
# ### 4.4 The transmitter in one picture
#
# The complex output of the IFFT is split into its real part (I) and imaginary part (Q). Two converters (DACs) turn them into voltages.
# The I branch is mixed with a cosine at the carrier frequency $f_0$ (the same $f_0$ as in chapter 2), the Q branch with the same carrier shifted by 90 degrees, which is $-\sin$. The sum is the real signal $s(t) = I\cos(2\pi f_0 t) - Q\sin(2\pi f_0 t)$ from chapter 2.

# %%
def plot_tx_block_diagram():
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    ax.set_xlim(0, 12.3)
    ax.set_ylim(0, 6)
    ax.axis("off")
    box = dict(boxstyle="round,pad=0.4", fc="white", ec="black")
    circ = dict(boxstyle="circle,pad=0.3", fc="white", ec="black")
    arrow = dict(arrowstyle="->")

    def link(xy, xytext):
        ax.annotate("", xy=xy, xytext=xytext, arrowprops=arrow)

    ax.text(1.2, 3.0, "QAM symbols\n$X[0] \\ldots X[N-1]$", ha="center", va="center", bbox=box)
    ax.text(3.6, 3.0, "IFFT", ha="center", va="center", bbox=box)
    ax.text(6.0, 4.65, "DAC", ha="center", va="center", bbox=box)
    ax.text(6.0, 1.35, "DAC", ha="center", va="center", bbox=box)
    ax.text(8.2, 4.65, "$\\times$", ha="center", va="center", bbox=circ)
    ax.text(8.2, 1.35, "$\\times$", ha="center", va="center", bbox=circ)
    ax.text(10.0, 3.0, "$+$", ha="center", va="center", bbox=circ)
    ax.text(11.9, 3.0, "$s(t)$", ha="center", va="center")
    link((3.0, 3.0), (2.3, 3.0))
    link((5.5, 4.4), (4.2, 3.3))
    link((5.5, 1.6), (4.2, 2.7))
    ax.text(4.55, 4.2, "$I = \\mathrm{Re}\\{x\\}$", ha="center", va="center", fontsize=9)
    ax.text(4.55, 1.8, "$Q = \\mathrm{Im}\\{x\\}$", ha="center", va="center", fontsize=9)
    link((7.9, 4.65), (6.6, 4.65))
    link((7.9, 1.35), (6.6, 1.35))
    link((8.2, 4.95), (8.2, 5.5))
    link((8.2, 1.05), (8.2, 0.5))
    ax.text(8.2, 5.7, "$\\cos(2\\pi f_0 t)$", ha="center", va="center")
    ax.text(8.2, 0.25, "$-\\sin(2\\pi f_0 t)$  (cos shifted by 90°)", ha="center", va="center")
    link((9.75, 3.2), (8.45, 4.45))
    link((9.75, 2.8), (8.45, 1.55))
    link((11.5, 3.0), (10.3, 3.0))
    finish(fig)


_ = plot_tx_block_diagram()

# %% tags=["hidden-test"]
with warnings.catch_warnings():
    warnings.simplefilter("error")
    for n_fft_ in (4, 8, 64):
        plot_ifft_equivalence(n_fft_)
    plot_complexity()
    plot_tx_block_diagram()
plt.close("all")

# %% [markdown]
# ## 5. A complete OFDM link
#
# Now we put everything together: random bits are mapped to QAM symbols, one IFFT turns each group of $N$ symbols into a time signal, the channel adds noise, and the receiver undoes every step with an FFT and a QAM decision.
# The cell below shows the whole chain in about ten lines, using 16-QAM, $N = 64$ and an SNR of 20 dB.

# %%
rng = np.random.default_rng(0)
n_fft, M = 64, 16
bits = rng.integers(0, 2, 20 * n_fft * int(np.log2(M)))    # random bits
X = qam_mod(bits, M).reshape(20, n_fft)                    # bits -> QAM symbols
tx = ofdm_tx(X)                                            # QAM -> IFFT -> time signal
noise = rng.standard_normal(tx.size) + 1j * rng.standard_normal(tx.size)
rx = tx + np.sqrt(np.mean(np.abs(tx) ** 2) / 100 / 2) * noise   # channel: noise at 20 dB SNR
Y = ofdm_rx(rx, n_fft)                                     # time signal -> FFT -> QAM symbols
bits_hat = qam_demod(Y.ravel(), M)                         # QAM -> bits
print(f"{bits.size} bits sent, {np.sum(bits != bits_hat)} bit errors")

# %% [markdown]
# The helper `run_link` (defined in the setup cell) does exactly this and also reports the bit error rate (BER) and the error vector magnitude (EVM, the RMS distance of the received symbols from the sent ones relative to the RMS of the sent ones).
# Below you see the real part of the time signal, its spectrum (flat inside the used band, steep edges: all carriers are used), and the received constellation.
# **SNR** is the signal-to-noise ratio, the mean signal power divided by the mean noise power, in dB. **M** is the constellation size (4, 16 or 64 points, so 2, 4 or 6 bits per symbol) and **n_fft** is the number of subcarriers $N$.
# Choose a larger M or a lower SNR and the points blur until the decisions fail. The bit error rate is measured on about $10^4$ random bits or more, and the title says how many.

# %%
def plot_link(n_fft=64, M=4, snr_db=30):
    n_symbols = max(20, -(-10000 // (n_fft * int(np.log2(M)))))  # at least about 10^4 bits
    res = run_link(n_fft=n_fft, M=M, snr_db=snr_db, n_symbols=n_symbols)
    tx = res["tx"]
    f, S = spectrum(tx, float(n_fft))
    mag_db = 20 * np.log10(np.abs(S) / np.abs(S).max() + 1e-6)
    pts = qam_alphabet(M)
    rms = np.sqrt(np.mean(np.abs(pts) ** 2))
    rxs = res["rx_symbols"].ravel() / rms
    ref = pts / rms
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(9, 3.5), constrained_layout=True)
    a1.plot(np.arange(3 * n_fft), tx.real[:3 * n_fft])
    a1.set_xlabel("sample index n (3 OFDM symbols)")
    a1.set_ylabel("amplitude (arb. units)")
    a1.set_title("time signal, real part")
    a1.grid(True)
    a2.plot(f, mag_db)
    a2.set_ylim(-60, 5)
    a2.set_xlabel("frequency (1/T, T = one OFDM symbol)")
    a2.set_ylabel("level (dB)")
    a2.set_title("spectrum")
    a2.grid(True)
    a3.scatter(rxs.real, rxs.imag, s=3, alpha=0.4)
    a3.scatter(ref.real, ref.imag, s=12, color="k", marker="+")
    a3.set_xlim(-1.6, 1.6)
    a3.set_ylim(-1.6, 1.6)
    a3.set_aspect("equal")
    a3.set_xlabel("I (normalised amplitude)")
    a3.set_ylabel("Q (normalised amplitude)")
    a3.set_title("received constellation")
    a3.grid(True)
    n_bits = res["bits"].size
    n_err = int(np.sum(res["bits"] != res["bits_hat"]))
    if n_err == 0:
        ber_txt = f"0 (no errors in {n_bits} bits)"
    else:
        ber_txt = f"{res['ber']:.1e} ({n_err} errors in {n_bits} bits)"
    fig.suptitle(f"N = {n_fft}, {M}-QAM, SNR = {snr_db:g} dB: bit error rate {ber_txt}", fontsize=10)
    finish(fig)


_ = plot_link()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_link),
             n_fft=Dropdown(options=[16, 64, 256], value=64, description="n_fft"),
             M=Dropdown(options=[4, 16, 64], value=4, description="M"),
             snr_db=FloatSlider(value=30, min=0, max=40, step=1, continuous_update=False, description="SNR (dB)"))

# %% tags=["hidden-test"]
assert run_link()["ber"] == 0.0
assert run_link(M=64)["ber"] == 0.0
assert run_link(M=16, snr_db=5)["ber"] > 0

# %% [markdown]
# ## 6. Why OFDM wins: multipath and the cyclic prefix
#
# Real radio signals reach the receiver on several paths. An echo that arrives a few samples late is a channel with impulse response $h = (1, 0, 0, g)$, where $g$ is the echo gain.
# The echo smears the end of one OFDM symbol into the start of the next. The remedy is the **cyclic prefix**: the last 16 samples of every symbol are copied in front of it.
# This costs capacity: 16 extra samples on top of 64 is 25 % overhead.
# The echo then only disturbs the prefix, which the receiver throws away, and the channel acts as a circular convolution.

# %% [markdown]
# ### 6.1 One complex factor per subcarrier
#
# A circular convolution in time is a multiplication in frequency: $Y[k] = H[k]\,X[k]$ with $H = \mathrm{FFT}(h)$.
# The left plot shows $|H[k]|$ for the 64 subcarriers: some are attenuated, others boosted, but each subcarrier sees just one complex factor.
# One division per subcarrier, $\hat X[k] = Y[k] / H[k]$, undoes it. This is called equalisation, and it is why OFDM needs no complicated time-domain equaliser.
# The right plot shows the received 16-QAM constellation (normalised, black crosses mark the ideal points) with the choices you make. Without noise, the error vector magnitude (EVM) shows the pure effect of the channel.

# %%
def plot_multipath(use_cp=True, equalize=True, echo_gain=0.5):
    n_fft, M = 64, 16
    h = (1.0, 0.0, 0.0, echo_gain)
    res = run_link(n_fft=n_fft, M=M, n_cp=16 if use_cp else 0, channel=h, equalize=equalize)
    H = np.fft.fft(h, n_fft)
    pts = qam_alphabet(M)
    rms = np.sqrt(np.mean(np.abs(pts) ** 2))
    rxs = res["rx_symbols"].ravel() / rms
    ref = pts / rms
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    a1.stem(np.arange(n_fft), np.abs(H))
    a1.set_ylim(0, 2)
    a1.set_xlabel("subcarrier index k")
    a1.set_ylabel(r"$|H[k]|$ (gain)")
    a1.set_title(f"channel (1, 0, 0, {echo_gain:g}): gain per subcarrier", fontsize=10)
    a1.grid(True)
    a2.scatter(rxs.real, rxs.imag, s=3, alpha=0.4)
    a2.scatter(ref.real, ref.imag, s=12, color="k", marker="+")
    a2.set_xlim(-2.2, 2.2)
    a2.set_ylim(-2.2, 2.2)
    a2.set_aspect("equal")
    a2.set_xlabel("I (normalised amplitude)")
    a2.set_ylabel("Q (normalised amplitude)")
    a2.set_title(f"prefix {'on' if use_cp else 'off'}, equaliser {'on' if equalize else 'off'}: "
                 f"EVM = {res['evm']:.2g}", fontsize=10)
    a2.grid(True)
    finish(fig)


_ = plot_multipath(use_cp=False)

# %% [markdown]
# Above, the prefix is off but the equaliser is on: the points are smeared into clouds because each symbol is disturbed by the echo of the previous one, and no per-subcarrier division can undo that.
# Below, the prefix is on (the default): the points sit exactly on the grid again. Use the controls to try all four combinations.

# %%
_ = plot_multipath()

# %% tags=["interactive"]
_ = interact(_noreturn(plot_multipath),
             use_cp=Checkbox(value=True, description="use_cp"),
             equalize=Checkbox(value=True, description="equalize"),
             echo_gain=FloatSlider(value=0.5, min=0.0, max=0.9, step=0.1, continuous_update=False, description="echo_gain"))

# %% tags=["hidden-test"]
h = (1.0, 0.0, 0.0, 0.5)
with_cp = run_link(M=16, n_cp=16, channel=h, equalize=True)
without_cp = run_link(M=16, n_cp=0, channel=h, equalize=True)
assert with_cp["ber"] == 0.0 and with_cp["evm"] < 1e-10
assert without_cp["evm"] > 1000 * with_cp["evm"] and without_cp["evm"] > 0.05

# %% [markdown]
# ## 7. Summary
#
# - Short pulses need bandwidth: halving the symbol time $T$ doubles the width of the main lobe.
# - I and Q share one carrier frequency because cosine and sine are orthogonal, so one complex number $I + jQ$ travels per symbol.
# - A carrier that is switched on for $T$ seconds has a sinc-shaped spectrum.
# - With a carrier spacing of exactly $1/T$ every sinc is zero at all other carrier frequencies. The carriers are orthogonal and need about half the bandwidth of classic FDM.
# - One IFFT replaces the bank of $N$ oscillators, and the FFT makes it cheap: $N\log_2 N$ instead of $N^2$ operations.
# - The cyclic prefix turns multipath into one complex factor per subcarrier, which a single division per carrier removes.

# %% tags=["hidden-test"]
with warnings.catch_warnings():
    warnings.simplefilter("error")
    for n_fft_ in (16, 64, 256):
        for M_ in (4, 16, 64):
            for snr_ in (0, 40):
                plot_link(n_fft_, M_, snr_)
    for cp_ in (True, False):
        for eq_ in (True, False):
            for g_ in (0.0, 0.9):
                plot_multipath(cp_, eq_, g_)
plt.close("all")
