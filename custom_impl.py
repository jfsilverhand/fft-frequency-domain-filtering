import numpy as np

def _fft1d(x):
    x = np.asarray(x, dtype=np.complex128)
    n = x.size
    if n <= 1:
        return x
    if n % 2 != 0:
        raise ValueError("FFT için uzunluk 2'nin kuvveti olmalı (power of 2).")
    even = _fft1d(x[::2])
    odd = _fft1d(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(n) / n)
    return np.concatenate([even + factor[: n // 2] * odd,
                           even + factor[n // 2:] * odd])

def _ifft1d(X):
    X = np.asarray(X, dtype=np.complex128)
    n = X.size
    return np.conjugate(_fft1d(np.conjugate(X))) / n

def fft2d(img):
    """img: 2D real/complex array -> 2D complex FFT"""
    a = np.asarray(img, dtype=np.complex128)
    # rows
    a = np.array([_fft1d(row) for row in a])
    # cols
    a = np.array([_fft1d(col) for col in a.T]).T
    return a

def ifft2d(F):
    """F: 2D complex -> 2D complex spatial"""
    a = np.asarray(F, dtype=np.complex128)
    a = np.array([_ifft1d(row) for row in a])
    a = np.array([_ifft1d(col) for col in a.T]).T
    return a

def fftshift2(F):
    return np.fft.fftshift(F)

def ifftshift2(F):
    return np.fft.ifftshift(F)

def magnitude_spectrum(F_shift):
    mag = np.log1p(np.abs(F_shift))
    mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-12)
    return (mag * 255).astype(np.uint8)

def make_ideal_circular_mask(shape, d0, pass_type="low"):
    h, w = shape
    cy, cx = h // 2, w // 2
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    dist2 = (y - cy) ** 2 + (x - cx) ** 2
    lpf = (dist2 <= (d0 * d0)).astype(np.float64)
    if pass_type == "low":
        return lpf
    return 1.0 - lpf

def apply_freq_filter_gray_custom(gray_u8, mask2d):
    img = gray_u8.astype(np.float64)

    F = fft2d(img)
    F_shift = fftshift2(F)

    G_shift = F_shift * mask2d
    g = ifft2d(ifftshift2(G_shift))

    out = np.abs(g)
    out = (out - out.min()) / (out.max() - out.min() + 1e-12)
    out_u8 = (out * 255).astype(np.uint8)

    spec_u8 = magnitude_spectrum(F_shift)
    return out_u8, spec_u8

def make_gaussian_mask(shape, d0, pass_type="low"):
    h, w = shape
    cy, cx = h // 2, w // 2
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    dist2 = (y - cy) ** 2 + (x - cx) ** 2
    lpf = np.exp(-dist2 / (2 * (d0 ** 2))).astype(np.float64)
    if pass_type == "low":
        return lpf
    return 1.0 - lpf

def make_butterworth_mask(shape, d0, n=2, pass_type="low"):
    h, w = shape
    cy, cx = h // 2, w // 2
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    dist_over = (dist / max(d0, 1e-6)) ** (2 * n)
    lpf = 1.0 / (1.0 + dist_over)
    if pass_type == "low":
        return lpf
    return 1.0 - lpf
