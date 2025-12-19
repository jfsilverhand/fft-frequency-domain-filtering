import cv2
import numpy as np

def _magnitude_spectrum(dft_shift):
    mag = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
    mag = np.log1p(mag)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

def _dft2(gray_f32):
    dft = cv2.dft(gray_f32, flags=cv2.DFT_COMPLEX_OUTPUT)     # (H,W,2)
    return np.fft.fftshift(dft, axes=(0, 1))

def _idft2(dft_shift):
    ishift = np.fft.ifftshift(dft_shift, axes=(0, 1))
    back = cv2.idft(ishift)                                   # (H,W,2)
    return cv2.magnitude(back[:, :, 0], back[:, :, 1])         # (H,W)

def make_ideal_circular_mask(shape, d0, pass_type="low"):
    """pass_type: 'low' or 'high'"""
    h, w = shape
    cy, cx = h // 2, w // 2
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    dist2 = (y - cy) ** 2 + (x - cx) ** 2
    lpf = (dist2 <= (d0 * d0)).astype(np.float32)
    if pass_type == "low":
        return lpf
    return 1.0 - lpf

def apply_freq_filter_gray_opencv(gray_u8, mask2d):
    gray_f32 = np.float32(gray_u8)
    dft_shift = _dft2(gray_f32)

    mask = np.repeat(mask2d[:, :, None], 2, axis=2)  # (H,W,2)
    filtered = dft_shift * mask

    out = _idft2(filtered)
    out_u8 = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spec_u8 = _magnitude_spectrum(dft_shift)
    return out_u8, spec_u8

def apply_freq_filter_color_hsv_v_opencv(bgr_u8, mask2d):
    hsv = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    v_f, _ = apply_freq_filter_gray_opencv(v, mask2d)
    hsv_out = cv2.merge([h, s, v_f])
    return cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR)

def make_gaussian_mask(shape, d0, pass_type="low"):
    h, w = shape
    cy, cx = h // 2, w // 2
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    dist2 = (y - cy) ** 2 + (x - cx) ** 2
    lpf = np.exp(-dist2 / (2 * (d0 ** 2))).astype(np.float32)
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
    lpf = (1.0 / (1.0 + dist_over)).astype(np.float32)
    if pass_type == "low":
        return lpf
    return 1.0 - lpf
