import cv2
import numpy as np

import opencv_impl as ocv
import custom_impl as cus

def resize_power_of_two(gray, target=256):
    return cv2.resize(gray, (target, target), interpolation=cv2.INTER_AREA)

def mse(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return np.mean((a - b) ** 2)

def psnr(a, b):
    m = mse(a, b)
    if m < 1e-12:
        return 99.0
    return 10 * np.log10((255.0 ** 2) / m)

def abs_diff_img(a, b):
    return cv2.absdiff(a, b)

def make_mask(filter_type, shape, d0, pass_type, butter_n=2):
    if filter_type == "ideal":
        # opencv_impl ve custom_impl ideal maskeleri aynı formülde
        return ocv.make_ideal_circular_mask(shape, d0, pass_type=pass_type)
    if filter_type == "gaussian":
        return ocv.make_gaussian_mask(shape, d0, pass_type=pass_type)
    if filter_type == "butterworth":
        return ocv.make_butterworth_mask(shape, d0, n=butter_n, pass_type=pass_type)
    raise ValueError("filter_type must be: ideal | gaussian | butterworth")

if __name__ == "__main__":
    path = "images/test.jpg"
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"{path} bulunamadı.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Adil kıyas + custom FFT şartı için
    gray = resize_power_of_two(gray, target=256)
    bgr = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)

    # Deney parametreleri
    d0_list = [10, 30, 60]
    filter_types = ["ideal", "gaussian", "butterworth"]
    pass_type = "low"      # "low" veya "high" deneyin
    butter_n = 2

    # Sunum için tablo çıktısı
    print(f"\n=== Sweep Results | pass_type={pass_type.upper()} | size=256x256 ===")
    print("Filter       d0    MSE        PSNR(dB)")
    print("---------------------------------------")

    results = []

    for ftype in filter_types:
        for d0 in d0_list:
            mask = make_mask(ftype, gray.shape, d0, pass_type, butter_n=butter_n)

            out_ocv, _ = ocv.apply_freq_filter_gray_opencv(gray, mask)
            out_cus, _ = cus.apply_freq_filter_gray_custom(gray, mask)

            m = mse(out_ocv, out_cus)
            p = psnr(out_ocv, out_cus)

            results.append((ftype, d0, m, p))
            print(f"{ftype:<11} {d0:<4} {m:<10.4f} {p:<8.2f}")

    # Görsel gösterim için “tek senaryo” seçelim (sunumda ekran kalabalık olmasın)
    show_filter = "ideal"     # ideal | gaussian | butterworth
    show_d0 = 30

    mask = make_mask(show_filter, gray.shape, show_d0, pass_type, butter_n=butter_n)

    out_ocv, spec_ocv = ocv.apply_freq_filter_gray_opencv(gray, mask)
    out_cus, spec_cus = cus.apply_freq_filter_gray_custom(gray, mask)
    dimg = abs_diff_img(out_ocv, out_cus)

    # Renkli örnek: OpenCV HSV-V (sunum için yeterli)
    color_ocv = ocv.apply_freq_filter_color_hsv_v_opencv(bgr, mask)

    cv2.imshow("Input Gray (256x256)", gray)
    cv2.imshow("Spectrum OpenCV (log)", spec_ocv)
    cv2.imshow("Spectrum Custom (log)", spec_cus)

    cv2.imshow(f"Output OpenCV [{show_filter} {pass_type} d0={show_d0}]", out_ocv)
    cv2.imshow(f"Output Custom [{show_filter} {pass_type} d0={show_d0}]", out_cus)
    cv2.imshow("abs(OpenCV - Custom)", dimg)

    cv2.imshow("Input Color", bgr)
    cv2.imshow("Color (HSV-V filtered) [OpenCV]", color_ocv)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
