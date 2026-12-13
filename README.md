# Frequency-Domain Image Filtering: FFT from Scratch vs. OpenCV

Low-pass and high-pass filtering of grayscale images in the frequency domain, with a hand-written FFT checked against an OpenCV-based implementation of the same pipeline.

## What is in here

- `custom_impl.py`: recursive radix-2 Cooley-Tukey 1D FFT in NumPy, extended to 2D (rows, then columns), with the inverse FFT (via conjugation), fftshift/ifftshift and a log-scaled magnitude spectrum. It also builds the frequency masks: ideal, Gaussian and Butterworth, each as low-pass or high-pass.
- `opencv_impl.py`: the same filtering pipeline implemented with OpenCV, plus a color variant that filters the V channel in HSV.
- `compare.py`: runs both implementations on the same image and mask, and reports MSE and PSNR between the two outputs.

## What `compare.py` does

1. Loads `images/test.jpg` and resizes it to 256x256 (the custom FFT needs power-of-two sizes).
2. Sweeps three filter types (ideal, Gaussian, Butterworth with n=2) and three cutoff radii (d0 = 10, 30, 60) in low-pass mode. Switch `pass_type` to `"high"` for high-pass.
3. Prints a table with the MSE and PSNR between the OpenCV output and the custom output for every combination.
4. Opens windows for one scenario (ideal low-pass, d0 = 30): input, both spectra, both outputs, their absolute difference, and a color example.

## Run

```bash
pip install -r requirements.txt
python compare.py
```

## Notes and limitations

- Both implementations use the same masks, so the comparison checks the FFT and filtering code against each other, not against a ground truth.
- The custom FFT is a plain Python recursion and is much slower than OpenCV. It only accepts power-of-two image sizes.
- Results are not stored in the repository: run the script to see the numbers.
- Some code comments and error messages are in Turkish.
