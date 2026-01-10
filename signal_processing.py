import numpy as np
import cv2
import matplotlib.pyplot as plt

def fft_image(data, dt=0.0016, vmin=None, vmax=None):
    time_steps, channels = data.shape
    fs = 1.0 / dt
    centered_data = data - data.mean(axis=0, keepdims=True)

    freqs = np.fft.rfftfreq(time_steps, dt)
    fft_vals = np.fft.rfft(centered_data, axis=0)
    magnitude = np.abs(fft_vals)

    plt.figure(figsize=(24, 6))
    plt.imshow(magnitude.T, aspect='auto', origin='lower', extent=[freqs[0], freqs[-1], 0, channels], 
               vmin=vmin, vmax=vmax, cmap='viridis')
    plt.colorbar(label="FFT magnitude")
    plt.xlabel("Frequency")
    plt.ylabel("Channel")
    plt.title("FFT Magnitude per Channel")
    plt.tight_layout()
    plt.show()
    
    return freqs, magnitude

def preprocess_signal(data, threshold_val, blur_size):
    blurred = cv2.GaussianBlur(data, blur_size, 0)
    binarized = (blurred > threshold_val * 1e-7).astype(np.float32)
    resized = cv2.resize(binarized, None, fx=10, fy=0.01).astype(np.uint8)
    return resized

def apply_morphology(data, open_size, close_size, dilate_size):
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, open_size)
    close_kernel = np.ones(close_size)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, dilate_size)

    closed = cv2.morphologyEx(data, cv2.MORPH_CLOSE, open_kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, close_kernel)
    dilated = cv2.dilate(opened, dilate_kernel)
    return dilated