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