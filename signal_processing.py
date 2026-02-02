import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from skimage.measure import LineModelND, ransac, label, regionprops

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
    plt.tight_layout()
    plt.show()
    
    return freqs, magnitude

def preprocess_signal(data, blur_size):
    data_centered = data - np.median(data, axis=0, keepdims=True)
    data_abs = np.abs(data_centered)
    
    norm_data = cv2.normalize(data_abs, None, 0, 255, cv2.NORM_MINMAX)
    norm_data = np.uint8(norm_data)

    data_smooth = cv2.medianBlur(norm_data, 3)
    blurred = cv2.GaussianBlur(data_smooth, blur_size, 0)
    
    binarized = cv2.adaptiveThreshold(
        blurred, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 
        31, 2
    )
    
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

def extract_individual_blobs(mask, min_area=700):
    labeled = label(mask)
    regions = regionprops(labeled)
    blobs = []
    
    for r in regions:
        if r.area >= min_area:
            blob = np.zeros_like(mask, np.uint8)
            ys, xs = r.coords[:,0], r.coords[:,1]
            blob[ys, xs] = 1
            blobs.append(blob)
    return blobs

def extract_edges(blob):
    skel = skeletonize(blob > 0).astype(np.uint8)
    edge_raw = cv2.Laplacian(skel, ddepth=cv2.CV_16S, ksize=3)
    y, x = np.nonzero(edge_raw)
    return np.column_stack([x, y])

def ransac_single_blob(edge_points):
    if len(edge_points) < 2:
        return None, None
        
    model, inliers = ransac(edge_points, LineModelND, min_samples=2, residual_threshold=3, max_trials=500)

    if inliers.sum() < 50:
        return None, None
        
    return model.params, inliers