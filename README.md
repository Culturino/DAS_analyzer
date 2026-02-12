# Traffic Analyzer (DAS Signal Processing)

A computer vision pipeline using OpenCV and skimage to detect and track moving vehicles from Distributed Acoustic Sensing (DAS) signals. 

Practice to implement Computer Vision classes.

## What is this?
This project takes raw acoustic data from fiber optic cables (DAS) and tries to map out the paths of moving vehicles. 

When a car drives past the sensor, it leaves a diagonal "streak" of noise in the time-space matrix. The goal here is to clean up all the random static, isolate those specific streaks, and get them ready so we can calculate the cars' trajectories and speeds. 

## How it works
* **Loading the Data:** I used `pandas` to stitch together the raw `.npy` files and `matplotlib` to plot the initial time-space heatmaps.
* **Frequency Analysis:** I ran a Fast Fourier Transform (FFT) on the data to check out the frequency distribution across the different channels. 
* **Computer Vision Cleanup:** The trick here was treating the time-space data like a standard 2D image. I stripped out the stationary background noise (baseline removal) and used OpenCV's adaptive thresholding to handle lighting/noise variations across the sensor. 
* **Directional Morphology:** Because cars move diagonally across time and space, I built custom diagonal kernels instead of using standard rectangles. Running Morphological Closing with these kernels perfectly stitched the fragmented car signals back together.
* **Finding the Vehicles:** To make the isolation perfect, I ran a Frangi vesselness filter (normally used in medical imaging to find veins) to highlight the continuous vehicle paths. Finally, I used `skimage` to pull out the distinct blobs, skeletonized them, and passed them through a RANSAC algorithm to fit a line to them—which gives us the vehicle's trajectory.

## Setup
**Dependencies:**
```bash
pip install numpy pandas matplotlib opencv-python scikit-image
```