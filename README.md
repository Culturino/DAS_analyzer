# Traffic Analyzer (DAS Signal Processing)

A computer vision pipeline using OpenCV and skimage to detect and track moving vehicles from Distributed Acoustic Sensing (DAS) signals. 

Practice to implement Computer Vision classes.

## What is this?
This project takes raw acoustic data from fiber optic cables (DAS) and tries to map out the paths of moving vehicles. 

When a car drives past the sensor, it leaves a diagonal "streak" of noise in the time-space matrix. The goal here is to clean up all the random static, isolate those specific streaks, and get them ready so we can calculate the cars' trajectories and speeds. 

## How it works
* **Loading the Data:** I used `pandas` to stitch together the raw `.npy` files and `matplotlib` to plot the initial time-space heatmaps.
* **Frequency Analysis:** I ran a Fast Fourier Transform (FFT) on the data to check out the frequency distribution across the different channels. 
* **Computer Vision Cleanup:** The trick here was treating the time-space data like a standard 2D image. By running a Gaussian blur and some OpenCV morphological filters (Closing, Opening, and Dilation), I managed to stitch the fragmented car signals back together while wiping out most of the background noise.
* **Finding the Vehicles:** Once the image was actually readable, I used `skimage` to pull out the distinct blobs (which are the vehicles). After that, I skeletonized those blobs and passed them through a RANSAC algorithm to fit a line to them—which ultimately gives us the vehicle's trajectory.

## Setup
**Dependencies:**
```bash
pip install numpy pandas matplotlib opencv-python scikit-image
```

