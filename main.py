import glob
import numpy as np
import matplotlib.pyplot as plt
from data_loader import loader, plotter
from signal_processing import preprocess_signal, apply_morphology, fft_image, extract_individual_blobs

def main():
    path_out = './dataset/'
    file_list = glob.glob(path_out + "*")
    file_list.sort()
    
    if len(file_list) == 0:
        print("no files found")
        return

    lister1 = [10, 23]
    df1 = loader(lister1, file_list)
    df1_data = df1.values 

    plotter(df1, df1_data)
    plt.show()

    preprocessed_data = preprocess_signal(df1_data, (11, 1))
    postprocessed_data = apply_morphology(preprocessed_data, (60, 2), (5, 3), (40, 10))
    
    freqs, mag = fft_image(postprocessed_data, dt=0.0016)

    blobs = extract_individual_blobs(postprocessed_data, min_area=700)
    print(f"found {len(blobs)} vehicles")

if __name__ == "__main__":
    main()