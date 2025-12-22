import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from datetime import datetime

def set_axis(data_array, num_labels=7):
    num_points = data_array.shape[0]
    step = int(num_points / (num_labels - 1))
    x_positions = np.arange(0, num_points, step)
    x_labels = data_array[::step]
    return x_positions, x_labels

def loader(index_range, file_list):
    dx = 5.106500953873407
    dt = 0.0016
    data_chunks = []
    
    first_filename = file_list[index_range[0]]
    for file_path in file_list[index_range[0]:index_range[1]]:
        data_chunks.append(np.load(file_path))
        
    merged_data = np.concatenate(data_chunks)
    time_str = first_filename.split("/")[-1].split(".")[0]
    time_start = datetime.strptime('2024-05-07 ' + time_str, "%Y-%m-%d %H%M%S")
    
    time_index = pd.date_range(start=time_start, periods=len(merged_data), freq=f'{dt}s')
    space_columns = np.arange(len(merged_data[0])) * dx
    
    df = pd.DataFrame(data=merged_data, index=time_index, columns=space_columns)
    return df

def plotter(df, raw_data):
    df = pd.DataFrame(data=raw_data, index=df.index, columns=df.columns)
    fig = plt.figure(figsize=(12, 16))
    ax = plt.axes()

    low, high = np.percentile(df, [3, 99])
    norm = Normalize(vmin=low, vmax=high, clip=True)

    im = ax.imshow(df, interpolation='none', aspect='auto', norm=norm)
    plt.ylabel('time')
    plt.xlabel('space [m]')

    cax = fig.add_axes([ax.get_position().x1+0.06, ax.get_position().y0, 0.02, ax.get_position().height])
    plt.colorbar(im, cax=cax)
    
    x_positions, x_labels = set_axis(df.columns)
    ax.set_xticks(x_positions, np.round(x_labels))
    
    y_positions, y_labels = set_axis(df.index.time)
    ax.set_yticks(y_positions, y_labels)
    
    return fig, ax