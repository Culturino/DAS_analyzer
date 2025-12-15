import numpy as np
import pandas as pd
from datetime import datetime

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