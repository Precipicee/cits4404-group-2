import pandas as pd 
import os 
import re # Regex

def import_data(data_path: str, type: str ="min") -> dict:
    all_files = os.listdir(data_path)
    keep_files = []
    raw_data = {}

    for file_name in all_files:
        if type in file_name:
            keep_files.append(os.path.join(data_path, file_name))


    for file in keep_files:
        name = re.search(r'\d{4}', file)
        file_df = pd.read_csv(file)
        
        close = file_df["close"]

        if name: # If not None
            raw_data[name.group(0)] = close.to_numpy()
        
    return raw_data
