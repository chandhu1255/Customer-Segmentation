import pandas as pd 
import numpy as np
from src.config import file_path

def load_data(file_path=file_path):
    try:
        data=pd.read_csv(file_path)
        if data.isnull().any().any():
            print("WARNING: Missing values found. Dropping rows with NaN.")
            data.dropna(inplace=True)
        data.drop(columns=['CustomerID', 'Gender'], inplace=True, errors='ignore')
        return data
    except FileNotFoundError:
        print(f"ERROR: The file at {file_path} was not found.")
        return None
            
