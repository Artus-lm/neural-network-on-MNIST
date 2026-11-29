'''
<===================================================>

All data manipulation happens in this file

<===================================================>
'''

import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset


def get_ready_data(file: str) -> TensorDataset:
    dataset = pd.read_csv(file)
   
    if 'label' in dataset.columns:
        X_dataset = dataset.drop(columns='label').to_numpy()
        X_tensor = torch.tensor(X_dataset, dtype=torch.float32).reshape(-1, 1, 28, 28)
        
        y_dataset = dataset['label'].to_numpy()
        y_tensor = torch.tensor(y_dataset)
        
        dataset = TensorDataset(X_tensor, y_tensor)
    else:
        X_tensor = torch.tensor(dataset.to_numpy(), dtype=torch.float32).reshape(-1, 1, 28, 28)
        dataset = TensorDataset(X_tensor)

    return dataset





    ...