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

    labels = dataset['label'].to_numpy()
    dataset = dataset.drop(columns='label').to_numpy()

    X_tensor = torch.tensor(dataset, dtype=torch.float32).reshape(-1, 1, 28, 28)
    y_tensor = torch.tensor(labels)

    dataset = TensorDataset(X_tensor, y_tensor)

    return dataset


    ...