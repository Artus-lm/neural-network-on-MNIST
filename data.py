'''
<===================================================>

All data manipulation happens in this file

<===================================================>
'''

import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset


def get_ready_data() -> tuple[TensorDataset, TensorDataset]:
    train = pd.read_csv("mnist_train.csv")
    test = pd.read_csv("mnist_train.csv")

    test_labels = test['label'].to_numpy()
    train_labels = train['label'].to_numpy()
    
    test = test.drop(columns='label').to_numpy()
    train = train.drop(columns='label').to_numpy()

    trainX_tensor = torch.tensor(train, dtype=torch.float32).reshape(-1, 1, 28, 28)
    trainy_tensor = torch.tensor(train_labels)
    testX_tensor = torch.tensor(test, dtype=torch.float32).reshape(-1, 1, 28, 28)
    testy_tensor = torch.tensor(test_labels)


    train_dataset = TensorDataset(trainX_tensor, trainy_tensor)
    test_dataset = TensorDataset(testX_tensor, testy_tensor)

    return train_dataset, test_dataset

    ...