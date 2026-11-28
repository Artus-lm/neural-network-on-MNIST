'''
<===================================================>

This file holds all code that determines how the model operates. 
Data manipulation and training are done in other files.

<===================================================>
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

class MNIST_Model(nn.Module):

    def __init__(self, in_features):
        """
            description TODO
        """
        super().__init__()
        
        self.feature_extract = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1600, 128),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.feature_extract(x)
        x = self.classifier(x)
        return x
