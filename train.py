'''
<===================================================>

This file connects the data.py and model.py files,
all training code is here.

<===================================================>
'''

import pandas as pd
from model import MNIST_Model
import data as d
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    continue_vs_start_new = input("Do you want to continue from saved weights? (y/n) ")

    
    
    train_dataset = d.get_ready_data("mnist_train.csv")
    test_dataset = d.get_ready_data("mnist_test.csv")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)

    model = MNIST_Model().to(device)

    if continue_vs_start_new == "y":
        percentage = input("what percentage acc did the model have? ")
        lr = float(input("what learning rate? "))
        model.load_state_dict(torch.load(f"weights/testAcc{percentage}%.pth", weights_only=True))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        lowest_test_acc = float(percentage) / 100
        print(lowest_test_acc)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        lowest_test_acc = 0.95
    criterion = torch.nn.CrossEntropyLoss()
    epochs = 0
    epoch_since_best_acc = 0


    while True:
        epochs += 1 #count epochs
        epoch_since_best_acc += 1

        model.train()
        train_loss = 0.0


        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        test_loss = 0.0
        correct = 0

        with torch.inference_mode():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                outputs = model(inputs)
                test_loss += criterion(outputs, targets).item()

                preds = outputs.argmax(dim=1)
                correct += (preds == targets).sum().item()

        avg_train_loss = train_loss / len(train_loader)
        avg_test_loss   = test_loss / len(test_loader)
        test_accuracy   = correct / len(test_dataset)

        print(
            f"Epoch: {epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Test Loss: {avg_test_loss:.4f} | "
            f"Test Acc: {test_accuracy:.2%}"
            )

        if test_accuracy >= lowest_test_acc:
            lowest_test_acc = test_accuracy
            epoch_since_best_acc = 0
            torch.save(model.state_dict(), f"weights/testAcc{test_accuracy:.2%}.pth")
            

        if epoch_since_best_acc >= 15:
            break

    
