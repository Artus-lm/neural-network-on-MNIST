'''
<===================================================>

This file connects the data.py and model.py files,
all training code is here.

<===================================================>
'''

from model import MNIST_Model
import data as d
import torch, time, os
from torch.utils.data import DataLoader

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    has_labled_test = input("Do you have a labled test dataset? (y/n) ").strip()
    continue_vs_start_new = input("Do you want to continue from saved weights? (y/n) ").strip()

    trainset_name = input("train dataset filename: ")
    if has_labled_test == "y":
        testset_name = input("test dataset filename: ")
    else:
        print("Using mnist default test dataset")
        testset_name = "mnist_test.csv"
    
    percentage = 0
    min_first_epoch = 0
    test_accuracy = 0
    lr = 1e-3
    start_time = time.asctime().replace(" ", "-").replace(":", "")
    folder = ""

    if continue_vs_start_new == "y":
        folder = input("In what subfolder are the weights? ")
        percentage = input("what percentage acc did the model have? ")
        lr = float(input("what learning rate? "))
    else:
        min_first_epoch = float(input("What is the minimum acc you want to achieve on the first epoch? ")) / 100
        pth = os.path.dirname
        if not os.path.exists(f'weigths/{start_time}'):
            os.mkdir(f'weights/{start_time}')

    lowest_test_acc = float(input("From what acc on do you want to save model weights? ")) / 100
    
    train_dataset = d.get_ready_data(trainset_name)
    test_dataset = d.get_ready_data(testset_name)


    while test_accuracy < min_first_epoch:
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)

        model = MNIST_Model().to(device)

        if continue_vs_start_new == "y":
            model.load_state_dict(torch.load(f"weights/{folder}/acc{percentage}%.pth", weights_only=True))
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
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
                torch.save(model.state_dict(), f"weights/{start_time}/acc{test_accuracy:.2%}.pth")
                

            if epochs >= 50:
                break
            if test_accuracy < min_first_epoch:
                break