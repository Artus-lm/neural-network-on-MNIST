import data as d
from model import MNIST_Model
import torch
from torch.utils.data import DataLoader

if __name__ == "__main__":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        test_dataset = d.get_ready_data("comp_test.csv")
        test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)

        model = MNIST_Model().to(device)
        model.load_state_dict(torch.load(f"weights/testAcc100.00%.pth", weights_only=True))
        model.eval()

        all_preds = []

        with torch.inference_mode():
            for inputs, in test_loader:
                inputs = inputs.to(device)
                
                outputs = model(inputs)
                preds = outputs.argmax(1)

                all_preds.append(preds.cpu())

        all_preds_1d = torch.cat(all_preds, dim=0) 

        with open("answers.csv", "w") as f:
            f.write("ImageId,Label")
            for i in range(len(all_preds_1d)):
                 f.write(f"\n{i+1},{all_preds_1d[i]}")

                
