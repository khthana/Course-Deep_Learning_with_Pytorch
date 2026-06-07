import os
from glob import glob
from PIL import Image
from pathlib import Path
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
import shutil
import torch
from torchvision import transforms
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F

# Check if CUDA is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

directory = "deep-learning-skooldio/"
path = os.path.join(directory, "thai-handwritten-dataset", "*", "*")
all_file = glob(path)

train_paths, test_paths = train_test_split(all_file, test_size=0.1, random_state=42)

for i in range(10):
    os.makedirs(f"data/train/{i}", exist_ok=True)
    os.makedirs(f"data/validation/{i}", exist_ok=True)

def copy_to_destination(src_paths, dst_path: str = "data/train/"):
    for path in tqdm(src_paths):
        path = Path(path)
        if path.parent.name == "10":
            parent_dir = "0"
        else:
            parent_dir = path.parent.name
        shutil.copy(path, os.path.join(dst_path, parent_dir, path.name))

copy_to_destination(train_paths, "data/train/")
copy_to_destination(test_paths, "data/validation/")

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Grayscale(),
    transforms.ToTensor()
])

class ThaiDigitData(Dataset):
    def __init__(self, im_dir: str, transform=None):
        self.im_dir = im_dir
        self.transform = transform
        self.im_labels = [(im, Path(im).parent.name) for im in glob(os.path.join(im_dir, "*", "*"))]

    def __len__(self):
        return len(self.im_labels)

    def __getitem__(self, idx):
        image, label = self.im_labels[idx]
        label = int(label)
        image = Image.open(image)
        if self.transform:
            image = 1 - self.transform(image)
        return image, label

training_data = ThaiDigitData("data/train/", transform=transform)
validation_data = ThaiDigitData("data/validation/", transform=transform)

train_loader = DataLoader(training_data, batch_size=16, shuffle=True)
val_loader = DataLoader(validation_data, batch_size=16, shuffle=False)

class ThaiDigitNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 100)
        self.fc2 = nn.Linear(100, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x

# Create training loop function
def train(model, n_epochs, loss_function, optimizer, train_loader, validation_loader):
    training_logs = {"train_loss": [],  "train_acc": [], "val_loss": [], "val_acc": []}
    print("-"*80)
    for epoch in range(1, n_epochs+1):
        # training
        model.train()
        train_loss, correct = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)  # Move data to GPU
            pred = model(images)
            loss = loss_function(pred, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            correct += (pred.argmax(1) == labels).float().sum().item()
        # save training logs
        training_logs["train_loss"].append(train_loss / len(train_loader))
        training_logs["train_acc"].append(correct / len(train_loader.dataset))

        # validation
        model.eval()
        val_loss, correct = 0, 0
        with torch.no_grad():
            for images, labels in validation_loader:
                images, labels = images.to(device), labels.to(device)  # Move data to GPU
                pred = model(images)
                val_loss += loss_function(pred, labels).item()
                correct += (pred.argmax(1) == labels).float().sum().item()
        # save validation logs
        training_logs["val_loss"].append(val_loss / len(val_loader))
        training_logs["val_acc"].append(correct / len(validation_loader.dataset))

        if epoch % 10 == 0:
            print(f"Epochs {epoch}".ljust(10),
                  f"train loss {training_logs['train_loss'][-1]:.5f}",
                  f"train acc {training_logs['train_acc'][-1]:.5f}",
                  f"val loss {training_logs['val_loss'][-1]:.5f}",
                  f"val acc {training_logs['val_acc'][-1]:.5f}",
                  )
            print("-"*80)
    return model, training_logs

n_epoch = 100

net = ThaiDigitNN().to(device)  # Move the model to GPU
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
net, net_history = train(net, n_epoch, loss_fn, optimizer, train_loader, val_loader)
