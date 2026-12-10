import torch 
import torch.nn as nn
from torchvision import datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# load FashionMNIST 
transform = transforms.Compose([transforms.ToTensor()])
train = datasets.FashionMNIST(root="./data", train=True, download=True,transform=transform)
test = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)


# create dataloader
train_loader = DataLoader(train, batch_size=64, shuffle=True)
test_loader = DataLoader(test, batch_size=64, shuffle=False)


# define 2 layer CNN
class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(32*7*7, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = torch.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# train CNN on FashionMNIST
criterion = nn.CrossEntropyLoss()
model = CNN()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for i in range(5):
    for image, label in train_loader:
        optimizer.zero_grad()
        prediction = model(image)
        loss = criterion(prediction, label)
        loss.backward()
        optimizer.step()
    print(f"Epoch {i+1}/5 completed")

    # test
    model.eval()
    correct = 0
    with torch.no_grad():
        for image, label in test_loader:
            output = model(image)
            pred = output.argmax(dim=1)
            correct += (pred == label).sum().item()
        accuracy = correct / len(test)
    print(f"Test accuracy after epoch {i+1}: {accuracy:.4f}")
        