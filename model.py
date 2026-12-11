import torch 
import torch.nn as nn
from torchvision import datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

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

torch.save(model.state_dict(), "model.pth")
model.load_state_dict(torch.load("model.pth"))
model.eval()

hook_data = {}
def forward_hook(module, input, output):
    hook_data["activations"] = output.detach()

model.conv2.register_forward_hook(forward_hook)

def backward_hook(module, grad_input, grad_output):
    hook_data["gradients"] = grad_output[0].detach()

model.conv2.register_full_backward_hook(backward_hook)

img, label = test[0]
img = img.unsqueeze(0)
logits = model(img)

print(hook_data["activations"].shape)

target_class = logits.argmax(dim=1).item()
model.zero_grad()
logits[0, target_class].backward()
print(hook_data["gradients"].shape)

# turn activations and gradients into heatmap

global_average_pool = torch.mean(hook_data["gradients"], dim=(2,3), keepdim=True)
print(global_average_pool.shape)

weighted_sum = torch.sum(global_average_pool * hook_data["activations"], dim=1, keepdim=True)
cam = torch.relu(weighted_sum)

# upsample
cam = torch.nn.functional.interpolate(cam, size=(28,28), mode="bilinear", align_corners=False)
cam = cam.squeeze((0,1))
cam = cam - cam.min()
cam /= cam.max() + 1e-8

img = img.squeeze().numpy()
heatmap = cam.numpy()

classes = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

fig, axes = plt.subplots(1, 2, figsize=(8,4))

axes[0].imshow(img, cmap="gray")
axes[0].set_title(f"Actual: {classes[label]}")
axes[0].axis("off")

axes[1].imshow(img, cmap="gray")
axes[1].imshow(heatmap, cmap="jet", alpha=0.5)
axes[1].set_title(f"Predicted: {classes[target_class]}")
axes[1].axis("off")

plt.tight_layout()
plt.savefig("gradcam_result.png")
plt.show()

