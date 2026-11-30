## Chapter 11 - Transfer Learning

* RLHF
* Fine Tuning
* Freeze Layers
* Load Trained Weights

## Code Example


```python







import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset

# --------------------------------------------------
# 1. Dataset
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

train_data = datasets.CIFAR10(
    root="./data", train=True,
    download=True, transform=transform
)

test_data = datasets.CIFAR10(
    root="./data", train=False,
    download=True, transform=transform
)

# Small dataset for fast demonstration
train_data = Subset(train_data, range(2000))
test_data = Subset(test_data, range(1000))

train_loader = DataLoader(
    train_data, batch_size=64, shuffle=True
)

test_loader = DataLoader(
    test_data, batch_size=64
)

# --------------------------------------------------
# 2. Load pretrained CNN
# --------------------------------------------------

model = models.resnet18(weights="DEFAULT")

# --------------------------------------------------
# 3. Freeze all pretrained weights
# --------------------------------------------------

for param in model.parameters():
    param.requires_grad = False

# --------------------------------------------------
# 4. Replace the final classification layer
# --------------------------------------------------

# ImageNet: 1000 classes
# CIFAR-10: 10 classes

model.fc = nn.Linear(512, 10)

# --------------------------------------------------
# 5. Loss and optimizer
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.fc.parameters(), lr=0.001
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)

# --------------------------------------------------
# 6. Training
# --------------------------------------------------

# Keep pretrained BatchNorm statistics frozen
model.eval()

for epoch in range(5):

    total_loss = 0

    for x, y in train_loader:

        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        output = model(x)
        loss = criterion(output, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print("Epoch:", epoch + 1,
          "Loss:", total_loss / len(train_loader))

# --------------------------------------------------
# 7. Testing
# --------------------------------------------------

correct = 0
total = 0

with torch.no_grad():

    for x, y in test_loader:

        x, y = x.to(device), y.to(device)

        output = model(x)
        predicted = output.argmax(dim=1)

        correct += (predicted == y).sum().item()
        total += y.size(0)

print("Accuracy:", 100 * correct / total, "%")

# --------------------------------------------------
# 8. Count trainable parameters
# --------------------------------------------------

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)






```







