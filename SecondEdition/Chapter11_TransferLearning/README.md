## Chapter 11 - Transfer Learning

* RLHF
* Fine Tuning
* Freeze Layers
* Load Trained Weights

## Code Example



# Transfer Learning with CNNs

## Objective

Demonstrate how a pretrained convolutional neural network (CNN)
can be adapted to a new classification problem without training
the entire network from scratch.

## Dataset

CIFAR-10 contains color images belonging to 10 classes,
including airplanes, automobiles, birds, cats, and dogs.

This example uses 2,000 training images and 1,000 testing images
to reduce computation time.

## Method

1. Load ResNet18 pretrained on ImageNet.
2. Freeze all pretrained network parameters.
3. Replace the final classification layer with a new layer
   containing 10 outputs.
4. Train only the new classification layer.
5. Evaluate classification accuracy on the test dataset.

## Key Code

Load the pretrained model:

    model = models.resnet18(weights="DEFAULT")

Freeze the pretrained parameters:

    for param in model.parameters():
        param.requires_grad = False

Replace the final classification layer:

    model.fc = nn.Linear(512, 10)

## Experiment

Run the program with pretrained weights:

    model = models.resnet18(weights="DEFAULT")

Then repeat the experiment with randomly initialized weights:

    model = models.resnet18(weights=None)

Compare the classification accuracy of both models.
Keep the remaining code unchanged to isolate the effect
of pretrained features.

## Discussion

- Why are pretrained features useful for new tasks?
- Why does freezing layers reduce training costs?
- What happens when the pretrained weights are removed?
- How could unfreezing additional layers improve performance?

## Key Takeaway

Transfer learning allows us to reuse previously learned
features to solve new problems with less training data
and computational effort.

In this example, less than 0.05% of the network parameters
are trained.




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



## LLMs


* pip install torch transformers datasets




```python




import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

data = load_dataset("stanfordnlp/imdb")

train_data = data["train"].shuffle(seed=42).select(range(200))
test_data = data["test"].shuffle(seed=42).select(range(100))

# --------------------------------------------------
# 2. Load pretrained LLM and tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# --------------------------------------------------
# 3. Freeze pretrained transformer
# --------------------------------------------------

for param in model.distilbert.parameters():
    param.requires_grad = False

# --------------------------------------------------
# 4. Prepare data
# --------------------------------------------------

def prepare(data):

    x = tokenizer(
        list(data["text"]),
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    y = torch.tensor(list(data["label"]))

    return x, y

X_train, Y_train = prepare(train_data)
X_test, Y_test = prepare(test_data)

# --------------------------------------------------
# 5. Optimizer and loss
# --------------------------------------------------

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.001
)

criterion = nn.CrossEntropyLoss()

# --------------------------------------------------
# 6. Train classification head
# --------------------------------------------------

model.eval()

for epoch in range(5):

    total_loss = 0

    for i in range(0, len(Y_train), 16):

        x = {
            k: v[i:i+16]
            for k, v in X_train.items()
        }

        y = Y_train[i:i+16]

        optimizer.zero_grad()

        output = model(**x).logits
        loss = criterion(output, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print("Epoch:", epoch + 1, "Loss:", total_loss)

# --------------------------------------------------
# 7. Evaluate
# --------------------------------------------------

with torch.no_grad():

    output = model(**X_test).logits
    predicted = output.argmax(dim=1)

    accuracy = (predicted == Y_test).float().mean()

print("Accuracy:", accuracy.item() * 100, "%")

# --------------------------------------------------
# 8. Test custom sentences
# --------------------------------------------------

sentences = [
    "This movie was absolutely wonderful.",
    "This movie was terrible and boring."
]

x = tokenizer(
    sentences, padding=True, return_tensors="pt"
)

with torch.no_grad():
    predicted = model(**x).logits.argmax(dim=1)

for sentence, label in zip(sentences, predicted):
    print(sentence, ":", "Positive" if label == 1 else "Negative")





```



