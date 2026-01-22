import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset,DataLoader
from datasets import load_dataset
import matplotlib.pyplot as plt

dataset = load_dataset("SA61team5/ML_images")
print(dataset)
print(dataset['train'][0])

devices = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(devices)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(128, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.25, 0.25, 0.25),
    transforms.GaussianBlur(3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
])
test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

class ImageDataSet(Dataset):
    def __init__(self, hf_dataset, transform = None):
        self.hf_dataset = hf_dataset
        self.transform = transform
    
    def __len__(self):
        return len(self.hf_dataset)
    
    def __getitem__(self,idx):
        item = self.hf_dataset[idx]
        image = item['image']
        label = item['label']
        image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
train_ds = ImageDataSet(dataset['train'], transform=train_transform)
test_ds = ImageDataSet(dataset['test'],transform=test_transform)
print(len(train_ds))
print(len(test_ds))

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False)
print(len(train_loader))
print(test_loader)
print(train_transform)

images, labels = next(iter(train_loader))
print("Batch images:", images.shape)
print("Batch labels:", labels[:10])

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN,self).__init__()

        self.conv1 = nn.Conv2d(in_channels=3,out_channels=32,kernel_size=3,padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(in_channels=64,out_channels=128,kernel_size=3,padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(kernel_size=2,stride=2)
        self.fc1 = nn.Linear(in_features=128*16*16,out_features=256)
        self.bn4 = nn.BatchNorm1d(256)

        self.fc2 = nn.Linear(in_features=256,out_features=4)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()
    
    def forward(self,x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool(x)
        x = torch.flatten(x,1)
        x = self.fc1(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

model = SimpleCNN().to(devices)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr=0.0005)
print(model)

def train(model,criterion,optimizer,train_loader,epoches,device):
    model.train()
    history = {"loss": [], "accuracy": []}

    for epoch in range(epoches):
        run_loss = 0.0
        correct_preds = 0
        total = 0

        for images,labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs,labels)
            run_loss += loss.item()

            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            correct_preds += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = run_loss / len(train_loader)
        epoch_acc = correct_preds / total * 100


        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_acc)

        print(f"Epoch {epoch+1}/{epoches}    Loss: {epoch_loss:.4f}    Acc: {epoch_acc:.2f}%")

    return history

def plot_training_history(history):
    epochs = range(1, len(history['loss']) + 1)
    
    plt.figure(figsize=(12, 5))

    # Loss Plot 
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['loss'], marker='o', linewidth=2)
    plt.title("Training Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    # Accuracy Plot 
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['accuracy'], marker='o', color='green', linewidth=2)
    plt.title("Training Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

history = train(model, criterion, optimizer, train_loader, epoches=15, device=devices)

def test(model,test_loader,device):
    model.eval()
    correct_preds = 0
    total = 0

    with torch.no_grad():
        for images,labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _,preds = torch.max(outputs,1)

            correct_preds += torch.sum(preds == labels)
            total += labels.size(0)

    accuracy = correct_preds/total *100
    print(f"Test Accuracy={accuracy:.5f}%")
    return accuracy


plot_training_history(history)

test(model,test_loader,device=devices)