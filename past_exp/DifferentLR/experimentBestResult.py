import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset, concatenate_datasets
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support



# ============================
# Experiment 2 – Expanding Each Class to 100 Images
# Training Dataset: Apple / Banana / Orange / Mixed (100 each)
# Purpose: Determine whether increasing the dataset size to 100 images per class would improve model accuracy
# ============================

# Load dataset from HuggingFace
dataset = load_dataset("SA61team5/ML_images")

limit = 100
train_dataset = concatenate_datasets([
    dataset["train"]
        .filter(lambda x: x["label"] == c)  
        .select(range(limit))                  
    for c in range(4)                       
])

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# Convert HuggingFace dataset to PyTorch format
class FruitDataset(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, transform):
        self.ds = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item["image"].convert("RGB")      
        label = item["label"]
        img = self.transform(img)

        return img, label
    
train_loader = DataLoader(FruitDataset(train_dataset, transform), batch_size=32, shuffle=True)
test_loader  = DataLoader(FruitDataset(dataset["test"], transform), batch_size=32, shuffle=False)

#Baseline CNN Model with 2 convolutional layers
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()

        # Convolutional layers:
        # For RGB images, in_channels=3
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully Connected layers:
        # 128×128 → pool → 64×64 → pool → 32×32
        self.fc1 = nn.Linear(in_features=32 * 32 * 32, out_features=128)
        self.fc2 = nn.Linear(in_features=128, out_features=4)
        self.relu = nn.ReLU()

    def forward(self, x):

        # Layer 1:
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)   

        # Layer 2
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)   

        # Flatten feature maps
        x = x.view(-1, 32 * 32 * 32)

        # Fully connected layer
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x

def train(model, loader, criterion, optimizer, epochs=10):
    model.train()
    history = {'loss': [], 'accuracy': []}
    
    for epoch in range(epochs):
        samples_trained = 0
        run_loss = 0
        correct_preds = 0
        total_samples = len(loader.dataset)

        for images, labels in loader:
            # Forward pass: compute predicted outputs
            outputs = model(images)

            # Compute loss
            loss = criterion(outputs, labels)
            run_loss += loss.item()*len(labels)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Calculate stats
            _, preds = outputs.max(1)
            samples_trained += len(labels)
            correct_preds += (preds == labels).sum().item()
        
        epoch_loss = run_loss / samples_trained
        epoch_acc = correct_preds / samples_trained
        history['loss'].append(epoch_loss)
        history['accuracy'].append(epoch_acc)
        
        print(f"Epoch {epoch+1} ({samples_trained}/{total_samples}): Loss={epoch_loss:.5f}, Accuracy={epoch_acc:.5f}")
    
    return history

def test(model, loader):
    model.eval()
    correct_preds = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            # Forward pass: compute predicted outputs
            outputs = model(images)
            
            # Calculate accuracy
            _, preds = outputs.max(1)
            correct_preds += (preds == labels).sum().item()
            total_samples += len(labels)
    
    accuracy = correct_preds/total_samples
    print(f"Test Accuracy = {accuracy:.5f}")
    return accuracy

#Collect predictions & labels from test set
def get_predictions(model, loader):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_labels), np.array(all_preds)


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

def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

def plot_prf_heatmap(y_true, y_pred, class_names):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None
    )

    metrics = np.vstack([precision, recall, f1])

    plt.figure(figsize=(8, 4))
    sns.heatmap(
        metrics,
        annot=True,
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=["Precision", "Recall", "F1-Score"]
    )
    plt.title("Precision / Recall / F1-Score Heatmap")
    plt.tight_layout()
    plt.show()



# Initialising model    
model = SimpleCNN()
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.003)

# Train the model for 10 epochs
history = train(model, train_loader, criterion, optimizer, epochs=10)

plot_training_history(history)

# Evaluate test set
test_acc = test(model, test_loader)

# Class labels (adjust if needed)
class_names = ["Apple", "Banana", "Orange", "Mixed"]

# Get predictions
y_true, y_pred = get_predictions(model, test_loader)

# Confusion Matrix
plot_confusion_matrix(y_true, y_pred, class_names)

# Precision / Recall / F1 heatmap
plot_prf_heatmap(y_true, y_pred, class_names)



