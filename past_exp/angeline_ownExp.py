import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
from plot_utils import plot_training_history, plot_cm_and_cr

# ============================
# NO TOUCH
# ============================

# Load dataset from HuggingFace
dataset = load_dataset("SA61team5/ML_images")

# Get class names from dataset
class_names = dataset["train"].features["label"].names
print(class_names)

train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    # transforms.RandomHorizontalFlip(),
    # transforms.RandomRotation(25),
    # transforms.RandomResizedCrop(128, scale=(0.8, 1.0)),
    # transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
    transforms.ToTensor(),
    # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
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
    
train_loader = DataLoader(FruitDataset(dataset["train"], train_transform), batch_size=32, shuffle=True)
test_loader  = DataLoader(FruitDataset(dataset["test"], test_transform), batch_size=32, shuffle=False)

#Baseline CNN Model with 2 convolutional layers
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()

        # Convolutional layers:
        # For RGB images, in_channels=3
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(p=0.3)

        # Fully Connected layers:
        # 128×128 → pool → 64×64 → pool → 32×32
        self.fc1 = nn.Linear(in_features=64 * 16 * 16, out_features=128)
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

        # Layer 3
        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool(x)    

        # Flatten feature maps
        x = x.view(x.size(0), -1)

        # Fully connected layer
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x

def train(model, loader, criterion, optimizer, epochs=5):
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
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            # Forward pass: compute predicted outputs
            outputs = model(images)
            
            # Calculate accuracy
            _, preds = outputs.max(1)
            correct_preds += (preds == labels).sum().item()
            total_samples += len(labels)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = correct_preds/total_samples
    print(f"Test Accuracy = {accuracy:.5f}")
    return accuracy, all_labels, all_preds

# Initialising model    
model = SimpleCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0025)

# Train the model for 15 epochs
history = train(model, train_loader, criterion, optimizer, epochs=15)

# Evaluate test set
test_acc, all_labels, all_preds = test(model, test_loader)

#Plot training curves
plot_training_history(history)

#Plot confusion matrix with classification report
plot_cm_and_cr(all_labels, all_preds, class_names, normalize=True)