import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
import os

# 1. Setup Environment & Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32  
EPOCHS = 15
LEARNING_RATE = 0.001

# 2. Data Preparation (Fixes the NameError)
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Update 'dataset_path' to wherever your Kaggle images are
dataset_path = './images' 
if not os.path.exists(dataset_path):
    print(f"Error: Folder '{dataset_path}' not found! Check your path.")
    exit()

full_dataset = datasets.ImageFolder(root=dataset_path, transform=data_transforms)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

# 3. Load Model
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
for param in model.parameters():
    param.requires_grad = False

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 50) # Assuming 50 breeds
model = model.to(device)

# 4. Optimization & AMP (Fixed the Depreciation Warning)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
scaler = torch.amp.GradScaler('cuda') # New syntax for RTX 40-series

# 5. Training Loop
print(f"Starting training on {torch.cuda.get_device_name(0)}...")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        # Mixed Precision Training
        with torch.amp.autocast('cuda'):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {running_loss/len(train_loader):.4f}")

# 6. Save the Result
torch.save(model.state_dict(), 'cattle_breed_model.pth')
print("Finished! Your AI 'brain' is saved as cattle_breed_model.pth")