import torch

# import torch
# from torchvision import datasets, transforms
# from torch.utils.data import DataLoader


# data_transforms = transforms.Compose([
#     transforms.Resize((224, 224)), 
#     transforms.ToTensor(),
#     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) 
# ])


# dataset_path = './images'
# full_dataset = datasets.ImageFolder(root=dataset_path, transform=data_transforms)


# train_size = int(0.8 * len(full_dataset))
# val_size = len(full_dataset) - train_size
# train_data, val_data = torch.utils.data.random_split(full_dataset, [train_size, val_size])


# train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
# val_loader = DataLoader(val_data, batch_size=64, shuffle=False)

# print(f"Ready! Detected {len(full_dataset.classes)} breeds.")


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")