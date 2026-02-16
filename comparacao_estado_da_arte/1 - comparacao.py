import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, datasets
from torch.utils.data import DataLoader
import torch.nn.functional as F
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

# --- Augmentations pesadas (treino) ---
train_transform = A.Compose([
    A.Transpose(p=0.5),
    A.Flip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.MotionBlur(p=0.2),
    A.MedianBlur(blur_limit=3, p=0.1),
    A.GaussianBlur(p=0.2),
    A.GaussNoise(p=0.2),
    A.OpticalDistortion(p=0.3),
    A.GridDistortion(p=0.3),
    A.ElasticTransform(p=0.3),
    A.CLAHE(p=0.2),
    A.HueSaturationValue(p=0.3),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=30, p=0.5),
    A.Cutout(num_holes=2, max_h_size=32, max_w_size=32, p=0.5),
    A.Resize(224, 224),
    ToTensorV2(),
])

# --- Transform mais leve (val/test) ---
test_transform = A.Compose([
    A.Resize(224, 224),
    ToTensorV2(),
])

# --- Adaptador para Albumentations + ImageFolder ---
class AlbumentationsDataset(datasets.ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root)
        self.albumentations_transform = transform

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = np.array(Image.open(path).convert("RGB"))

        if self.albumentations_transform:
            image = self.albumentations_transform(image=image)["image"]

        return image, label

# --- Carregar datasets ---
train_dataset = AlbumentationsDataset("dataset/train", transform=train_transform)
test_dataset  = AlbumentationsDataset("dataset/test", transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=16, shuffle=False)

num_classes = len(train_dataset.classes)

# --- Modelo Ensemble ---
class EnsembleResNets(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.resnet1 = models.resnet18(pretrained=True)
        self.resnet2 = models.resnet34(pretrained=True)

        self.resnet1 = nn.Sequential(*list(self.resnet1.children())[:-1])
        self.resnet2 = nn.Sequential(*list(self.resnet2.children())[:-1])

        self.fc1 = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, num_classes))
        self.fc2 = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, num_classes))

    def forward(self, x):
        f1 = self.resnet1(x).view(x.size(0), -1)
        f2 = self.resnet2(x).view(x.size(0), -1)

        out1 = self.fc1(f1)
        out2 = self.fc2(f2)

        out = (F.softmax(out1, dim=1) + F.softmax(out2, dim=1)) / 2
        return out

# --- Treino/Eval (igual ao seu código anterior) ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EnsembleResNets(num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(2):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

model.eval()
correct, total = 0, 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

print(f"Acurácia no teste: {100*correct/total:.2f}%")