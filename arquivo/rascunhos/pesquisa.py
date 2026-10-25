import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models.vision_transformer import vit_b_16, ViT_B_16_Weights
from torch_geometric.nn import GCNConv
from PIL import Image
import random

class ViT_GNN_PatchClassifier(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()

        vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        for param in vit.parameters():
            param.requires_grad = False

        self.patch_embed = vit.conv_proj
        self.encoder = vit.encoder
        self.pos_embed = vit.encoder.pos_embedding
        self.hidden_dim = vit.hidden_dim

        self.gcn1 = GCNConv(self.hidden_dim, 256)
        self.gcn2 = GCNConv(256, 128)

        self.classifier = nn.Linear(128, num_classes)
    
    def build_graph(self, patch_features):
        N = patch_features.size(0)
        grid_size = int(N ** 0.5)
        edge_index = []

        def node_id(i, j):
            return i * grid_size + j

        for i in range(grid_size):
            for j in range(grid_size):
                curr = node_id(i, j)
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ni, nj = i + dx, j + dy
                    if 0 <= ni < grid_size and 0 <= nj < grid_size:
                        neighbor = node_id(ni, nj)
                        edge_index.append([curr, neighbor])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        return edge_index

    def forward(self, x):
        B = x.size(0)
        patch_logits_all = []

        for b in range(B):
            x_b = x[b].unsqueeze(0)
            patches = self.patch_embed(x_b).flatten(2).transpose(1, 2)

            cls_token = self.pos_embed[:, 0, :].unsqueeze(1).expand(1, 1, self.hidden_dim)
            patches = torch.cat((cls_token, patches), dim=1)

            pos = self.pos_embed[:, :patches.size(1), :]
            patches = patches + pos

            encoded = self.encoder(patches).squeeze(0)
            patch_tokens = encoded[1:]

            edge_index = self.build_graph(patch_tokens).to(patch_tokens.device)

            gcn_out = F.relu(self.gcn1(patch_tokens, edge_index))
            gcn_out = F.relu(self.gcn2(gcn_out, edge_index))

            patch_logits = self.classifier(gcn_out)
            patch_logits_all.append(patch_logits)

        return patch_logits_all


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        patch_logits_list = model(images)

        all_patch_logits = []
        all_patch_labels = []

        for i in range(len(patch_logits_list)):
            logits = patch_logits_list[i]
            label = labels[i].repeat(logits.size(0))
            all_patch_logits.append(logits)
            all_patch_labels.append(label)

        all_patch_logits = torch.cat(all_patch_logits, dim=0)
        all_patch_labels = torch.cat(all_patch_labels, dim=0)

        loss = criterion(all_patch_logits, all_patch_labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


train_dataset = ImageFolder(root="C:/Users/admin/Desktop/data/images/train", transform=transform)

num_samples = 100  
random.seed(42)
subset_indices = random.sample(range(len(train_dataset)), num_samples)
train_subset = Subset(train_dataset, subset_indices)

train_loader = DataLoader(train_subset, batch_size=4, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ViT_GNN_PatchClassifier(num_classes=9).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

EPOCHS = 10

for epoch in range(EPOCHS):
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {train_loss:.4f}")

torch.save(model.state_dict(), "modelo_treinado.pth")