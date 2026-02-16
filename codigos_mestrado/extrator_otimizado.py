import os
import numpy as np
import torch
import timm
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torch.nn.functional as F

class ImageDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)
    

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])
    

def load_model(model_name, device):
    if model_name == "dino":
        model = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vits14"
        )
        model.is_dino = True
    else:
        model_map = {
            "vit": "vit_base_patch16_224",
            "deit": "deit_base_patch16_224",
            "cait": "cait_xxs24_224",
            "tnt": "tnt_s_patch16_224",
            "swin": "swin_base_patch4_window7_224",
        }

        model = timm.create_model(
            model_map[model_name],
            pretrained=True
        )

        # Remove a cabeça de classificação
        model.reset_classifier(0)
        model.is_dino = False

    model.to(device)
    model.eval()
    return model


def extract_features(model, dataloader, device, model_name):
    all_features = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extraindo features"):
            batch = batch.to(device)

            if model.is_dino:
                feats = model(batch)

            else:
                feats = model.forward_features(batch)

                if model_name in ["vit", "deit", "cait", "tnt"]:
                    feats = feats[:, 0]

                elif model_name == "swin":
                    feats = feats.mean(dim=(1, 2))

            feats = F.normalize(feats, dim=1)
            all_features.append(feats.cpu())

    return torch.cat(all_features, dim=0).numpy()


def create_npy_files(
    base_path,
    device,
    batch_size=32,
    num_workers=4
):
    models_to_use = ["swin"]
    # models_to_use = ["vit", "deit", "cait", "tnt", "swin", "dino"]

    for model_name in models_to_use:
        print(f"\n=== Modelo: {model_name} ===")
        model = load_model(model_name, device)

        for folder in os.listdir(base_path):
            folder_path = os.path.join(base_path, folder)
            if not os.path.isdir(folder_path):
                continue

            image_paths = [
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.startswith("FLUO") and f.lower().endswith((".jpg", ".png", ".jpeg"))
            ]

            if len(image_paths) == 0:
                continue

            dataset = ImageDataset(image_paths, transform)
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )

            features = extract_features(
                model,
                dataloader,
                device,
                model_name
            )

            labels = np.full(len(features), folder)

            np.save(
                os.path.join(
                    folder_path,
                    f"{folder}_features_{model_name}.npy"
                ),
                features
            )

            np.save(
                os.path.join(
                    folder_path,
                    f"{folder}_labels_{model_name}.npy"
                ),
                labels
            )

            print(
                f"Pasta '{folder}' concluída | "
                f"{features.shape[0]} imagens | "
                f"{features.shape[1]} dimensões"
            )


if __name__ == "__main__":
    base_path = "C:/Users/admin/Desktop/mestrado/base-completa"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    create_npy_files(
        base_path=base_path,
        device=device,
        batch_size=32,   
        num_workers=4 
    )