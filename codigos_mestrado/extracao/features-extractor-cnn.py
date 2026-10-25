import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # acha config.py
import os
import numpy as np
import torch
import timm

from PIL import Image
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as transforms
import torch.nn.functional as F


# =========================================================
# DATASET
# =========================================================

class ImageDataset(Dataset):

    def __init__(self, image_paths, transform):

        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):

        return len(self.image_paths)

    def __getitem__(self, idx):

        img = Image.open(
            self.image_paths[idx]
        ).convert("RGB")

        img = self.transform(img)

        return img


# =========================================================
# TRANSFORMS
# =========================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# =========================================================
# LOAD MODEL
# =========================================================

def load_model(model_name, device):

    # -----------------------------------------------------
    # CNNs
    # -----------------------------------------------------

    cnn_map = {

        "resnet50": "resnet50",

        "resnet101": "resnet101",

        "densenet121": "densenet121",

        "efficientnet_b0": "efficientnet_b0",

        "efficientnet_b4": "efficientnet_b4",

        "convnext_base": "convnext_base",
    }

    # -----------------------------------------------------
    # Transformers
    # -----------------------------------------------------

    transformer_map = {

        # "vit": "vit_base_patch16_224",

        # "deit": "deit_base_patch16_224",

        # "cait": "cait_xxs24_224",

        # "tnt": "tnt_s_patch16_224",

        # "swin": "swin_base_patch4_window7_224",
    }

    # -----------------------------------------------------
    # DINOv2
    # -----------------------------------------------------

    if model_name == "dino":

        model = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vits14"
        )

        model.arch_type = "dino"

    # -----------------------------------------------------
    # CNN
    # -----------------------------------------------------

    elif model_name in cnn_map:

        model = timm.create_model(
            cnn_map[model_name],
            pretrained=True
        )

        model.reset_classifier(0)

        model.arch_type = "cnn"

    # -----------------------------------------------------
    # Transformer
    # -----------------------------------------------------

    elif model_name in transformer_map:

        model = timm.create_model(
            transformer_map[model_name],
            pretrained=True
        )

        model.reset_classifier(0)

        model.arch_type = "transformer"

    else:

        raise ValueError(
            f"Modelo '{model_name}' não suportado."
        )

    model.to(device)

    model.eval()

    return model


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_features(
    model,
    dataloader,
    device,
    model_name
):

    all_features = []

    with torch.no_grad():

        for batch in tqdm(
            dataloader,
            desc=f"Extraindo ({model_name})"
        ):

            batch = batch.to(device)

            # =================================================
            # DINO
            # =================================================

            if model.arch_type == "dino":

                feats = model(batch)

            # =================================================
            # CNN
            # =================================================

            elif model.arch_type == "cnn":

                feats = model.forward_features(batch)

                # CNNs normalmente retornam:
                # (B, C, H, W)

                if len(feats.shape) == 4:

                    feats = F.adaptive_avg_pool2d(
                        feats,
                        (1, 1)
                    )

                    feats = feats.flatten(1)

            # =================================================
            # TRANSFORMERS
            # =================================================

            elif model.arch_type == "transformer":

                feats = model.forward_features(batch)

                # ---------------------------------------------
                # ViT-like
                # ---------------------------------------------

                if model_name in [
                    "vit",
                    "deit",
                    "cait",
                    "tnt"
                ]:

                    feats = feats[:, 0]

                # ---------------------------------------------
                # Swin
                # ---------------------------------------------

                elif model_name == "swin":

                    feats = feats.mean(dim=(1, 2))

            # =================================================
            # NORMALIZAÇÃO
            # =================================================

            feats = F.normalize(
                feats,
                dim=1
            )

            all_features.append(
                feats.cpu()
            )

    all_features = torch.cat(
        all_features,
        dim=0
    )

    return all_features.numpy()


# =========================================================
# CREATE NPY FILES
# =========================================================

def create_npy_files(
    base_path,
    save_root,
    device,
    batch_size=32,
    num_workers=4
):

    # =====================================================
    # MODELOS
    # =====================================================

    models_to_use = [

        # CNNs
        "resnet50",
        "resnet101",
        "densenet121",
        "efficientnet_b0",
        "efficientnet_b4",
        "convnext_base",

        # Transformers
        "swin",
        "vit",

        # SSL
        "dino",
    ]

    # =====================================================
    # LOOP MODELOS
    # =====================================================

    for model_name in models_to_use:

        print("\n" + "=" * 60)
        print(f"MODELO: {model_name}")
        print("=" * 60)

        model = load_model(
            model_name,
            device
        )

        out_dir = os.path.join(save_root, model_name)
        os.makedirs(out_dir, exist_ok=True)

        # =================================================
        # LOOP PASTAS
        # =================================================

        for folder in os.listdir(base_path):

            folder_path = os.path.join(
                base_path,
                folder
            )

            if not os.path.isdir(folder_path):
                continue

            # ---------------------------------------------
            # imagens
            # ---------------------------------------------

            image_paths = [

                os.path.join(folder_path, f)

                for f in os.listdir(folder_path)

                if (
                    f.startswith("FLUO")
                    and
                    f.lower().endswith(
                        (
                            ".jpg",
                            ".jpeg",
                            ".png"
                        )
                    )
                )
            ]

            if len(image_paths) == 0:

                print(
                    f"[AVISO] Pasta '{folder}' vazia."
                )

                continue

            # ---------------------------------------------
            # dataset
            # ---------------------------------------------

            dataset = ImageDataset(
                image_paths,
                transform
            )

            dataloader = DataLoader(

                dataset,

                batch_size=batch_size,

                shuffle=False,

                num_workers=num_workers,

                pin_memory=True,
            )

            # ---------------------------------------------
            # extração
            # ---------------------------------------------

            features = extract_features(

                model=model,

                dataloader=dataloader,

                device=device,

                model_name=model_name
            )

            labels = np.full(
                len(features),
                folder
            )

            # ---------------------------------------------
            # salvar
            # ---------------------------------------------

            feature_path = os.path.join(

                out_dir,

                f"{folder}_features_{model_name}.npy"
            )

            label_path = os.path.join(

                out_dir,

                f"{folder}_labels_{model_name}.npy"
            )

            np.save(
                feature_path,
                features
            )

            np.save(
                label_path,
                labels
            )

            # ---------------------------------------------
            # logs
            # ---------------------------------------------

            print(
                f"[OK] Pasta: {folder}"
            )

            print(
                f"Imagens: {features.shape[0]}"
            )

            print(
                f"Dimensão features: {features.shape[1]}"
            )

            print(
                f"Features salvas em:\n{feature_path}"
            )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    from config import IMAGES_DIR, FEATURES_DIR

    base_path = str(IMAGES_DIR)

    save_root = str(FEATURES_DIR)

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )

    print(f"\nDevice: {device}\n")

    create_npy_files(

        base_path=base_path,

        save_root=save_root,

        device=device,

        batch_size=32,

        num_workers=4
    )