"""
Feature extraction — ViT variants + DINOv2 + CLIP
==================================================
Pré-requisitos:
    pip install timm torch torchvision tqdm Pillow
    pip install git+https://github.com/openai/CLIP.git   # apenas para CLIP

Modelos disponíveis:
    "vit"        → vit_base_patch16_224       (timm)
    "deit"       → deit_base_patch16_224      (timm)
    "cait"       → cait_xxs24_224             (timm)
    "tnt"        → tnt_s_patch16_224          (timm)
    "swin"       → swin_base_patch4_window7_224 (timm)
    "dino"       → dinov2_vits14              (torch.hub)
    "clip_vitb32" → ViT-B/32                  (openai/clip)

Saída por classe:
    {folder}_features_{model_name}.npy   — shape (N, D), float32, L2-norm
    {folder}_labels_{model_name}.npy     — shape (N,), dtype str

Compatibilidade com o pipeline de classificação:
    O nome do arquivo segue o padrão esperado por load_class():
        {CLASS}_features_{model_name}.npy
    Para CLIP, model_name = "clip_vitb32", logo:
        BCC_features_clip_vitb32.npy, MEL_features_clip_vitb32.npy, ...
"""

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
# TRANSFORM PADRÃO — ImageNet (usado por todos exceto CLIP)
# =========================================================
# CLIP usa seu próprio preprocess retornado por clip.load().
# Não aplicar este transform a features CLIP.

IMAGENET_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# =========================================================
# DATASET
# =========================================================

class ImageDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform   = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)


# =========================================================
# LOAD MODEL
# =========================================================

def load_model(model_name: str, device: torch.device):
    """
    Carrega o modelo e retorna (model, transform).

    Para modelos timm/DINO, transform = IMAGENET_TRANSFORM.
    Para CLIP, transform = preprocess retornado por clip.load()
    (224×224, normalização CLIP — diferente do ImageNet).

    Flags no objeto model:
        model.is_dino  : bool — usa model(batch) direto
        model.is_clip  : bool — usa model.encode_image(batch)
    """

    if model_name == "dino":
        model = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vits14"
        )
        model.is_dino = True
        model.is_clip = False
        transform = IMAGENET_TRANSFORM

    elif model_name == "clip_vitb32":
        # CLIP não é carregado via timm — usa a biblioteca openai/clip.
        # clip.load() retorna (model, preprocess) onde preprocess já
        # inclui Resize, CenterCrop, ToTensor e normalização CLIP.
        try:
            import clip
        except ImportError:
            raise ImportError(
                "Biblioteca CLIP não encontrada. Instale com:\n"
                "  pip install git+https://github.com/openai/CLIP.git"
            )

        model, preprocess = clip.load("ViT-B/32", device=device)
        model.is_dino  = False
        model.is_clip  = True
        # Salva o nome interno para referência em extract_features()
        model._clip_name = "ViT-B/32"
        transform = preprocess   # transform específico do CLIP

    else:
        model_map = {
            "vit":  "vit_base_patch16_224",
            "deit": "deit_base_patch16_224",
            "cait": "cait_xxs24_224",
            "tnt":  "tnt_s_patch16_224",
            "swin": "swin_base_patch4_window7_224",
        }
        if model_name not in model_map:
            raise ValueError(
                f"model_name '{model_name}' desconhecido. "
                f"Opções: {list(model_map.keys()) + ['dino', 'clip_vitb32']}"
            )

        model = timm.create_model(model_map[model_name], pretrained=True)
        model.reset_classifier(0)
        model.is_dino = False
        model.is_clip = False
        transform = IMAGENET_TRANSFORM

    model.to(device)
    model.eval()
    return model, transform


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_features(
    model,
    dataloader: DataLoader,
    device: torch.device,
    model_name: str,
) -> np.ndarray:
    """
    Extrai features e retorna array (N, D) float32, L2-normalizado.

    Roteamento por flag:
        is_clip = True  → model.encode_image(batch)
                          Retorna (N, 512) para ViT-B/32.
        is_dino = True  → model(batch)  [CLS token implícito no DINOv2]
        else            → model.forward_features(batch)
                          + pooling específico por arquitetura.
    """
    all_features = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"  [{model_name}] Extraindo"):
            batch = batch.to(device)

            if model.is_clip:
                # encode_image() retorna embeddings no espaço multimodal CLIP.
                # Já são projetados — não chamar forward_features().
                feats = model.encode_image(batch)

            elif model.is_dino:
                feats = model(batch)

            else:
                feats = model.forward_features(batch)

                # Pooling dependente da arquitetura:
                # ViT/DeiT/CaiT/TNT → CLS token (dim 1, posição 0)
                # Swin              → média espacial sobre patches
                if model_name in ["vit", "deit", "cait", "tnt"]:
                    feats = feats[:, 0]
                elif model_name == "swin":
                    feats = feats.mean(dim=(1, 2))

            # L2-normalização — garante que distâncias coseno == distâncias euclidianas
            # no espaço normalizado. CLIP já retorna embeddings com magnitude variável;
            # normalizar aqui torna consistente com os outros modelos.
            feats = F.normalize(feats, dim=1)
            all_features.append(feats.cpu())

    return torch.cat(all_features, dim=0).numpy().astype(np.float32)


# =========================================================
# PIPELINE PRINCIPAL
# =========================================================

def create_npy_files(
    base_path: str,
    save_root: str,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
):
    """
    Itera sobre modelos e classes, extrai features e salva .npy.

    Estrutura esperada em base_path:
        base_path/
            BCC/   FLUO_*.jpg  ...
            CCE/   FLUO_*.jpg  ...
            ...

    Saída (em save_root, uma subpasta por modelo):
        save_root/{model_name}/{CLASS}_features_{model_name}.npy
        save_root/{model_name}/{CLASS}_labels_{model_name}.npy
    """

    models_to_use = ["clip_vitb32"]
    # models_to_use = ["vit", "deit", "cait", "tnt", "swin", "dino", "clip_vitb32"]

    for model_name in models_to_use:
        print(f"\n{'='*60}")
        print(f"  Modelo: {model_name}")
        print(f"{'='*60}")

        # load_model() agora retorna (model, transform) — o transform
        # é específico ao modelo (CLIP usa preprocess próprio).
        model, transform = load_model(model_name, device)

        out_dir = os.path.join(save_root, model_name)
        os.makedirs(out_dir, exist_ok=True)

        for folder in sorted(os.listdir(base_path)):
            folder_path = os.path.join(base_path, folder)
            if not os.path.isdir(folder_path):
                continue

            image_paths = [
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.startswith("FLUO") and f.lower().endswith((".jpg", ".png", ".jpeg"))
            ]

            if len(image_paths) == 0:
                print(f"  [{folder}] Nenhuma imagem encontrada — pulando.")
                continue

            # Dataset e DataLoader usam o transform do modelo atual.
            # Para CLIP, transform é o preprocess CLIP (não ImageNet).
            dataset = ImageDataset(image_paths, transform)
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
            )

            features = extract_features(model, dataloader, device, model_name)
            labels   = np.full(len(features), folder)

            feat_path  = os.path.join(out_dir, f"{folder}_features_{model_name}.npy")
            label_path = os.path.join(out_dir, f"{folder}_labels_{model_name}.npy")

            np.save(feat_path,  features)
            np.save(label_path, labels)

            print(
                f"  [{folder}] OK — "
                f"{features.shape[0]} imagens | "
                f"{features.shape[1]} dims | "
                f"salvo em {feat_path}"
            )

        # Libera memória da GPU entre modelos — relevante quando
        # vários modelos grandes são extraídos em sequência.
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    from config import IMAGES_DIR, FEATURES_DIR
    base_path = str(IMAGES_DIR)
    save_root = str(FEATURES_DIR)
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    create_npy_files(
        base_path   = base_path,
        save_root   = save_root,
        device      = device,
        batch_size  = 32,
        num_workers = 4,
    )