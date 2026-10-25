import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # acha config.py
import os
import numpy as np
import torch
import open_clip
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# =========================================================
# DATASET
# =========================================================

class DermaDataset(Dataset):
    def __init__(self, image_paths, preprocess):
        self.paths     = image_paths
        self.preprocess = preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.preprocess(img)


# =========================================================
# EXTRATOR BIOMEDCLIP
# =========================================================

def extract_biomedclip_features(
    data_root,          # ex: "/data/derma/"
    classes,            # ex: ["BCC", "CCE", "ACK", "SEK", "MEL", "NEV"]
    save_root,          # onde salvar os .npy
    model_tag="biomedclip",
    batch_size=64,
    device="cuda"
):
    """
    Carrega BiomedCLIP, itera sobre cada classe, extrai embeddings
    e salva no formato esperado por load_class():
        {save_root}/{model_tag}/{CLASSE}_features_{model_tag}.npy
    """
    os.makedirs(save_root, exist_ok=True)
    save_dir = os.path.join(save_root, model_tag)
    os.makedirs(save_dir, exist_ok=True)

    # Carrega modelo
    print("Carregando BiomedCLIP...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    model = model.to(device).eval()
    print("Modelo carregado.")

    for cls in classes:
        cls_dir = os.path.join(data_root, cls)
        if not os.path.isdir(cls_dir):
            print(f"[WARN] Pasta não encontrada: {cls_dir}")
            continue

        # Lista todas as imagens da classe
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        image_paths = [
            os.path.join(cls_dir, f)
            for f in sorted(os.listdir(cls_dir))
            if os.path.splitext(f)[1].lower() in exts
        ]

        if not image_paths:
            print(f"[WARN] Nenhuma imagem em {cls_dir}")
            continue

        dataset = DermaDataset(image_paths, preprocess)
        loader  = DataLoader(dataset, batch_size=batch_size,
                             shuffle=False, num_workers=4,
                             pin_memory=True)

        all_feats = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                feats = model.encode_image(batch)
                # L2-normalização: necessária para que distância cosseno
                # seja equivalente ao produto interno
                feats = feats / feats.norm(dim=-1, keepdim=True)
                all_feats.append(feats.cpu().numpy())

        X = np.concatenate(all_feats, axis=0).astype(np.float32)

        # Salva no formato que load_class() já espera
        out_path = os.path.join(save_dir,
                                f"{cls}_features_{model_tag}.npy")
        np.save(out_path, X)
        print(f"[OK] {cls}: {X.shape}  →  {out_path}")

    print("Extração concluída.")


# =========================================================
# CHAMADA
# =========================================================

if __name__ == "__main__":
    from config import IMAGES_DIR, FEATURES_DIR
    extract_biomedclip_features(
        data_root  = str(IMAGES_DIR),
        classes    = ["BCC", "CCE", "ACK", "SEK", "MEL", "NEV"],
        save_root  = str(FEATURES_DIR),
        model_tag  = "biomedclip",
        batch_size = 64,
        device     = "cuda" if torch.cuda.is_available() else "cpu",
    )
