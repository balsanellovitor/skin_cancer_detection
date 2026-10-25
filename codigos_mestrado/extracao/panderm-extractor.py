"""
PanDerm Feature Extractor (correto, baseado no builder oficial)
================================================================
"""

import os
import gc
import numpy as np
from PIL import Image
from types import SimpleNamespace

import torch

import sys

PANDERM_ROOT = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/PanDerm/classification"
sys.path.insert(0, PANDERM_ROOT)

# =========================================================
# CONFIG
# =========================================================

DATA_ROOT  = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/imagens"
SAVE_ROOT  = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/features"
MODEL_TAG = "panderm"

CLASSES = ["BCC", "CCE", "ACK", "SEK", "MEL", "NEV"]
BATCH_SIZE = 1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# DATA UTIL
# =========================================================

def list_images(cls_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    return [
        os.path.join(cls_dir, f)
        for f in sorted(os.listdir(cls_dir))
        if os.path.splitext(f)[1].lower() in exts
    ]


def load_image(path):
    return Image.open(path).convert("RGB")


# =========================================================
# MODEL LOADING (CORRETO DO REPO)
# =========================================================

def load_model():

    from models.builder import get_encoder

    args = SimpleNamespace(
        pretrained_checkpoint="/home/vitorgabriel/Downloads/panderm_bb_data6_checkpoint-499.pth"
    )

    model, transform = get_encoder(
        args=args,
        model_name="PanDerm_Base_LP"
    )

    model.to(DEVICE)
    model.eval()

    return model, transform


# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_panderm():

    save_dir = os.path.join(SAVE_ROOT, MODEL_TAG)
    os.makedirs(save_dir, exist_ok=True)

    model, transform = load_model()

    for cls in CLASSES:

        cls_dir = os.path.join(DATA_ROOT, cls)

        if not os.path.isdir(cls_dir):
            print(f"[WARN] {cls_dir} não existe")
            continue

        image_paths = list_images(cls_dir)

        if len(image_paths) == 0:
            print(f"[WARN] vazio: {cls_dir}")
            continue

        print(f"\n[{cls}] {len(image_paths)} imagens")

        out_path = os.path.join(save_dir, f"{cls}_features.npy")

        if os.path.exists(out_path):
            print(f"[SKIP] já existe: {out_path}")
            continue

        all_feats = []

        with torch.no_grad():

            for i in range(0, len(image_paths), BATCH_SIZE):

                chunk = image_paths[i:i + BATCH_SIZE]

                imgs = [load_image(p) for p in chunk]
                batch = torch.stack([transform(img) for img in imgs]).to(DEVICE)

                outputs = model(batch)

                # =====================================================
                # NORMALIZAÇÃO DA SAÍDA (CRÍTICO)
                # =====================================================

                if isinstance(outputs, tuple):
                    outputs = outputs[0]

                # ViT token output [B, N, D]
                if outputs.ndim == 3:
                    feats = outputs[:, 0, :]
                else:
                    feats = outputs

                feats = feats.detach().cpu().numpy()
                all_feats.append(feats)

                del imgs, batch, outputs, feats
                gc.collect()

                if DEVICE == "cuda":
                    torch.cuda.empty_cache()

                print(f"{min(i+BATCH_SIZE, len(image_paths))}/{len(image_paths)}", end="\r")

        print()

        X = np.concatenate(all_feats, axis=0).astype(np.float32)
        np.save(out_path, X)

        print(f"[OK] salvo: {out_path} shape={X.shape}")

        del all_feats, X
        gc.collect()

    print("\n[INFO] finalizado")


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    extract_panderm()