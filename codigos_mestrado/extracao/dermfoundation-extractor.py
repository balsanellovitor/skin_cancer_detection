"""
Extração de features — Derm Foundation (Google)
================================================
Versão conservadora de memória — evita travamento em CPU.

Causa do travamento na versão anterior:
    1. TensorFlow aloca toda a RAM disponível por padrão
    2. snapshot_download baixa arquivos extras desnecessários
    3. Sem garbage collection explícito entre batches
    4. Threads paralelos do TF saturando a CPU

Correções aplicadas:
    1. Limite explícito de threads do TF
    2. Download apenas dos arquivos necessários (não snapshot completo)
    3. BATCH_SIZE=1 por padrão — mais lento mas seguro
    4. gc.collect() após cada batch
    5. Processamento sequencial sem workers paralelos
"""

import os
import gc
import numpy as np
from PIL import Image
from io import BytesIO

# Limitar threads ANTES de importar tensorflow
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"]        = "2"

import tensorflow as tf

# Impedir TF de pré-alocar toda a memória disponível
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(2)

from huggingface_hub import hf_hub_download


# =========================================================
# CONFIG
# =========================================================

DATA_ROOT  = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/imagens"
SAVE_ROOT  = "/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/features"
MODEL_TAG  = "dermfoundation"
CLASSES    = ["BCC", "CCE", "ACK", "SEK", "MEL", "NEV"]

# CLASSES    = ["MEL"]

# Comece com 1 — se a máquina aguentar, aumente para 4 ou 8
BATCH_SIZE = 1


# =========================================================
# HELPERS
# =========================================================

def list_images(cls_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    return [
        os.path.join(cls_dir, f)
        for f in sorted(os.listdir(cls_dir))
        if os.path.splitext(f)[1].lower() in exts
    ]


def image_to_example(path):
    """
    Converte imagem para tf.train.Example serializado.
    O modelo espera bytes PNG no campo 'image/encoded'.
    """
    img = Image.open(path).convert("RGB")
    buf = BytesIO()
    img.save(buf, "PNG")
    img.close()   # libera memória da imagem PIL imediatamente
    return tf.train.Example(
        features=tf.train.Features(
            feature={
                "image/encoded": tf.train.Feature(
                    bytes_list=tf.train.BytesList(value=[buf.getvalue()])
                )
            }
        )
    ).SerializeToString()


# =========================================================
# CARREGAMENTO DO MODELO
# =========================================================

def load_model(local_dir="/home/vitorgabriel/Mestrado/skin_cancer_detection/codigos_mestrado/modelos/dermfoundation"):
    """
    Baixa apenas os arquivos essenciais do SavedModel
    (evita snapshot_download que traz arquivos extras).
    """
    os.makedirs(local_dir, exist_ok=True)

    print("[INFO] Baixando arquivos do modelo (apenas essenciais)...")

    # Arquivos mínimos para um TF SavedModel
    files_needed = [
        "saved_model.pb",
        "variables/variables.index",
        "variables/variables.data-00000-of-00001",
    ]

    for fname in files_needed:
        dest = os.path.join(local_dir, fname)
        if os.path.exists(dest):
            print(f"  [cache] {fname}")
            continue
        print(f"  [download] {fname}...")
        hf_hub_download(
            repo_id   = "google/derm-foundation",
            filename  = fname,
            local_dir = local_dir,
        )

    print(f"[INFO] Carregando SavedModel de {local_dir}...")
    loaded = tf.saved_model.load(local_dir)
    infer  = loaded.signatures["serving_default"]
    print("[INFO] Modelo pronto.\n")
    return infer


# =========================================================
# EXTRATOR
# =========================================================

def extract_derm_foundation(
    data_root,
    classes,
    save_root,
    model_tag  = "dermfoundation",
    batch_size = 1,
):
    save_dir = os.path.join(save_root, model_tag)
    os.makedirs(save_dir, exist_ok=True)

    infer = load_model()

    for cls in classes:
        cls_dir = os.path.join(data_root, cls)

        if not os.path.isdir(cls_dir):
            print(f"[WARN] Pasta não encontrada: {cls_dir}")
            continue

        image_paths = list_images(cls_dir)
        if not image_paths:
            print(f"[WARN] Nenhuma imagem em: {cls_dir}")
            continue

        print(f"[{cls}] {len(image_paths)} imagens  (batch={batch_size})")

        # Verifica se já foi extraído (permite retomar extração interrompida)
        out_path = os.path.join(save_dir, f"{cls}_features_{model_tag}.npy")
        if os.path.exists(out_path):
            existing = np.load(out_path)
            if len(existing) == len(image_paths):
                print(f"  [SKIP] Já extraído: {out_path}\n")
                continue
            print(f"  [INFO] Arquivo incompleto, re-extraindo...")

        all_feats = []

        for i in range(0, len(image_paths), batch_size):
            chunk    = image_paths[i : i + batch_size]
            examples = []

            for path in chunk:
                try:
                    examples.append(image_to_example(path))
                except Exception as e:
                    print(f"\n  [WARN] {os.path.basename(path)}: {e}")

            if not examples:
                continue

            try:
                output = infer(inputs=tf.constant(examples))
                emb    = output["embedding"].numpy()   # (batch, 6144)
                all_feats.append(emb)
            except Exception as e:
                print(f"\n  [WARN] Inferência batch {i}: {e}")

            # Libera memória explicitamente após cada batch
            del examples
            gc.collect()

            n_done = min(i + batch_size, len(image_paths))
            print(f"  {n_done}/{len(image_paths)}", end="\r")

        print()

        if not all_feats:
            print(f"  [WARN] Sem features para {cls}\n")
            continue

        X = np.concatenate(all_feats, axis=0).astype(np.float32)
        np.save(out_path, X)
        print(f"  [OK] {cls}: shape={X.shape}  →  {out_path}\n")

        # Libera features acumuladas antes de passar para próxima classe
        del all_feats, X
        gc.collect()

    print("[INFO] Extração concluída.")


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    extract_derm_foundation(
        data_root  = DATA_ROOT,
        classes    = CLASSES,
        save_root  = SAVE_ROOT,
        model_tag  = MODEL_TAG,
        batch_size = BATCH_SIZE,
    )