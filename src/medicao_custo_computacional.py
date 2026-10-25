"""
Custo computacional do pipeline (Seção IV-E)
============================================

Mede, na máquina em que for executado, o custo do mesmo pipeline do artigo:

  1. Backbones (extração do embedding, como no código original: model(imagem)
     com lote de 1 imagem): parâmetros, FLOPs, latência por imagem, tempo de
     pré-processamento da imagem e pico de memória. Cada backbone roda em um
     subprocesso próprio para que o pico de memória não se acumule entre modelos.
  2. Balanceamento (K-Means, baseline "closest" com G = menor classe) e
     classificadores (SVM, KNN, MLP): tempo de balanceamento, tempo de treino
     (com e sem balanceamento), tempo de inferência por imagem e memória.
  3. Escalabilidade: tempos em função do tamanho do conjunto de treino.

Saídas (OUT_DIR): system_info.json, backbones_cost.csv, pipeline_cost.csv,
scalability.csv, scalability.png e resumo_custo.txt (frases prontas para o texto,
com os números medidos).

Requer comparacao_desbalanceamento.py na mesma pasta (reaproveita o carregamento de
dados, a normalização, o K-Means do baseline e os classificadores).

Uso
  python medicao_custo_computacional.py                       # tudo
  python medicao_custo_computacional.py --device cpu          # forçar CPU
  python medicao_custo_computacional.py --image-dir "<pasta com imagens>"
  python medicao_custo_computacional.py --skip-backbones      # só balanceamento/classificadores
Dependências: numpy, pandas, scikit-learn, matplotlib, psutil; torch e timm para os
backbones.

IMPORTANTE: tempos só valem para o hardware declarado em system_info.json. Declare
no texto exatamente a máquina em que esta medição foi feita.
"""

import os
import sys
import json
import time
import argparse
import platform
import subprocess
import tracemalloc
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CUSTO_DIR

RANDOM_STATE = 42
TEST_SIZE = 0.2
ALL_MODELS = ["swin", "vit", "tnt", "deit", "cait", "dino"]
IMG_EXT = (".jpg", ".jpeg", ".png")
SK_CLASSIFIERS = ["SVM", "KNN", "MLP"]


# =============================================================================
# Backbones (cópia fiel do código de extração original)
# =============================================================================

def load_model(model_name):
    import torch
    import timm
    if model_name == "cait":
        return timm.create_model("cait_xxs24_224", pretrained=True)
    elif model_name == "dino":
        return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    elif model_name == "deit":
        return torch.hub.load("facebookresearch/deit:main", "deit_base_patch16_224", pretrained=True)
    elif model_name == "tnt":
        return timm.create_model("tnt_s_patch16_224", pretrained=True)
    elif model_name == "vit":
        return timm.create_model("vit_base_patch16_224", pretrained=True)
    elif model_name == "swin":
        return timm.create_model("swin_base_patch4_window7_224", pretrained=True)
    raise ValueError("Modelo não suportado.")


def get_transform():
    import torchvision.transforms as T
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def peak_rss_mb():
    """Pico de memória residente do processo (MB)."""
    try:
        import resource
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / 1024 ** 2 if sys.platform == "darwin" else v / 1024
    except ImportError:  # Windows
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / 1024 ** 2
        except Exception:
            return float("nan")


def backbone_worker(model_name, device, n_warmup, n_rep, image_dir):
    """Executa em subprocesso e imprime um JSON na última linha."""
    import torch
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)

    model = load_model(model_name)
    n_params = sum(p.numel() for p in model.parameters())
    cfg = getattr(model, "pretrained_cfg", None) or {}
    tag = cfg.get("tag") or cfg.get("hf_hub_id") or ""
    model.to(device).eval()

    x = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
        sync()
        ts = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            out = model(x)
            sync()
            ts.append((time.perf_counter() - t0) * 1000)
    out_dim = int(out.squeeze().numel())  # mesmo formato salvo no código original

    flops_g = float("nan")
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
        flops_g = fc.get_total_flops() / 1e9
    except Exception:
        pass

    prep_ms = float("nan")
    if image_dir:
        from PIL import Image
        tf = get_transform()
        paths = [os.path.join(image_dir, f) for f in sorted(os.listdir(image_dir))
                 if f.lower().endswith(IMG_EXT)][:20]
        if paths:
            def prep(p):
                return tf(Image.open(p).convert("RGB")).unsqueeze(0)
            for p in paths:          # 1ª passada aquece o cache de disco
                prep(p)
            pts = []
            for p in paths:
                t0 = time.perf_counter()
                prep(p)
                pts.append((time.perf_counter() - t0) * 1000)
            prep_ms = float(np.median(pts))

    res = {
        "model": model_name, "device": device, "pretrained_tag": tag,
        "params_M": n_params / 1e6, "flops_G": flops_g, "output_dim": out_dim,
        "latency_ms_median": float(np.median(ts)), "latency_ms_mean": float(np.mean(ts)),
        "latency_ms_std": float(np.std(ts, ddof=1)) if len(ts) > 1 else 0.0,
        "latency_ms_p95": float(np.percentile(ts, 95)), "n_rep": n_rep,
        "preprocess_ms_median": prep_ms, "peak_rss_MB": peak_rss_mb(),
        "peak_gpu_MB": (torch.cuda.max_memory_allocated() / 1024 ** 2
                        if device == "cuda" else float("nan")),
    }
    print(json.dumps(res))


def run_backbones(models, device, n_warmup, n_rep, image_dir, out_dir):
    rows = []
    for m in models:
        print(f"[backbone] {m} ...", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", m, "--device", device,
               "--n-rep", str(n_rep), "--n-warmup", str(n_warmup)]
        if image_dir:
            cmd += ["--image-dir", image_dir]
        r = subprocess.run(cmd, capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if r.returncode != 0 or not lines:
            print(f"   [ERRO] {m}: {r.stderr[-400:]}")
            continue
        rows.append(json.loads(lines[-1]))
        print(f"   {rows[-1]['latency_ms_median']:.1f} ms/img, "
              f"{rows[-1]['params_M']:.1f} M parâmetros, dim={rows[-1]['output_dim']}")
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "backbones_cost.csv"), index=False)


# =============================================================================
# Balanceamento e classificadores
# =============================================================================

def timed(fn, n_rep):
    ts = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def peak_mb(fn):
    """Pico de alocação Python/NumPy (tracemalloc). Não inclui memória alocada
    internamente por bibliotecas em C (ex.: libsvm); é um limite inferior."""
    tracemalloc.start()
    fn()
    _, p = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return p / 1024 ** 2


def measure_classifiers(pm, Xn, y_tv, Xte, n_rep, with_unbalanced=True):
    """Retorna (info do balanceamento, linhas por classificador)."""
    Xb, yb = pm.kmeans_closest_min(Xn, y_tv)
    bal = {
        "balance_s": timed(lambda: pm.kmeans_closest_min(Xn, y_tv), n_rep),
        "balance_peak_MB": peak_mb(lambda: pm.kmeans_closest_min(Xn, y_tv)),
        "n_before": int(len(y_tv)), "n_after": int(len(yb)),
        "G": int(np.unique(y_tv, return_counts=True)[1].min()),
    }
    rows = []
    x1 = Xte[:1]
    for name in SK_CLASSIFIERS:
        fit_bal = timed(lambda: pm.make_sk_classifier(name).fit(Xb, yb), n_rep)
        fit_unb = (timed(lambda: pm.make_sk_classifier(name).fit(Xn, y_tv), n_rep)
                   if with_unbalanced else float("nan"))
        peak = peak_mb(lambda: pm.make_sk_classifier(name).fit(Xb, yb))
        clf = pm.make_sk_classifier(name).fit(Xb, yb)

        def one():
            clf.predict_proba(x1)
            clf.predict(x1)
        one()
        single_ms = timed(one, 100) * 1000
        batch_ms = timed(lambda: (clf.predict_proba(Xte), clf.predict(Xte)), 3) / len(Xte) * 1000
        rows.append({"classifier": name, "fit_balanced_s": fit_bal, "fit_unbalanced_s": fit_unb,
                     "fit_peak_MB": peak, "infer_ms_single": single_ms,
                     "infer_ms_per_image_batch": batch_ms})
    return bal, rows


def prepare(pm, exp_name, model_name, feature_folder):
    groups = pm.build_class_groups(*pm.EXPERIMENT_CLASSES[exp_name])
    X, y = pm.load_features(os.path.join(feature_folder, model_name), groups)
    if X.size == 0:
        return None
    from sklearn.model_selection import train_test_split
    X_tv, X_te, y_tv, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    return X, X_tv, X_te, y_tv, y_te


def run_pipeline_cost(pm, exps, models, feature_folder, n_rep, out_dir):
    rows = []
    for exp in exps:
        for m in models:
            print(f"[pipeline] {exp} | {m}", flush=True)
            data = prepare(pm, exp, m, feature_folder)
            if data is None:
                print("   sem dados, pulando.")
                continue
            X, X_tv, X_te, y_tv, y_te = data
            t0 = time.perf_counter()
            mean, std, sc = pm.fit_normalizer(X_tv)
            Xn = pm.apply_normalizer(X_tv, mean, std, sc)
            norm_s = time.perf_counter() - t0
            Xte = pm.apply_normalizer(X_te, mean, std, sc)
            bal, crows = measure_classifiers(pm, Xn, y_tv, Xte, n_rep)
            for r in crows:
                rows.append({"experiment": exp, "model": m, "embedding_dim": X.shape[1],
                             "n_test": len(y_te), "normalize_s": norm_s, **bal, **r})
            print(f"   G={bal['G']}  balanceamento={bal['balance_s']:.2f}s  "
                  + "  ".join(f"{r['classifier']}={r['fit_balanced_s']:.2f}s" for r in crows))
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "pipeline_cost.csv"), index=False)


def run_scalability(pm, exp, model, feature_folder, n_rep, out_dir):
    print(f"[escalabilidade] {exp} | {model}", flush=True)
    data = prepare(pm, exp, model, feature_folder)
    if data is None:
        print("   sem dados, pulando.")
        return
    X, X_tv, X_te, y_tv, y_te = data
    from sklearn.model_selection import train_test_split
    rows = []
    for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
        if frac < 1.0:
            Xs, _, ys, _ = train_test_split(X_tv, y_tv, train_size=frac,
                                            stratify=y_tv, random_state=RANDOM_STATE)
        else:
            Xs, ys = X_tv, y_tv
        if np.unique(ys, return_counts=True)[1].min() < 2:
            continue
        mean, std, sc = pm.fit_normalizer(Xs)
        Xn = pm.apply_normalizer(Xs, mean, std, sc)
        Xte = pm.apply_normalizer(X_te, mean, std, sc)
        bal, crows = measure_classifiers(pm, Xn, ys, Xte, n_rep, with_unbalanced=True)
        for r in crows:
            rows.append({"experiment": exp, "model": model, "fraction": frac,
                         "n_train": len(ys), **bal, **r})
        print(f"   frac={frac}: n={len(ys)} G={bal['G']} balanceamento={bal['balance_s']:.2f}s")
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "scalability.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    b = df.drop_duplicates("fraction")
    ax.plot(b["n_train"], b["balance_s"], "o-", label="K-Means balancing")
    for name in SK_CLASSIFIERS:
        d = df[df["classifier"] == name]
        ax.plot(d["n_train"], d["fit_balanced_s"], "s--", label=f"{name} training (balanced)")
    ax.set_xlabel("Training set size (embeddings)")
    ax.set_ylabel("Time (s)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"Scalability — {exp} ({model})", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "scalability.png"), dpi=200)
    plt.close()


# =============================================================================
# Sistema e resumo
# =============================================================================

def cpu_name():
    try:
        if sys.platform.startswith("linux"):
            for l in open("/proc/cpuinfo"):
                if l.startswith("model name"):
                    return l.split(":", 1)[1].strip()
        if sys.platform == "win32":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                capture_output=True, text=True).stdout.strip()
            if out:
                return out
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return platform.processor()


def system_info(device):
    info = {"platform": platform.platform(), "python": sys.version.split()[0],
            "cpu": cpu_name(), "cpu_logical_cores": os.cpu_count(), "device_used": device}
    try:
        import psutil
        info["ram_GB"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
    except Exception:
        pass
    for mod in ("sklearn", "numpy", "torch", "timm"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        import torch
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def write_summary(out_dir, info):
    L = ["RESUMO DO CUSTO COMPUTACIONAL (valores medidos; revise antes de usar)", "=" * 70, ""]
    hw = f"{info.get('cpu', 'CPU')}, {info.get('ram_GB', '?')} GB RAM"
    hw += f", {info['gpu']}" if info.get("device_used") == "cuda" and info.get("gpu") else \
        " (CPU only, no GPU)"
    L += [f"Hardware: {hw}", ""]

    pb = os.path.join(out_dir, "backbones_cost.csv")
    if os.path.exists(pb):
        b = pd.read_csv(pb)
        L.append("Backbones (lote de 1 imagem; latência mediana; pico de memória do processo):")
        for _, r in b.iterrows():
            L.append(f"  {r['model']:<6} {r['params_M']:7.1f} M params  {r['flops_G']:7.1f} GFLOPs  "
                     f"{r['latency_ms_median']:8.1f} ms/img  dim={int(r['output_dim'])}  "
                     f"pico={r['peak_rss_MB']:.0f} MB  {r['pretrained_tag']}")
        L += ["", "Frase sugerida (inglês):",
              f"  On {hw}, extracting the embedding of one image with the frozen backbones took "
              f"between {b['latency_ms_median'].min():.0f} and {b['latency_ms_median'].max():.0f} ms "
              f"(median), with {b['params_M'].min():.0f}-{b['params_M'].max():.0f} M parameters and a "
              f"peak process memory of {b['peak_rss_MB'].min():.0f}-{b['peak_rss_MB'].max():.0f} MB "
              f"depending on the backbone."]
        L.append("")

    pp = os.path.join(out_dir, "pipeline_cost.csv")
    if os.path.exists(pp):
        p = pd.read_csv(pp)
        bal = p.drop_duplicates(["experiment", "model"])
        i = bal["balance_s"].idxmax()
        L.append(f"Balanceamento: máximo {bal.loc[i, 'balance_s']:.2f} s "
                 f"({bal.loc[i, 'experiment']}, {bal.loc[i, 'model']}); "
                 f"pico de alocação Python/NumPy até {bal['balance_peak_MB'].max():.0f} MB")
        parts = []
        for name in SK_CLASSIFIERS:
            d = p[p["classifier"] == name]
            L.append(f"  {name}: treino balanceado {d['fit_balanced_s'].min():.3f}-"
                     f"{d['fit_balanced_s'].max():.3f} s | sem balanceamento "
                     f"{d['fit_unbalanced_s'].min():.3f}-{d['fit_unbalanced_s'].max():.3f} s | "
                     f"inferência 1 imagem {d['infer_ms_single'].min():.2f}-"
                     f"{d['infer_ms_single'].max():.2f} ms")
            parts.append(f"{name}: up to {d['fit_balanced_s'].max():.2f} s")
        L += ["", "Frase sugerida (inglês):",
              f"  Balancing the training set required at most {bal['balance_s'].max():.1f} s per task "
              f"and backbone, and training the classifiers on the balanced prototypes took "
              f"({'; '.join(parts)}); classifying a single embedding took at most "
              f"{p['infer_ms_single'].max():.1f} ms."]
        L.append("")

    ps = os.path.join(out_dir, "scalability.csv")
    if os.path.exists(ps):
        s = pd.read_csv(ps).drop_duplicates("fraction")
        L.append("Escalabilidade (balanceamento):")
        for _, r in s.iterrows():
            L.append(f"  n_train={int(r['n_train']):5d}  G={int(r['G']):4d}  "
                     f"balanceamento={r['balance_s']:.2f} s")
        L.append("")
    with open(os.path.join(out_dir, "resumo_custo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


# =============================================================================
# Principal
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", default="", help="uso interno")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--models", default="", help="ex.: swin,deit")
    p.add_argument("--experiments", default="", help="números, ex.: 1,5,7")
    p.add_argument("--feature-folder", default="")
    p.add_argument("--image-dir", default="", help="pasta com imagens reais para medir o pré-processamento")
    p.add_argument("--out-dir", default=str(CUSTO_DIR))
    p.add_argument("--n-rep", type=int, default=3, help="repetições (backbones: usar 50 ou mais)")
    p.add_argument("--n-warmup", type=int, default=5)
    p.add_argument("--scal-exp", default="1 - cancer x n-cancer")
    p.add_argument("--scal-model", default="swin")
    p.add_argument("--skip-backbones", action="store_true")
    p.add_argument("--skip-pipeline", action="store_true")
    p.add_argument("--skip-scalability", action="store_true")
    return p.parse_args()


def resolve_device(arg):
    if arg != "auto":
        return arg
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main():
    a = parse_args()
    device = resolve_device(a.device)

    if a.worker:
        backbone_worker(a.worker, device, a.n_warmup, a.n_rep, a.image_dir)
        return

    os.makedirs(a.out_dir, exist_ok=True)
    info = system_info(device)
    with open(os.path.join(a.out_dir, "system_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(json.dumps(info, indent=2, ensure_ascii=False))

    models = [m for m in ALL_MODELS if not a.models or m in a.models.split(",")]

    if not a.skip_backbones:
        run_backbones(models, device, a.n_warmup, max(a.n_rep, 50), a.image_dir, a.out_dir)

    if not (a.skip_pipeline and a.skip_scalability):
        try:
            import comparacao_desbalanceamento as pm
        except ImportError:
            print("[ERRO] comparacao_desbalanceamento.py precisa estar na mesma pasta.")
            return
        folder = a.feature_folder or pm.FEATURE_BASE_FOLDER
        nums = [t.strip() for t in a.experiments.split(",") if t.strip()]
        exps = [e for e in pm.EXPERIMENT_CLASSES if not nums or e.split(" - ")[0] in nums]
        if not a.skip_pipeline:
            run_pipeline_cost(pm, exps, models, folder, a.n_rep, a.out_dir)
        if not a.skip_scalability:
            run_scalability(pm, a.scal_exp, a.scal_model, folder, a.n_rep, a.out_dir)

    write_summary(a.out_dir, info)


if __name__ == "__main__":
    main()