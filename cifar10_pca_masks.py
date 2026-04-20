"""
CIFAR-10: PCA, маски «неінформативних» та топ-50% пікселів, порівняння MLP.
"""
from __future__ import annotations

import argparse
import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

# --- шляхи ---
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RNG = np.random.default_rng(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


def load_cifar_flat(train: bool) -> tuple[np.ndarray, np.ndarray]:
    tfm = transforms.ToTensor()
    ds = datasets.CIFAR10(
        root=DATA_DIR, train=train, download=True, transform=tfm
    )
    xs, ys = [], []
    for x, y in ds:
        xs.append(x.numpy().reshape(-1))
        ys.append(y)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


class MLP(nn.Module):
    def __init__(self, dim_in: int, n_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def apply_mask_features(
    x: np.ndarray | torch.Tensor, mask_flat: np.ndarray
) -> torch.Tensor:
    """mask_flat: 3072, 1 = залишити, 0 = занулити"""
    m = torch.from_numpy(mask_flat.astype(np.float32)).to(DEVICE)
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(x.astype(np.float32)).to(DEVICE)
    else:
        t = x.to(DEVICE)
    return t * m


def train_eval_mlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    mask_flat: np.ndarray | None,
    epochs: int,
    batch_size: int,
    lr: float,
    run_seed: int = 42,
) -> float:
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)
    dim = x_tr.shape[1]
    model = MLP(dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    if mask_flat is not None:
        x_tr_t = apply_mask_features(x_tr, mask_flat).cpu().numpy()
        x_te_t = apply_mask_features(x_te, mask_flat).cpu().numpy()
    else:
        x_tr_t = x_tr.astype(np.float32)
        x_te_t = x_te.astype(np.float32)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr_t)
    x_te_s = scaler.transform(x_te_t)

    tr_ds = TensorDataset(
        torch.from_numpy(x_tr_s).float(),
        torch.from_numpy(y_tr).long(),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    te_t = torch.from_numpy(x_te_s).float().to(DEVICE)
    y_te_t = torch.from_numpy(y_te).long().to(DEVICE)
    correct = 0
    n = len(y_te)
    with torch.no_grad():
        bs = 512
        for i in range(0, n, bs):
            logits = model(te_t[i : i + bs])
            pred = logits.argmax(dim=1)
            correct += (pred == y_te_t[i : i + bs]).sum().item()
    return correct / n


def mask_to_rgb_image(mask_flat: np.ndarray) -> np.ndarray:
    """mask_flat (3072,) -> (32,32,3) для візуалізації"""
    return mask_flat.reshape(3, 32, 32).transpose(1, 2, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--low-var-quantile",
        type=float,
        default=0.05,
        help="Пікселі з дисперсією в нижніх q квантилях вважаються малокорисними",
    )
    args = p.parse_args()

    print("Завантаження CIFAR-10…")
    x_tr, y_tr = load_cifar_flat(train=True)
    x_te, y_te = load_cifar_flat(train=False)
    n_tr, d = x_tr.shape
    print(f"Train: {n_tr} x {d}, Test: {len(y_te)}")

    # PCA на тренувальній вибірці (по пікселях як ознаки)
    print("\n--- PCA (повні вектори зображень) ---")
    pca = PCA(random_state=42)
    pca.fit(x_tr)
    cum = np.cumsum(pca.explained_variance_ratio_)
    for k in (10, 50, 100, 200, 500):
        if k <= d:
            print(f"  Накопичена дисперсія при {k} компонентах: {cum[k-1]:.4f}")
    n_90 = int(np.searchsorted(cum, 0.90) + 1)
    n_95 = int(np.searchsorted(cum, 0.95) + 1)
    print(f"  Компонент для ~90% дисперсії: {n_90}")
    print(f"  Компонент для ~95% дисперсії: {n_95}")

    # Дисперсія по кожному пікселю (по зразках)
    pixel_var = x_tr.var(axis=0)
    # «Неінформативні»: дуже низька дисперсія (майже константа по датасету)
    thr_low = float(np.quantile(pixel_var, args.low_var_quantile))
    mask_low_info = (pixel_var <= thr_low).astype(np.uint8)  # 1 = «викинути» / малокорисний
    n_low = int(mask_low_info.sum())
    print(
        f"\n--- Маска малокорисних пікселів (нижній {args.low_var_quantile*100:.1f}% дисперсії) ---"
    )
    print(f"  Поріг дисперсії: {thr_low:.6e}")
    print(f"  Кількість таких пікселів (по каналах): {n_low} з {d}")
    if n_low > 0:
        path = os.path.join(OUT_DIR, "mask_low_information.png")
        plt.figure(figsize=(4, 4))
        plt.imshow(mask_to_rgb_image(mask_low_info.astype(float)), vmin=0, vmax=1)
        plt.title("Маска малокорисних пікселів (1=малокорисний)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Збережено: {path}")
    np.save(os.path.join(OUT_DIR, "mask_low_information.npy"), mask_low_info)

    # Топ 50% за дисперсією — залишити для тренування
    thr_top50 = float(np.percentile(pixel_var, 50))
    mask_top50_keep = (pixel_var >= thr_top50).astype(np.uint8)  # 1 = залишити
    print(
        f"\n--- Маска 50% найбільш інформативних пікселів (за дисперсією) ---"
    )
    print(f"  Поріг: {thr_top50:.6e}, залишено: {int(mask_top50_keep.sum())}")
    path50 = os.path.join(OUT_DIR, "mask_top50_informative.png")
    plt.figure(figsize=(4, 4))
    plt.imshow(mask_to_rgb_image(mask_top50_keep.astype(float)), vmin=0, vmax=1)
    plt.title("Топ 50% пікселів за дисперсією (1=залишити)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path50, dpi=150)
    plt.close()
    print(f"  Збережено: {path50}")
    np.save(os.path.join(OUT_DIR, "mask_top50_informative.npy"), mask_top50_keep)

    # Додатково: внесок у перші компоненти PCA (агрегована важливість координати)
    k_load = min(100, d)
    loadings = np.abs(pca.components_[:k_load, :])  # (k, 3072)
    score_per_dim = loadings.sum(axis=0)
    thr_s = float(np.percentile(score_per_dim, 50))
    mask_top50_pca = (score_per_dim >= thr_s).astype(np.uint8)
    np.save(os.path.join(OUT_DIR, "mask_top50_by_pca_loadings.npy"), mask_top50_pca)

    print("\n--- Навчання MLP (прості лінійні шари) ---")
    acc_full = train_eval_mlp(
        x_tr, y_tr, x_te, y_te, None, args.epochs, args.batch, args.lr, run_seed=42
    )
    print(f"  Повні зображення (baseline): accuracy = {acc_full:.4f}")

    acc_masked50 = train_eval_mlp(
        x_tr,
        y_tr,
        x_te,
        y_te,
        mask_top50_keep,
        args.epochs,
        args.batch,
        args.lr,
        run_seed=42,
    )
    print(
        f"  Маска топ-50% (решта занулена): accuracy = {acc_masked50:.4f}"
    )

    # Занулити лише «малокорисні»
    keep_all_except_low = (1 - mask_low_info).astype(np.uint8)
    acc_drop_low = train_eval_mlp(
        x_tr,
        y_tr,
        x_te,
        y_te,
        keep_all_except_low,
        args.epochs,
        args.batch,
        args.lr,
        run_seed=42,
    )
    print(
        f"  Занулено лише нижній {args.low_var_quantile*100:.1f}% дисперсії: accuracy = {acc_drop_low:.4f}"
    )

    # Підбір: скільки «найслабших» пікселів можна викинути без великої втрати
    print("\n--- Підбір частки відкиданих пікселів (за дисперсією) ---")
    order = np.argsort(pixel_var)  # від найменшої дисперсії
    fracs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    results = []
    baseline = acc_full
    tol = 0.01  # допустима втрата якості відносно baseline

    for i, frac in enumerate(fracs):
        n_drop = int(frac * d)
        drop_set = set(order[:n_drop].tolist())
        m = np.ones(d, dtype=np.uint8)
        for idx in drop_set:
            m[idx] = 0
        acc = train_eval_mlp(
            x_tr,
            y_tr,
            x_te,
            y_te,
            m,
            args.epochs,
            args.batch,
            args.lr,
            run_seed=42,
        )
        results.append((frac, acc))
        print(f"  Відкинуто {frac*100:.0f}% координат (найнижча дисперсія): acc = {acc:.4f}")

    best_frac = 0.0
    for frac, acc in results:
        if acc >= baseline - tol:
            best_frac = frac
    print(
        f"\nВисновок: при допустимій втраті <= {tol:.2f} до baseline ({baseline:.4f}), "
        f"максимальна частка відкиданих пікселів ~ {best_frac*100:.0f}% "
        f"({int(best_frac * d)} з {d} координат)."
    )

    # Зберегти таблицю
    with open(os.path.join(OUT_DIR, "sweep_accuracy.txt"), "w", encoding="utf-8") as f:
        f.write("frac_dropped\taccuracy\n")
        for frac, acc in results:
            f.write(f"{frac}\t{acc:.6f}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
