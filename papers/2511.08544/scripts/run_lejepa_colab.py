#!/usr/bin/env python3
"""Colab GPU reproduction for LeJEPA (arXiv:2511.08544) — MINIMAL.md case study.

O2: Full 800-epoch ViT/s-8 + SIGReg on frgfm/imagenette (160px, 128x128),
    exact MINIMAL.md hyperparameters (lamb=0.02, V=4, proj_dim=16, lr=2e-3, bs=256,
    seed=0, bf16, no stop-gradient, no teacher-student, no grad clipping).
    Published target: 90.7% top-1 online linear probe accuracy.
O3: (a) 50-epoch collapse control with lamb=0.0 (no SIGReg) comparing probe accuracy,
        embedding std, and effective rank vs lamb=0.02 at epoch 50.
    (b) Spearman correlation between epoch training LeJEPA loss and online test acc.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import MLP
from torchvision.transforms import v2
import timm

WORK = Path("/content/work")
OUT = WORK / "lejepa_summary.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class SIGReg(nn.Module):
    """Exact SIGReg module from MINIMAL.md."""

    def __init__(self, knots: int = 17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        A = torch.randn(proj.size(-1), 256, device=proj.device, dtype=torch.float32)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj.float() @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class ViTEncoder(nn.Module):
    """Exact ViTEncoder from MINIMAL.md."""

    def __init__(self, proj_dim: int = 16):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch8_224",
            pretrained=False,
            num_classes=512,
            drop_path_rate=0.1,
            img_size=128,
        )
        self.backbone.set_grad_checkpointing(True)
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)


class CachedHFDataset(Dataset):
    """Pre-caches decoded RGB PIL images in RAM for fast multi-epoch augmentation."""

    def __init__(self, images: list, labels: list[int], V: int = 1):
        self.images = images
        self.labels = labels
        self.V = V
        self.aug = v2.Compose(
            [
                v2.RandomResizedCrop(128, scale=(0.08, 1.0)),
                v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
                v2.RandomGrayscale(p=0.2),
                v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
                v2.RandomApply([v2.RandomSolarize(threshold=128)], p=0.2),
                v2.RandomHorizontalFlip(),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.test = v2.Compose(
            [
                v2.Resize(128),
                v2.CenterCrop(128),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __getitem__(self, i: int):
        img = self.images[i]
        transform = self.aug if self.V > 1 else self.test
        return torch.stack([transform(img) for _ in range(self.V)]), self.labels[i]

    def __len__(self) -> int:
        return len(self.images)


@torch.no_grad()
def embedding_stats(embs: torch.Tensor) -> dict:
    """Compute per-dim std and Roy-Vetterli effective rank of validation embeddings."""
    x = embs.float()
    std_mean = float(x.std(dim=0).mean().item())
    xc = x - x.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(xc)
    p = (sv * sv)
    p = p / (p.sum() + 1e-12)
    ent = -(p * (p + 1e-12).log()).sum().item()
    eff_rank = float(math.exp(ent))
    return {"emb_std_mean": round(std_mean, 6), "effective_rank": round(eff_rank, 2)}


def run_experiment(
    name: str,
    train_imgs: list,
    train_labels: list[int],
    val_imgs: list,
    val_labels: list[int],
    *,
    lamb: float,
    epochs: int,
    V: int = 4,
    proj_dim: int = 16,
    lr: float = 2e-3,
    bs: int = 256,
    seed: int = 0,
    summary_root: dict | None = None,
) -> dict:
    log(f"=== Starting {name}: lamb={lamb}, epochs={epochs}, V={V}, proj_dim={proj_dim}, lr={lr}, bs={bs}, seed={seed} ===")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    train_ds = CachedHFDataset(train_imgs, train_labels, V=V)
    test_ds = CachedHFDataset(val_imgs, val_labels, V=1)
    num_workers = min(8, (torch.get_num_threads() or 4))
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=True, persistent_workers=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=True,
    )

    net = ViTEncoder(proj_dim=proj_dim).to("cuda")
    probe = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 10)).to("cuda")
    sigreg = SIGReg().to("cuda")

    g1 = {"params": net.parameters(), "lr": lr, "weight_decay": 5e-2}
    g2 = {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7}
    opt = torch.optim.AdamW([g1, g2])

    warmup_steps = len(train_loader)
    total_steps = len(train_loader) * epochs
    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=max(1, total_steps - warmup_steps), eta_min=1e-3)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])
    scaler = GradScaler("cuda", enabled=True)

    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    history = []
    nan_steps = 0
    best_acc = 0.0
    best_epoch = -1

    for epoch in range(epochs):
        net.train()
        probe.train()
        sum_lejepa = sum_sigreg = sum_inv = sum_probe = 0.0
        n_batches = 0

        for vs, y in train_loader:
            vs = vs.to("cuda", non_blocking=True)
            y = y.to("cuda", non_blocking=True)
            with autocast("cuda", dtype=torch.bfloat16):
                emb, proj = net(vs)
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * lamb + inv_loss * (1.0 - lamb)
                y_rep = y.repeat_interleave(V)
                yhat = probe(emb.detach())
                probe_loss = F.cross_entropy(yhat, y_rep)
                loss = lejepa_loss + probe_loss

            if not torch.isfinite(loss):
                nan_steps += 1
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            sum_lejepa += float(lejepa_loss.item())
            sum_sigreg += float(sigreg_loss.item())
            sum_inv += float(inv_loss.item())
            sum_probe += float(probe_loss.item())
            n_batches += 1

        # Eval every epoch (collect embeddings on milestone epochs)
        net.eval()
        probe.eval()
        correct = 0
        collect_emb = (epoch in (0, 9, 24, 49, 99, 199, 399, 599, epochs - 1))
        embs_list = []
        with torch.inference_mode():
            for vs, y in test_loader:
                vs = vs.to("cuda", non_blocking=True)
                y = y.to("cuda", non_blocking=True)
                with autocast("cuda", dtype=torch.bfloat16):
                    emb, _ = net(vs)
                    correct += int((probe(emb).argmax(1) == y).sum().item())
                if collect_emb:
                    embs_list.append(emb.float().cpu())

        acc = correct / len(test_ds)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1

        row = {
            "epoch": epoch + 1,
            "test_acc": round(acc, 6),
            "train_lejepa": round(sum_lejepa / n_batches, 6),
            "train_sigreg": round(sum_sigreg / n_batches, 6),
            "train_inv": round(sum_inv / n_batches, 6),
            "train_probe": round(sum_probe / n_batches, 6),
            "elapsed_s": round(time.time() - t_start, 1),
        }
        if collect_emb:
            row.update(embedding_stats(torch.cat(embs_list, dim=0)))
        history.append(row)

        if (epoch + 1) in (1, 5, 10, 25, 50) or (epoch + 1) % 50 == 0 or (epoch + 1) == epochs:
            extra = f" | std={row['emb_std_mean']} rank={row['effective_rank']}" if collect_emb else ""
            log(
                f"[{name}] ep {epoch+1:3d}/{epochs} | acc={acc*100:.2f}% (best={best_acc*100:.2f}%@{best_epoch}) "
                f"| lejepa={row['train_lejepa']:.4f} inv={row['train_inv']:.4f} sigreg={row['train_sigreg']:.4f} "
                f"| {row['elapsed_s']:.0f}s{extra}"
            )
            if summary_root is not None:
                summary_root[name] = {
                    "config": {"lamb": lamb, "epochs": epochs, "V": V, "proj_dim": proj_dim, "lr": lr, "bs": bs, "seed": seed},
                    "progress_epoch": epoch + 1,
                    "latest": row,
                    "best_acc": round(best_acc, 6),
                    "best_epoch": best_epoch,
                    "nan_steps": nan_steps,
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
                }
                OUT.write_text(json.dumps(summary_root, indent=2))

    # Spearman correlation between train_lejepa and test_acc (skip epoch 1 warmup if > 10 epochs)
    sl = history[1:] if len(history) > 10 else history
    losses = [r["train_lejepa"] for r in sl]
    accs = [r["test_acc"] for r in sl]
    rho, pval = spearmanr(losses, accs)

    milestones = {r["epoch"]: r for r in history if r["epoch"] in (1, 10, 25, 50, 100, 200, 400, 600, epochs)}
    result = {
        "config": {"lamb": lamb, "epochs": epochs, "V": V, "proj_dim": proj_dim, "lr": lr, "bs": bs, "seed": seed},
        "final_epoch": epochs,
        "final_acc": round(history[-1]["test_acc"], 6),
        "best_acc": round(best_acc, 6),
        "best_epoch": best_epoch,
        "final_stats": {k: history[-1][k] for k in ("emb_std_mean", "effective_rank") if k in history[-1]},
        "spearman_lejepa_loss_vs_acc": {"rho": round(float(rho), 6), "abs_rho": round(abs(float(rho)), 6), "pvalue": float(pval)},
        "nan_steps": nan_steps,
        "wall_s": round(time.time() - t_start, 1),
        "sec_per_epoch": round((time.time() - t_start) / epochs, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "milestones": milestones,
    }
    if summary_root is not None:
        summary_root[name] = result
        OUT.write_text(json.dumps(summary_root, indent=2))
    (WORK / f"{name}_history.json").write_text(json.dumps(history, indent=2))
    return result


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | torch={torch.__version__} timm={timm.__version__}")

    t0 = time.time()
    log("Loading frgfm/imagenette (160px) into RAM ...")
    try:
        tr = load_dataset("frgfm/imagenette", "160px", split="train", trust_remote_code=True)
        va = load_dataset("frgfm/imagenette", "160px", split="validation", trust_remote_code=True)
        train_imgs = [item["image"].convert("RGB") for item in tr]
        train_labels = [int(item["label"]) for item in tr]
        val_imgs = [item["image"].convert("RGB") for item in va]
        val_labels = [int(item["label"]) for item in va]
    except Exception as e:
        log(f"HF frgfm/imagenette failed ({e}); falling back to official torchvision Imagenette 160px ...")
        from torchvision.datasets import Imagenette
        tr_tv = Imagenette(str(WORK / "imagenette"), split="train", size="160px", download=True)
        va_tv = Imagenette(str(WORK / "imagenette"), split="val", size="160px", download=True)
        train_imgs = [img.convert("RGB") for img, _ in tr_tv]
        train_labels = [int(lbl) for _, lbl in tr_tv]
        val_imgs = [img.convert("RGB") for img, _ in va_tv]
        val_labels = [int(lbl) for _, lbl in va_tv]
    log(f"Loaded train={len(train_imgs)}, val={len(val_imgs)} in {time.time()-t0:.1f}s")

    summary: dict = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "dataset": {"name": "frgfm/imagenette", "subset": "160px", "train": len(train_imgs), "val": len(val_imgs)},
        "published_ref": {"minimal_md_top1_acc": 0.907, "epochs": 800, "lamb": 0.02, "V": 4, "proj_dim": 16, "bs": 256},
    }
    OUT.write_text(json.dumps(summary, indent=2))

    # O3a: 50-epoch collapse ablation (lamb=0.0, no SIGReg)
    run_experiment(
        "ablation_no_sigreg_50ep",
        train_imgs, train_labels, val_imgs, val_labels,
        lamb=0.0, epochs=50, V=4, proj_dim=16, lr=2e-3, bs=256, seed=0,
        summary_root=summary,
    )

    # O2: Full 800-epoch MINIMAL.md reproduction (lamb=0.02)
    run_experiment(
        "lejepa_minimal_800ep",
        train_imgs, train_labels, val_imgs, val_labels,
        lamb=0.02, epochs=800, V=4, proj_dim=16, lr=2e-3, bs=256, seed=0,
        summary_root=summary,
    )

    log("ALL LEJEPA EXPERIMENTS FINISHED!")


if __name__ == "__main__":
    main()
