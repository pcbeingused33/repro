#!/usr/bin/env python3
"""Local RTX 5060 Ti reproduction of Theta (arXiv:2612.25075) Table 4 (unseen CIFAR zoos) & pytest."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import timm
import torch
import torchvision
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18


SRC_DIR = Path("/work")
DATA_DIR = Path("/tmp/data")
LOGS_DIR = Path("/logs")

EVAL_SPECS = [
    {
        "name": "resnet18_cifar10",
        "label": "ResNet-18 CIFAR-10 (unseen)",
        "dataset": "cifar10",
        "repo_id": "weightspacelabs/eval-zoo-resnet18-cifar10",
        "filename": "models/model_00/epoch_050.safetensors",
        "has_bn": True,
        "published": {
            "orig": 86.3,
            "theta-200M": {"enc": 79.0, "ref10": 80.6},
            "theta-1B": {"enc": 82.0, "ref10": 82.7},
            "theta-3B": {"enc": 83.0, "ref10": 84.4},
        },
    },
    {
        "name": "resnet18_cifar100",
        "label": "ResNet-18 CIFAR-100 (unseen)",
        "dataset": "cifar100",
        "repo_id": "weightspacelabs/eval-zoo-resnet18-cifar100",
        "filename": "models/model_00/epoch_060.safetensors",
        "has_bn": True,
        "published": {
            "orig": 69.6,
            "theta-200M": {"enc": 59.1, "ref10": 63.2},
            "theta-1B": {"enc": 58.2, "ref10": 65.9},
            "theta-3B": {"enc": 60.3, "ref10": 65.4},
        },
    },
    {
        "name": "vit_s_cifar10",
        "label": "ViT-S CIFAR-10 (unseen)",
        "dataset": "cifar10",
        "repo_id": "weightspacelabs/eval-zoo-vit-cifar10",
        "filename": "models/model_00/epoch_100.safetensors",
        "has_bn": False,
        "published": {
            "orig": 85.1,
            "theta-200M": {"enc": 39.2, "ref10": 60.9},
            "theta-1B": {"enc": 64.1, "ref10": 74.7},
            "theta-3B": {"enc": 73.3, "ref10": 81.8},
        },
    },
]


def make_cifar_resnet18(num_classes: int) -> nn.Module:
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def make_network(name: str) -> nn.Module:
    if name == "resnet18_cifar10":
        return make_cifar_resnet18(10)
    if name == "resnet18_cifar100":
        return make_cifar_resnet18(100)
    if name == "vit_s_cifar10":
        return timm.create_model(
            "vit_small_patch16_224", img_size=32, patch_size=4, num_classes=10
        )
    raise ValueError(f"Unknown network: {name}")


def get_datasets(name: str, download: bool):
    if name == "cifar10":
        tf = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
                ),
            ]
        )
        train_ds = torchvision.datasets.CIFAR10(
            str(DATA_DIR), train=True, download=download, transform=tf
        )
        test_ds = torchvision.datasets.CIFAR10(
            str(DATA_DIR), train=False, download=download, transform=tf
        )
        return train_ds, test_ds
    if name == "cifar100":
        tf = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
                ),
            ]
        )
        train_ds = torchvision.datasets.CIFAR100(
            str(DATA_DIR), train=True, download=download, transform=tf
        )
        test_ds = torchvision.datasets.CIFAR100(
            str(DATA_DIR), train=False, download=download, transform=tf
        )
        return train_ds, test_ds
    raise ValueError(f"Unknown dataset: {name}")


def phase_prefetch(backbones: list[str]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[prefetch] Downloading CIFAR-10 and CIFAR-100...", flush=True)
    get_datasets("cifar10", download=True)
    get_datasets("cifar100", download=True)

    for spec in EVAL_SPECS:
        print(f"[prefetch] Downloading {spec['repo_id']} :: {spec['filename']}", flush=True)
        path = hf_hub_download(
            spec["repo_id"], spec["filename"], repo_type="dataset"
        )
        print(f"  -> {path}", flush=True)

    for bb in backbones:
        repo_id = f"weightspacelabs/{bb}"
        print(f"[prefetch] Downloading {repo_id}...", flush=True)
        path = snapshot_download(repo_id)
        print(f"  -> {path}", flush=True)
    print("[prefetch] Done.", flush=True)


@torch.no_grad()
def recalibrate_bn(network: nn.Module, train_ds, device: str, max_batches: int = 20) -> None:
    """Recompute BatchNorm running stats on unlabeled training batches (Section 6.2 / App. D.2)."""
    network = network.to(device)
    for m in network.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if m.running_mean is not None:
                m.running_mean = torch.zeros_like(m.running_mean)
            if m.running_var is not None:
                m.running_var = torch.ones_like(m.running_var)
            if m.num_batches_tracked is not None:
                m.num_batches_tracked = torch.zeros_like(m.num_batches_tracked)
            m.momentum = None  # cumulative moving average
    network.train()
    gen = torch.Generator().manual_seed(0)
    loader = DataLoader(train_ds, batch_size=256, shuffle=True, generator=gen, num_workers=0)
    for idx, (images, _) in enumerate(loader):
        if idx >= max_batches:
            break
        network(images.to(device))
    network.eval()


@torch.inference_mode()
def evaluate_top1(network: nn.Module, test_ds, device: str) -> float:
    network = network.to(device).eval()
    correct = 0
    loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    for images, labels in loader:
        correct += (network(images.to(device)).argmax(1) == labels.to(device)).sum().item()
    return 100.0 * correct / len(test_ds)


def refine_latents(
    pipeline,
    encoded,
    device: str,
    steps: int = 10,
    lr: float = 0.05,
    windows_per_batch: int = 2,
    use_bf16_amp: bool = True,
):
    from theta import EncodedModel

    windows = pipeline.prepare_state(encoded.state_dict)
    refined = []
    final_errors = []

    for start in range(0, len(windows), windows_per_batch):
        batch = windows[start : start + windows_per_batch]
        tokens = torch.stack([w.tokens for w in batch]).float().to(device)
        mask = torch.stack([w.mask for w in batch]).to(device)
        positions = torch.stack([w.pos for w in batch]).to(device)
        signals = {
            name: torch.stack([w.signals[name] for w in batch]).to(device)
            for name in batch[0].signals
        }

        z = (
            torch.stack([lat.float() for lat in encoded.latents[start : start + windows_per_batch]])
            .to(device)
            .requires_grad_()
        )
        optimizer = torch.optim.Adam([z], lr=lr)
        last_err = None
        for _ in range(steps):
            if use_bf16_amp and device.startswith("cuda"):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    decoded = pipeline.model.decode(
                        z, positions, signals=signals, output_device=None
                    )
            else:
                decoded = pipeline.model.decode(
                    z, positions, signals=signals, output_device=None
                )
            decoded_f = decoded.float()
            errors = ((decoded_f - tokens) ** 2 * mask).sum((1, 2)) / (
                (tokens**2) * mask
            ).sum((1, 2))
            loss = errors.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_err = errors.detach().cpu().tolist()

        if last_err is not None:
            final_errors.extend(last_err)
        refined.extend(z.detach().cpu().unbind(0))
        del tokens, mask, positions, signals, z, optimizer
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    mean_rel_err = float(sum(final_errors) / max(1, len(final_errors)))
    return EncodedModel(latents=refined, state_dict=encoded.state_dict), mean_rel_err


def run_pytest() -> dict:
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/"],
        cwd=str(SRC_DIR),
        capture_output=True,
        text=True,
    )
    elapsed = round(time.time() - t0, 2)
    out = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
    (LOGS_DIR / "pytest.out").write_text(out)
    print(f"[O2 pytest] rc={proc.returncode} ({elapsed}s)\n{out.strip()}", flush=True)
    return {
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "summary_line": [ln for ln in out.splitlines() if ln.strip()][-1] if out.strip() else "",
    }


def phase_eval(backbones: list[str], steps: int = 10) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    summary = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        if device == "cuda"
        else 0.0,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "steps": steps,
        "bn_recal_batches": 20,
        "o2_pytest": run_pytest(),
        "originals": {},
        "results": {},
    }

    datasets_cache = {
        "cifar10": get_datasets("cifar10", download=False),
        "cifar100": get_datasets("cifar100", download=False),
    }

    # Load and evaluate original checkpoints once
    orig_models = {}
    for spec in EVAL_SPECS:
        ckpt_path = hf_hub_download(
            spec["repo_id"],
            spec["filename"],
            repo_type="dataset",
            local_files_only=True,
        )
        net = make_network(spec["name"])
        net.load_state_dict(load_file(ckpt_path), strict=True)
        _, test_ds = datasets_cache[spec["dataset"]]
        orig_acc = round(evaluate_top1(net, test_ds, device), 2)
        net.cpu()
        orig_models[spec["name"]] = net
        summary["originals"][spec["name"]] = {
            "label": spec["label"],
            "measured_top1": orig_acc,
            "published_top1": spec["published"]["orig"],
            "diff_pp": round(orig_acc - spec["published"]["orig"], 2),
        }
        print(
            f"[orig] {spec['label']}: {orig_acc:.2f}% (paper: {spec['published']['orig']:.1f}%)",
            flush=True,
        )

    from theta import WeightSpacePipeline

    for bb in backbones:
        t_bb = time.time()
        print(f"\n=== Loading weightspacelabs/{bb} ===", flush=True)
        # Load Theta in bfloat16 for >=1B on 8GB GPU, fp32 for 200M (pipeline uses bfloat16 autocast either way)
        load_bf16 = bb != "theta-200M" and device == "cuda"
        pipeline = WeightSpacePipeline.from_pretrained(
            f"weightspacelabs/{bb}", local_files_only=True
        )
        if load_bf16:
            pipeline.model = pipeline.model.to(device=device, dtype=torch.bfloat16)
        else:
            pipeline.model = pipeline.model.to(device=device)
        pipeline.model.requires_grad_(False)
        pipeline.model.eval()

        batch_size = 4 if bb == "theta-200M" else 2
        win_batch = 4 if bb == "theta-200M" else 1
        summary["results"][bb] = {
            "model_dtype": "bfloat16" if load_bf16 else "float32",
            "encode_batch_size": batch_size,
            "refine_windows_per_batch": win_batch,
            "networks": {},
        }

        for spec in EVAL_SPECS:
            t0 = time.time()
            net = orig_models[spec["name"]]
            train_ds, test_ds = datasets_cache[spec["dataset"]]

            encoded = pipeline.encode(net, batch_size=batch_size)
            decoded = pipeline.decode(encoded, batch_size=batch_size)
            recon = copy.deepcopy(net)
            recon.load_state_dict(
                {k: v.detach().clone() for k, v in decoded.state_dict.items()},
                strict=True,
            )
            enc_raw_acc = round(evaluate_top1(recon, test_ds, device), 2)
            if spec["has_bn"]:
                recalibrate_bn(recon, train_ds, device, max_batches=20)
                enc_acc = round(evaluate_top1(recon, test_ds, device), 2)
            else:
                enc_acc = enc_raw_acc
            recon.cpu()
            del recon, decoded
            if device == "cuda":
                torch.cuda.empty_cache()

            t_ref = time.time()
            refined, mean_rel_err = refine_latents(
                pipeline,
                encoded,
                device=device,
                steps=steps,
                lr=0.05,
                windows_per_batch=win_batch,
                use_bf16_amp=True,
            )
            ref_decoded = pipeline.decode(refined, batch_size=batch_size)
            ref_net = copy.deepcopy(net)
            ref_net.load_state_dict(
                {k: v.detach().clone() for k, v in ref_decoded.state_dict.items()},
                strict=True,
            )
            ref_raw_acc = round(evaluate_top1(ref_net, test_ds, device), 2)
            if spec["has_bn"]:
                recalibrate_bn(ref_net, train_ds, device, max_batches=20)
                ref_acc = round(evaluate_top1(ref_net, test_ds, device), 2)
            else:
                ref_acc = ref_raw_acc
            ref_net.cpu()
            del ref_net, ref_decoded, refined, encoded
            if device == "cuda":
                torch.cuda.empty_cache()

            pub = spec["published"][bb]
            row = {
                "label": spec["label"],
                "num_windows": len(pipeline.prepare_state(net.state_dict())),
                "enc_raw_top1": enc_raw_acc,
                "enc_top1": enc_acc,
                "enc_published": pub["enc"],
                "enc_diff_pp": round(enc_acc - pub["enc"], 2),
                "ref10_raw_top1": ref_raw_acc,
                "ref10_top1": ref_acc,
                "ref10_published": pub["ref10"],
                "ref10_diff_pp": round(ref_acc - pub["ref10"], 2),
                "mean_final_rel_sq_err": round(mean_rel_err, 6),
                "refine_s": round(time.time() - t_ref, 2),
                "total_s": round(time.time() - t0, 2),
            }
            summary["results"][bb]["networks"][spec["name"]] = row
            print(
                f"[{bb}] {spec['label']}: enc={enc_acc:.2f}% (paper {pub['enc']:.1f}%, Δ={row['enc_diff_pp']:+.2f} pp) "
                f"-> +10={ref_acc:.2f}% (paper {pub['ref10']:.1f}%, Δ={row['ref10_diff_pp']:+.2f} pp) "
                f"[rel_err={mean_rel_err:.4f}, {row['total_s']}s]",
                flush=True,
            )

            # Save incrementally
            (LOGS_DIR / "theta_summary.json").write_text(json.dumps(summary, indent=2))

        summary["results"][bb]["elapsed_s"] = round(time.time() - t_bb, 2)
        del pipeline
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        (LOGS_DIR / "theta_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n[DONE] Saved logs/theta_summary.json", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prefetch", "eval"), required=True)
    parser.add_argument(
        "--backbones",
        type=str,
        default="theta-200M,theta-1B",
        help="Comma-separated Theta checkpoints",
    )
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    if args.phase == "prefetch":
        phase_prefetch(backbones)
    else:
        phase_eval(backbones, steps=args.steps)


if __name__ == "__main__":
    main()
