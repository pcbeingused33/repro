"""End-to-end Boltzina reproduction script for Colab L4 GPU (staged for short SSH calls)."""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

WORK = Path("/content/boltzina_repro")
SRC = WORK / "src"
DATA = WORK / "scripts" / "data"
OUT = WORK / "results"
OUT.mkdir(parents=True, exist_ok=True)


def gpu_info():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    return r.stdout.strip()


def make_sub_smi(assay: str, n_per_class: int) -> tuple[Path, Path]:
    df = pd.read_csv(DATA / f"{assay}_sub100.csv")
    act = df[df["Activity"] == "Active"].head(n_per_class)
    inact = df[df["Activity"] != "Active"].head(n_per_class)
    sub = pd.concat([act, inact], ignore_index=True)
    sub_csv = OUT / f"{assay}_sub{len(sub)}.csv"
    sub_smi = OUT / f"{assay}_sub{len(sub)}.smi"
    sub.to_csv(sub_csv, index=False)
    with open(sub_smi, "w") as f:
        for _, r in sub.iterrows():
            f.write(f"{r['neut-smiles'].strip()} CID_{r['CID']}\n")
    return sub_csv, sub_smi


def run_assay(assay: str, meta_entry: dict, n_workers: int, n_per_class: int = 30, batch_size: int = 2):
    from boltzina.boltz_setup import setup_boltz_for_run
    from boltzina.docking.grid import determine_grid_center, write_vina_config
    from boltzina.engine import Boltzina
    from boltzina.preparation import prepare_ligands_from_file
    from boltzina.runner import _parse_fasta

    pdb = meta_entry["pdb"]
    ref_smiles = meta_entry["ref_smiles"]
    csv_ref_path, smi_path = make_sub_smi(assay, n_per_class=n_per_class)
    fasta_path = DATA / f"{pdb.lower()}.fasta"

    assay_dir = OUT / assay
    assay_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*76}\nASSAY {assay} (PDB {pdb}, ref={meta_entry['ref_name']}, n={2*n_per_class}, bs={batch_size})\n{'='*76}", flush=True)

    # 1) Boltz-2 holo structure prediction (once per target, with MSA server)
    t_holo0 = time.perf_counter()
    seqs = _parse_fasta(fasta_path)
    boltz_base = assay_dir / "boltz_base"
    fname = pdb.lower()
    torch.cuda.reset_peak_memory_stats()
    work_dir, receptor_pdb, ligand_chain_id = setup_boltz_for_run(
        sequences=seqs,
        representative_smiles=ref_smiles,
        work_base_dir=boltz_base,
        fname=fname,
        boltz_kwargs=dict(
            use_msa_server=True,
            recycling_steps=3,
            sampling_steps=200,
            diffusion_samples=1,
            no_kernels=False,
            seed=42,
        ),
    )
    t_holo = time.perf_counter() - t_holo0
    vram_holo_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(f"  Holo prediction done in {t_holo:.1f}s (peak VRAM {vram_holo_gb:.2f} GiB) | fname={fname}", flush=True)

    # 2) Grid center + Vina config + ligand prep
    center = determine_grid_center(work_dir=work_dir, fname=fname, ligand_chain_id=ligand_chain_id)
    vina_cfg = assay_dir / "vina_config.txt"
    write_vina_config(center=center, output_path=vina_cfg, size=20.0, seed=42)
    pdb_paths, pkl_path = prepare_ligands_from_file(
        input_path=smi_path,
        output_dir=assay_dir / "ligands_prepared",
    )
    ligand_files = [str(p) for p in pdb_paths]
    print(f"  Prepared {len(ligand_files)} ligands | grid_center={center}", flush=True)

    # 3) Boltzina Cycle=5 (default) — keep intermediate files so Cycle=1 reuses Vina poses!
    c5_dir = assay_dir / "cycle5"
    torch.cuda.reset_peak_memory_stats()
    t_c5_0 = time.perf_counter()
    eng5 = Boltzina(
        receptor_pdb=str(receptor_pdb),
        output_dir=str(c5_dir),
        config=str(vina_cfg),
        work_dir=str(work_dir),
        fname=fname,
        seed=42,
        num_workers=n_workers,
        vina_cpu=1,
        batch_size=batch_size,
        use_kernels=True,
        clean_intermediate_files=False,
        run_trunk_and_structure=True,
        ligand_chain_id=ligand_chain_id,
        prepared_mols_file=str(pkl_path),
    )
    eng5.run(ligand_files)
    eng5.save_results_csv(str(assay_dir / "boltzina_cycle5.csv"))
    t_c5 = time.perf_counter() - t_c5_0
    vram_c5_gb = torch.cuda.max_memory_allocated() / (1024**3)
    df5 = eng5.get_results_dataframe()
    print(f"  Boltzina Cycle=5 (dock+score) done in {t_c5:.1f}s ({t_c5/len(ligand_files):.2f}s/lig, peak VRAM {vram_c5_gb:.2f} GiB), rows={len(df5)}", flush=True)
    del eng5
    torch.cuda.empty_cache()

    # 4) Boltzina Cycle=1 — reuse docked poses cleanly (mark any failed Vina idx as done so Vina isn't re-run!)
    c1_dir = assay_dir / "cycle1"
    if c1_dir.exists():
        shutil.rmtree(c1_dir)
    c1_dir.mkdir(parents=True)
    shutil.copytree(c5_dir / "out", c1_dir / "out")
    if (c5_dir / "receptor.pdbqt").exists():
        shutil.copy2(c5_dir / "receptor.pdbqt", c1_dir / "receptor.pdbqt")
    # Touch done on any failed docking idx so Cycle=1 doesn't waste time re-docking failures
    for idx in range(len(ligand_files)):
        d_idx = c1_dir / "out" / str(idx)
        d_idx.mkdir(parents=True, exist_ok=True)
        if not (d_idx / "done").exists():
            (d_idx / "done").touch()

    torch.cuda.reset_peak_memory_stats()
    t_c1_0 = time.perf_counter()
    eng1 = Boltzina(
        receptor_pdb=str(receptor_pdb),
        output_dir=str(c1_dir),
        config=str(vina_cfg),
        work_dir=str(work_dir),
        fname=fname,
        seed=42,
        num_workers=n_workers,
        vina_cpu=1,
        batch_size=batch_size,
        vina_override=False,
        boltz_override=True,
        use_kernels=True,
        clean_intermediate_files=True,
        run_trunk_and_structure=True,
        ligand_chain_id=ligand_chain_id,
        prepared_mols_file=str(pkl_path),
        predict_affinity_args={
            "recycling_steps": 1,
            "sampling_steps": 200,
            "diffusion_samples": 5,
            "max_parallel_samples": 1,
            "write_confidence_summary": False,
            "write_full_pae": False,
            "write_full_pde": False,
        },
    )
    eng1.run(ligand_files)
    eng1.save_results_csv(str(assay_dir / "boltzina_cycle1.csv"))
    t_c1_score = time.perf_counter() - t_c1_0
    vram_c1_gb = torch.cuda.max_memory_allocated() / (1024**3)
    df1 = eng1.get_results_dataframe()
    print(f"  Boltzina Cycle=1 (score-only) done in {t_c1_score:.1f}s ({t_c1_score/max(len(df1),1):.2f}s/lig, peak VRAM {vram_c1_gb:.2f} GiB), rows={len(df1)}", flush=True)
    del eng1
    torch.cuda.empty_cache()

    # 5) Merge with published reference CSV and compute metrics
    ref = pd.read_csv(csv_ref_path)
    ref["cid_key"] = "CID_" + ref["CID"].astype(str)
    ref["y"] = (ref["Activity"] == "Active").astype(int)

    d5 = df5[["ligand_name", "docking_score", "affinity_probability_binary", "affinity_pred_value"]].copy()
    d5["cid_key"] = d5["ligand_name"].map(lambda p: Path(str(p)).stem)
    d5 = d5.drop(columns=["ligand_name"]).rename(
        columns={
            "docking_score": "our_vina",
            "affinity_probability_binary": "our_boltzina_c5",
            "affinity_pred_value": "our_aff_c5",
        }
    )
    d1 = df1[["ligand_name", "affinity_probability_binary", "affinity_pred_value"]].copy()
    d1["cid_key"] = d1["ligand_name"].map(lambda p: Path(str(p)).stem)
    d1 = d1.drop(columns=["ligand_name"]).rename(
        columns={
            "affinity_probability_binary": "our_boltzina_c1",
            "affinity_pred_value": "our_aff_c1",
        }
    )
    m = ref.merge(d5, on="cid_key", how="inner").merge(d1, on="cid_key", how="inner")
    m.to_csv(assay_dir / "merged_comparison.csv", index=False)

    y = m["y"].values
    metrics = {
        "assay": assay,
        "pdb": pdb,
        "n_requested": len(ligand_files),
        "n_matched": int(len(m)),
        "n_actives": int(y.sum()),
        "batch_size": batch_size,
        "time_holo_s": round(t_holo, 2),
        "time_c5_dock_and_score_s": round(t_c5, 2),
        "time_c5_per_lig_s": round(t_c5 / max(len(df5), 1), 3),
        "time_c1_score_only_s": round(t_c1_score, 2),
        "time_c1_score_per_lig_s": round(t_c1_score / max(len(df1), 1), 3),
        "vram_holo_gb": round(vram_holo_gb, 3),
        "vram_c5_gb": round(vram_c5_gb, 3),
        "vram_c1_gb": round(vram_c1_gb, 3),
        "auc_our_boltzina_c5": round(float(roc_auc_score(y, m["our_boltzina_c5"])), 4),
        "auc_pub_boltzina_c5": round(float(roc_auc_score(y, m["score_boltzina"])), 4),
        "auc_our_boltzina_c1": round(float(roc_auc_score(y, m["our_boltzina_c1"])), 4),
        "auc_pub_boltzina_c1": round(float(roc_auc_score(y, m["score_boltzina_recycle1"])), 4),
        "auc_our_vina": round(float(roc_auc_score(y, -m["our_vina"])), 4),
        "auc_pub_vina_dock": round(float(roc_auc_score(y, -m["docking_score_boltzina"])), 4),
        "auc_pub_vina_col": round(float(roc_auc_score(y, m["score_vina"])), 4),
        "ap_our_boltzina_c5": round(float(average_precision_score(y, m["our_boltzina_c5"])), 4),
        "ap_pub_boltzina_c5": round(float(average_precision_score(y, m["score_boltzina"])), 4),
        "spearman_c5_vs_pub": round(float(spearmanr(m["our_boltzina_c5"], m["score_boltzina"]).statistic), 4),
        "pearson_c5_vs_pub": round(float(pearsonr(m["our_boltzina_c5"], m["score_boltzina"]).statistic), 4),
        "spearman_c1_vs_pub": round(float(spearmanr(m["our_boltzina_c1"], m["score_boltzina_recycle1"]).statistic), 4),
        "pearson_c1_vs_pub": round(float(pearsonr(m["our_boltzina_c1"], m["score_boltzina_recycle1"]).statistic), 4),
        "spearman_vina_vs_pub": round(float(spearmanr(m["our_vina"], m["docking_score_boltzina"]).statistic), 4),
    }
    (assay_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics, work_dir, receptor_pdb, fname, ligand_chain_id, vina_cfg, ligand_files, pkl_path


def run_speedup_benchmark(assay: str, work_dir: Path, receptor_pdb: Path, fname: str, ligand_chain_id: str, vina_cfg: Path, ligand_files: list, pkl_path: Path, n_workers: int, n_lig: int = 8):
    """O3: Fair head-to-head timing of Boltz-2 vs Boltzina (Cycle=5) vs Boltzina (Cycle=1) on n_lig ligands."""
    from boltzina.engine import Boltzina
    from boltzina.runner import _parse_fasta
    import yaml

    print(f"\n{'='*76}\nO3 SPEEDUP BENCHMARK on {n_lig} ligands of {assay}\n{'='*76}", flush=True)
    bench_dir = OUT / "speedup_bench"
    if bench_dir.exists():
        shutil.rmtree(bench_dir)
    bench_dir.mkdir(parents=True)

    sub_files = ligand_files[:n_lig]
    # 1) Vina docking + Boltzina Cycle=5 (fresh dir)
    b_c5 = bench_dir / "c5"
    t0 = time.perf_counter()
    eng5 = Boltzina(
        receptor_pdb=str(receptor_pdb), output_dir=str(b_c5), config=str(vina_cfg),
        work_dir=str(work_dir), fname=fname, seed=42, num_workers=n_workers, vina_cpu=1,
        batch_size=1, use_kernels=True, clean_intermediate_files=False,
        run_trunk_and_structure=True, ligand_chain_id=ligand_chain_id,
        prepared_mols_file=str(pkl_path),
    )
    eng5.run(sub_files)
    t_bz5_total = time.perf_counter() - t0
    n_ok = len(eng5.get_results_dataframe())
    del eng5
    torch.cuda.empty_cache()

    # 2) Boltzina Cycle=5 scoring ONLY (reusing docked poses)
    b_c5_score = bench_dir / "c5_score"
    b_c5_score.mkdir(parents=True)
    shutil.copytree(b_c5 / "out", b_c5_score / "out")
    if (b_c5 / "receptor.pdbqt").exists():
        shutil.copy2(b_c5 / "receptor.pdbqt", b_c5_score / "receptor.pdbqt")
    for idx in range(len(sub_files)):
        d_idx = b_c5_score / "out" / str(idx)
        d_idx.mkdir(parents=True, exist_ok=True)
        if not (d_idx / "done").exists():
            (d_idx / "done").touch()
    t0 = time.perf_counter()
    eng5s = Boltzina(
        receptor_pdb=str(receptor_pdb), output_dir=str(b_c5_score), config=str(vina_cfg),
        work_dir=str(work_dir), fname=fname, seed=42, num_workers=n_workers, vina_cpu=1,
        batch_size=1, vina_override=False, boltz_override=True, use_kernels=True,
        clean_intermediate_files=True, run_trunk_and_structure=True,
        ligand_chain_id=ligand_chain_id, prepared_mols_file=str(pkl_path),
    )
    eng5s.run(sub_files)
    t_bz5_score = time.perf_counter() - t0
    del eng5s
    torch.cuda.empty_cache()

    # 3) Boltzina Cycle=1 scoring ONLY (reusing docked poses)
    b_c1_score = bench_dir / "c1_score"
    b_c1_score.mkdir(parents=True)
    shutil.copytree(b_c5 / "out", b_c1_score / "out")
    if (b_c5 / "receptor.pdbqt").exists():
        shutil.copy2(b_c5 / "receptor.pdbqt", b_c1_score / "receptor.pdbqt")
    for idx in range(len(sub_files)):
        d_idx = b_c1_score / "out" / str(idx)
        d_idx.mkdir(parents=True, exist_ok=True)
        if not (d_idx / "done").exists():
            (d_idx / "done").touch()
    t0 = time.perf_counter()
    eng1s = Boltzina(
        receptor_pdb=str(receptor_pdb), output_dir=str(b_c1_score), config=str(vina_cfg),
        work_dir=str(work_dir), fname=fname, seed=42, num_workers=n_workers, vina_cpu=1,
        batch_size=1, vina_override=False, boltz_override=True, use_kernels=True,
        clean_intermediate_files=True, run_trunk_and_structure=True,
        ligand_chain_id=ligand_chain_id, prepared_mols_file=str(pkl_path),
        predict_affinity_args={
            "recycling_steps": 1, "sampling_steps": 200, "diffusion_samples": 5,
            "max_parallel_samples": 1, "write_confidence_summary": False,
            "write_full_pae": False, "write_full_pde": False,
        },
    )
    eng1s.run(sub_files)
    t_bz1_score = time.perf_counter() - t0
    del eng1s
    torch.cuda.empty_cache()

    t_vina_est = max(t_bz5_total - t_bz5_score, 0.0)
    t_bz1_total = t_vina_est + t_bz1_score

    # 4) Original Boltz-2 (`boltz predict`) on the SAME n_lig ligands reusing precomputed MSA
    msa_files = list((work_dir / "msa").glob("*.csv"))
    msa_path = str(msa_files[0]) if msa_files else "empty"
    seqs = _parse_fasta(DATA / "3evg.fasta")
    ref_df = pd.read_csv(DATA / f"{assay}_sub100.csv")
    smi_map = {f"CID_{r['CID']}": r["neut-smiles"].strip() for _, r in ref_df.iterrows()}

    b2_in = bench_dir / "boltz2_in"
    b2_in.mkdir(parents=True)
    for fp in sub_files:
        name = Path(fp).stem
        cfg = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": seqs[0], "msa": msa_path}},
                {"ligand": {"id": "B", "smiles": smi_map[name]}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
        }
        with open(b2_in / f"{name}.yaml", "w") as f:
            yaml.dump(cfg, f, sort_keys=False)

    b2_out = bench_dir / "boltz2_out"
    t0 = time.perf_counter()
    p = subprocess.run(
        ["boltz", "predict", str(b2_in), "--out_dir", str(b2_out), "--model", "boltz2", "--recycling_steps", "3", "--sampling_steps", "200", "--diffusion_samples", "1", "--seed", "42"],
        capture_output=True, text=True, check=False,
    )
    t_b2_total = time.perf_counter() - t0
    if p.returncode != 0:
        print("Boltz-2 predict stderr:", p.stderr[-1000:], flush=True)

    res = {
        "n_lig": n_lig,
        "n_ok_boltzina": n_ok,
        "msa_reused": msa_path,
        "boltz2_returncode": p.returncode,
        "boltz2_total_s": round(t_b2_total, 2),
        "boltz2_per_lig_s": round(t_b2_total / n_lig, 2),
        "boltzina_c5_total_s": round(t_bz5_total, 2),
        "boltzina_c5_per_lig_s": round(t_bz5_total / n_lig, 2),
        "boltzina_c5_score_only_per_lig_s": round(t_bz5_score / n_lig, 2),
        "boltzina_c1_score_only_per_lig_s": round(t_bz1_score / n_lig, 2),
        "vina_est_per_lig_s": round(t_vina_est / n_lig, 2),
        "boltzina_c1_total_est_per_lig_s": round(t_bz1_total / n_lig, 2),
        "speedup_c5_total": round(t_b2_total / max(t_bz5_total, 1e-6), 2),
        "speedup_c1_total_est": round(t_b2_total / max(t_bz1_total, 1e-6), 2),
        "speedup_c5_score_only": round(t_b2_total / max(t_bz5_score, 1e-6), 2),
        "speedup_c1_score_only": round(t_b2_total / max(t_bz1_score, 1e-6), 2),
    }
    (OUT / "speedup_3evg.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["588689", "434954-2097"])
    ap.add_argument("--n-per-class", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    meta = json.loads((DATA / "meta.json").read_text())
    n_cpu = os.cpu_count() or 4
    n_workers = min(n_cpu, 12)
    print(f"STAGE {args.stage} | GPU: {gpu_info()} | CPUs: {n_cpu} | workers={n_workers} | torch: {torch.__version__}", flush=True)

    m, wd, rec, fn, ch, vcfg, lfiles, pkl = run_assay(
        args.stage, meta[args.stage], n_workers=n_workers, n_per_class=args.n_per_class, batch_size=args.batch_size
    )
    if args.stage == "588689":
        run_speedup_benchmark("588689", wd, rec, fn, ch, vcfg, lfiles, pkl, n_workers=n_workers, n_lig=8)


if __name__ == "__main__":
    main()
