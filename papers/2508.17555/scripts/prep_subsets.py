"""Prepare stratified 100-compound MF-PCBA subsets for Colab L4 reproduction of Boltzina."""

import csv
import io
import json
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "tmp" / "mf-pcba_test.zip"
OUT_DIR = ROOT / "scripts" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = {
    "588689": {
        "csv_in_zip": "mf-pcba_test/588689.csv",
        "pdb": "3EVG",
        "fasta": ">3EVG_1|Chain A|Dengue NS5\nMTGNIGETLGEKWKSRLNALGKSEFQIYKKSGIQEVDRTLAKEGIKRGETDHHAVSRGSAKLRWFVERNMVTPEGKVVDLGCGRGGWSYYCGGLKNVREVKGLTKGGPGHEEPIPMSTYGWNLVRLQSGVDVFFIPPEKCDTLLCDIGESSPNPTVEAGRTLRVLNLVENWLNNNTQFCIKVLNPYMPSVIEKMEALQRKYGGALVRNPLSRNSTHEMYWVSNASGNIVSSVNMISRMLINRFTMRYKKATYEPDVDLGSGTRNIGSSSHHHHHH\n",
        "ref_smiles": "N[C@@H](CCSC[C@H]1O[C@H]([C@H](O)[C@@H]1O)n2cnc3c(N)ncnc23)C(O)=O",
        "ref_name": "SAH",
    },
    "434954-2097": {
        "csv_in_zip": "mf-pcba_test/434954-2097.csv",
        "pdb": "1J1B",
        "fasta": ">1J1B_1|Chain A|GSK-3beta\nMSGRPRTTSFAESCKPVQQPSAFGSMKVSRDKDGSKVTTVVATPGQGPDRPQEVSYTDTKVIGNGSFGVVYQAKLCDSGELVAIKKVLQDKRFKNRELQIMRKLDHCNIVRLRYFFYSSGEKKDEVYLNLVLDYVPETVYRVARHYSRAKQTLPVIYVKLYMYQLFRSLAYIHSFGICHRDIKPQNLLLDPDTAVLKLCDFGSAKQLVRGEPNVSYICSRYYRAPELIFGATDYTSSIDVWSAGCVLAELLLGQPIFPGDSGVDQLVEIIKVLGTPTREQIREMNPNYTEFKFPQIKAHPWTKVFRPRTPPEAIALCSRLLEYTPTARLTPLEACAHSFFDELRDPNVKLPNGRDTPALFNFTTQELSSNPPLATILIPPHARIQAAASTPTNATAASDANTGDRGQTNNAASASASNST\n",
        "ref_smiles": "Nc1ncnc2n(cnc12)[C@@H]3O[C@H](CO[P](O)(=O)O[P](O)(=O)N[P](O)(O)=O)[C@@H](O)[C@H]3O",
        "ref_name": "ANP",
    },
}


def roc_auc(y, s):
    pairs = sorted(zip(s, y), key=lambda x: -x[0])
    P = sum(y)
    N = len(y) - P
    tp = 0
    auc = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        d_tp = sum(pairs[k][1] for k in range(i, j))
        d_fp = (j - i) - d_tp
        auc += d_fp * (tp + 0.5 * d_tp)
        tp += d_tp
        i = j
    return auc / (P * N)


def main():
    meta = {}
    with zipfile.ZipFile(ZIP_PATH) as z:
        for assay, info in TARGETS.items():
            rows = list(csv.DictReader(io.TextIOWrapper(z.open(info["csv_in_zip"]))))
            valid = [
                r for r in rows
                if r["neut-smiles"].strip()
                and r["score_boltzina"] not in ("", "nan")
                and r["score_boltzina_recycle1"] not in ("", "nan")
                and r["score_vina"] not in ("", "nan")
                and r["docking_score_boltzina"] not in ("", "nan")
            ]
            actives = [r for r in valid if r["Activity"] == "Active"]
            inactives = [r for r in valid if r["Activity"] != "Active"]
            rng = random.Random(42)
            sub = rng.sample(actives, 50) + rng.sample(inactives, 50)
            rng.shuffle(sub)

            csv_out = OUT_DIR / f"{assay}_sub100.csv"
            with open(csv_out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(sub[0].keys()))
                w.writeheader()
                w.writerows(sub)

            smi_out = OUT_DIR / f"{assay}_sub100.smi"
            with open(smi_out, "w") as f:
                for r in sub:
                    f.write(f"{r['neut-smiles'].strip()} CID_{r['CID']}\n")

            (OUT_DIR / f"{info['pdb'].lower()}.fasta").write_text(info["fasta"])

            y = [1 if r["Activity"] == "Active" else 0 for r in sub]
            pub_aucs = {
                k: round(roc_auc(y, [float(r[k]) for r in sub]), 4)
                for k in ["score_boltz2", "score_boltzina", "score_boltzina_recycle1", "score_vina"]
            }
            pub_aucs["neg_docking_score_boltzina"] = round(
                roc_auc(y, [-float(r["docking_score_boltzina"]) for r in sub]), 4
            )
            meta[assay] = {
                "pdb": info["pdb"],
                "ref_name": info["ref_name"],
                "ref_smiles": info["ref_smiles"],
                "n_sub": len(sub),
                "pub_aucs_on_sub100": pub_aucs,
            }
            print(f"{assay} ({info['pdb']}): 50+50 sampled | pub AUCs on sub100: {pub_aucs}")

    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved subsets to", OUT_DIR)


if __name__ == "__main__":
    main()
