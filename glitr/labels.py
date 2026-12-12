"""Trend and net-change labels from per-component segmentation volumes."""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

COMPONENTS = ("necrosis", "tumor", "edema")   # tumor = enhancing tumor
LABELS = {-1: "Decrease", 0: "Stable", 1: "Increase", 2: "Fluctuating"}
THRESH = {"necrosis": (0.25, 0.65), "tumor": (0.40, 0.65), "edema": (0.15, 0.15)}   # (growth, shrinkage), share of the earlier volume

# region names of DeepBraTumIA, the automatic segmentation of LUMIERE
LUMIERE_REGION = {"necrosis": "Necrotic_NonEnhancing", "tumor": "Enhancing_Core", "edema": "Edema_Compartment"}
MU_LABEL_ID = {"necrosis": 1, "edema": 2, "tumor": 3}   # 4 = resection cavity, not used
MU_EXCLUDED = {"PatientID_0081"}   # its second scan is dated before its first


def step(prev, cur, comp):
    up, down = THRESH[comp]
    if prev <= 0:                       # absent at the earlier scan: a rise if present at the later one
        return 1 if cur > 0 else 0
    r = (cur - prev) / prev
    return 1 if r > up else -1 if r < -down else 0


def trend(vols, comp):
    s = [step(a, b, comp) for a, b in zip(vols[:-1], vols[1:])]
    return 2 if 1 in s and -1 in s else 1 if 1 in s else -1 if -1 in s else 0


def net(vols, comp):
    return step(vols[0], vols[-1], comp)


def rows_for(pid, series):
    out = []
    for i, comp in enumerate(COMPONENTS):
        out.append((pid, i + 1, comp, trend(series[comp], comp)))
        out.append((pid, i + 4, comp, net(series[comp], comp)))
    return out


def week_key(name):   # week-000-2 = second scan of week 0
    week, index = re.fullmatch(r"week-(\d+)(?:-(\d+))?", name).groups()
    return int(week), int(index or 0)


def lumiere_labels(volumes_csv):
    rows = []
    for pid, g in pd.read_csv(volumes_csv).groupby("Patient"):
        v = g.pivot(index="Timepoint", columns="Label", values="NumberOfVoxels")
        v = v.loc[sorted(v.index, key=week_key)]
        rows += rows_for(pid, {c: v[LUMIERE_REGION[c]].tolist() for c in COMPONENTS})
    return rows


def mu_labels(root):
    import nibabel as nib
    rows = []
    for pdir in sorted(glob.glob(os.path.join(root, "PatientID_*"))):
        pid = os.path.basename(pdir)
        if pid in MU_EXCLUDED:
            continue
        series = {c: [] for c in COMPONENTS}
        for tp in sorted(glob.glob(os.path.join(pdir, "Timepoint_*")), key=lambda p: int(p.rsplit("_", 1)[1])):
            mask = glob.glob(os.path.join(tp, "*_tumorMask.nii.gz"))
            if not mask:
                continue
            counts = np.bincount(nib.load(mask[0]).get_fdata().astype(np.int32).ravel(), minlength=5)
            for c in COMPONENTS:
                series[c].append(int(counts[MU_LABEL_ID[c]]))
        if len(series["necrosis"]) >= 2:
            rows += rows_for(pid, series)
    return sorted(rows, key=lambda r: (r[0], r[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cohort", choices=["lumiere", "mu"])
    ap.add_argument("--volumes", default="configs/lumiere_volumes.csv", help="lumiere: CSV with Patient, Timepoint, Label, NumberOfVoxels")
    ap.add_argument("--root", help="mu: MU-Glioma-Post folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cohort == "mu" and not a.root:
        ap.error("mu needs --root")
    rows = lumiere_labels(a.volumes) if a.cohort == "lumiere" else mu_labels(a.root)
    pd.DataFrame(rows, columns=["Patient_ID", "Question_ID", "Component", "Trend_Direction"]).to_csv(a.out, index=False)
    d = pd.Series([r[3] for r in rows]).map(LABELS).value_counts().to_dict()
    print(f"wrote {a.out}: {len(rows)} rows, {len({r[0] for r in rows})} patients, {d}")


if __name__ == "__main__":
    main()
