"""Raw MRI to frozen per-scan features, one .pt per patient."""
import argparse
import csv
import glob
import os
import re
import zlib

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import find_objects, label, zoom

SHAPE, RESIZE, RESIZE_RESNET = (128, 192, 192), (96, 96, 96), (80, 112, 112)
LUMIERE_SEQ = {"CT1": "CT1_r2s_bet_reg.nii.gz", "T1": "T1_r2s_bet_reg.nii.gz", "T2": "T2_r2s_bet_reg.nii.gz",
               "FLAIR": "FLAIR_r2s_bet_reg.nii.gz"}
MU_SEQ = {"CT1": "t1c", "T1": "t1n", "T2": "t2w", "FLAIR": "t2f"}
MU_FALLBACK_WEEKS = 11.0   # median gap between MU scans, used only for a scan whose day is missing


def load_ras(path):
    img = nib.as_closest_canonical(nib.load(path))
    z = img.header.get_zooms()[:3]
    return np.transpose(img.get_fdata().astype(np.float32), (2, 1, 0)), (float(z[2]), float(z[1]), float(z[0]))


def resample(vol, spacing, order):
    return zoom(vol, tuple(spacing), order=order)


def crop(vol, centre):
    out = np.zeros(SHAPE, dtype=vol.dtype)
    start = [c - s // 2 for c, s in zip(centre, SHAPE)]
    lo = [max(a, 0) for a in start]
    hi = [min(a + s, d) for a, s, d in zip(start, SHAPE, vol.shape)]
    out[tuple(slice(l - a, h - a) for l, h, a in zip(lo, hi, start))] = vol[tuple(slice(l, h) for l, h in zip(lo, hi))]
    return out


def brain_centre(path):
    vol, sp = load_ras(path)
    brain = resample((vol > 0).astype(np.uint8), sp, 0)
    if not brain.any():
        return tuple(s // 2 for s in brain.shape)
    cc, n = label(brain)
    biggest = 1 + int(np.argmax([(cc == i).sum() for i in range(1, n + 1)]))
    z, y, x = find_objects(cc == biggest)[0]
    return (z.start + z.stop) // 2, (y.start + y.stop) // 2, (x.start + x.stop) // 2


def normalise(vol, rng):
    fg = vol > 0
    if not fg.any():
        return np.zeros_like(vol)
    ref = vol[fg]
    if ref.size > 1_000_000:
        ref = ref[rng.choice(ref.size, 1_000_000, replace=False)]
    lo, hi = np.percentile(ref, [0.5, 99.5])
    v = np.clip(vol, lo, hi)
    m, s = v[fg].mean(), v[fg].std()
    return np.where(fg, (v - m) / s, 0.0).astype(np.float32) if s > 1e-6 else np.zeros_like(vol)


def nonzero_z(x, eps=1e-5):   # second z-score after resizing, as in BrainIAC's own preprocessing
    m = (x != 0).float()
    n = m.sum().clamp(min=1.0)
    mu = (x * m).sum() / n
    sd = (((x - mu) * m) ** 2).sum().div(n).sqrt().clamp(min=eps)
    return (x - mu) * m / sd


class BrainIAC:

    def __init__(self, device, ckpt, mean_pool=False):
        from monai.networks.nets import ViT
        vit = ViT(in_channels=1, img_size=RESIZE, patch_size=(16, 16, 16), hidden_size=768, mlp_dim=3072, num_layers=12, num_heads=12)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = {k[len("backbone."):]: v for k, v in sd.get("state_dict", sd).items() if k.startswith("backbone.")}
        missing, unexpected = vit.load_state_dict(sd, strict=False)

        # newer MONAI ViT blocks have cross-attention weights that the checkpoint lacks; they are unused
        assert sd and not unexpected and all("cross_attn" in k for k in missing), (missing[:5], unexpected[:5])
        self.net = vit.eval().requires_grad_(False).to(device)
        self.device, self.mean_pool = device, mean_pool

    @torch.no_grad()
    def __call__(self, vol):
        x = F.interpolate(torch.from_numpy(vol)[None, None].to(self.device), size=RESIZE, mode="trilinear", align_corners=False)
        # BrainIAC gives one vector per patch and no class token; as its authors do, GLiTR uses the first patch vector
        patches = self.net(nonzero_z(x))[0][0]
        return (patches.mean(0) if self.mean_pool else patches[0]).cpu()


class ResNet18:   # encoder ablation: pre-trained on Kinetics-400 videos, so the volume is repeated in three channels

    def __init__(self, device):
        from torchvision.models.video import R3D_18_Weights, r3d_18
        net = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
        net.fc = torch.nn.Identity()
        self.net, self.device = net.eval().requires_grad_(False).to(device), device

    @torch.no_grad()
    def __call__(self, vol):
        x = F.interpolate(torch.from_numpy(vol)[None, None].to(self.device), size=RESIZE_RESNET, mode="trilinear", align_corners=False)
        return self.net(x.repeat(1, 3, 1, 1, 1))[0].cpu()


class MedicalNet:   # encoder ablation: 3D ResNet-18 pre-trained on medical segmentation tasks

    def __init__(self, device):
        from monai.networks.nets.resnet import get_medicalnet_pretrained_resnet_args, resnet18
        bias, shortcut = get_medicalnet_pretrained_resnet_args(18)
        net = resnet18(pretrained=True, spatial_dims=3, n_input_channels=1, feed_forward=False, shortcut_type=shortcut, bias_downsample=bias)
        self.net, self.device = net.eval().requires_grad_(False).to(device), device

    @torch.no_grad()
    def __call__(self, vol):
        x = F.interpolate(torch.from_numpy(vol)[None, None].to(self.device), size=RESIZE_RESNET, mode="trilinear", align_corners=False)
        return self.net(nonzero_z(x))[0].cpu()


def load_encoder(name, device, ckpt):
    if name == "resnet18":
        return ResNet18(device)
    if name == "medicalnet":
        return MedicalNet(device)
    return BrainIAC(device, ckpt, mean_pool=name == "brainiac_mean")


def encode_patient(scans, enc, rng):
    feats = []
    for s in scans:
        centre = brain_centre(s["paths"]["CT1"])
        f = []
        for seq in ("CT1", "T1", "T2", "FLAIR"):
            vol, sp = load_ras(s["paths"][seq])
            f.append(enc(normalise(crop(resample(vol, sp, 1), centre), rng)))
        feats.append(torch.stack(f))
    return {"feats": torch.stack(feats), "time": torch.tensor([s["time"] for s in scans], dtype=torch.float32)}


# the segmentation file of a scan is never opened: its presence only selects the scans that have a label
def lumiere_scans(root, pid):
    scans = []
    for wf in sorted(w for w in os.listdir(os.path.join(root, pid)) if "week" in w):
        d = os.path.join(root, pid, wf, "HD-GLIO-AUTO-segmentation", "registered")
        paths = {k: os.path.join(d, v) for k, v in LUMIERE_SEQ.items()}
        if not (os.path.exists(os.path.join(d, "segmentation.nii.gz")) and all(os.path.exists(p) for p in paths.values())):
            continue
        a = re.match(r"week-(\d+)(?:-(\d+))?$", wf)

        # folders like week-000-2 are further scans of the same week; +0.01 weeks per index keeps their order
        week = float(a.group(1)) + (float(a.group(2)) / 100.0 if a.group(2) else 0.0) if a else 0.0
        scans.append({"time": week, "paths": paths})
    return sorted(scans, key=lambda s: s["time"])


def mu_scans(root, pid, days):
    scans = []
    for tp in glob.glob(os.path.join(root, pid, "Timepoint_*")):
        n = int(re.search(r"_(\d+)$", tp).group(1))
        base = f"{pid}_Timepoint_{n}"
        paths = {k: os.path.join(tp, f"{base}_brain_{v}.nii.gz") for k, v in MU_SEQ.items()}
        if not (os.path.exists(os.path.join(tp, f"{base}_tumorMask.nii.gz")) and all(os.path.exists(p) for p in paths.values())):
            continue
        scans.append({"n": n, "day": days.get((pid, n)), "paths": paths})
    scans.sort(key=lambda s: s["n"])
    known = [s["day"] for s in scans if s["day"] is not None]
    for s in scans:
        s["time"] = (s["day"] - min(known)) / 7.0 if known and s["day"] is not None else (s["n"] - scans[0]["n"]) * MU_FALLBACK_WEEKS
    t0 = min(s["time"] for s in scans) if scans else 0.0
    for s in scans:
        s["time"] -= t0
    return sorted(scans, key=lambda s: s["time"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cohort", choices=["lumiere", "mu"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", choices=["brainiac", "brainiac_mean", "resnet18", "medicalnet"], default="brainiac",
                    help="brainiac = GLiTR; brainiac_mean = mean of all patch vectors; resnet18, medicalnet = encoder ablation")
    ap.add_argument("--brainiac", help="BrainIAC.ckpt from the authors (github.com/AIM-KannLab/BrainIAC)")
    ap.add_argument("--days", help="MU: CSV with Patient_ID, Timepoint, DaysFromDx")
    ap.add_argument("--patients", nargs="*")
    a = ap.parse_args()
    if a.encoder.startswith("brainiac") and not a.brainiac:
        ap.error(f"--encoder {a.encoder} needs --brainiac")
    if a.cohort == "mu" and not a.days:
        ap.error("mu needs --days")
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = load_encoder(a.encoder, dev, a.brainiac)
    days = {}
    if a.days:
        days = {(r["Patient_ID"], int(r["Timepoint"])): float(r["DaysFromDx"]) for r in csv.DictReader(open(a.days))}
    prefix = "Patient-" if a.cohort == "lumiere" else "PatientID_"
    pids = a.patients or sorted(p for p in os.listdir(a.root) if p.startswith(prefix))
    for i, pid in enumerate(pids, 1):
        dst = os.path.join(a.out, f"{pid}.pt")
        if os.path.exists(dst):
            continue
        scans = lumiere_scans(a.root, pid) if a.cohort == "lumiere" else mu_scans(a.root, pid, days)
        if not scans:
            print(f"skip {pid}: no complete scans")
            continue
        torch.save(encode_patient(scans, enc, np.random.RandomState(zlib.crc32(pid.encode()))), dst)
        print(f"[{i}/{len(pids)}] {pid}: {len(scans)} scans", flush=True)


if __name__ == "__main__":
    main()
