"""Patient-grouped five-fold cross-validation with nested checkpoint selection."""
import argparse
import json
import os
import zlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import (Trajectories, BalancedBatches, build_folds, collate, folds_from_file, cls_of, inner_folds, inner_split,
                   load_features, load_gt, tokenize)
from .evaluate import CLASSES, auroc_csv, macro_hm, per_class_f1, score_csv
from .model import FocalLoss, Model, bert_path, class_probs, decode

EVAL_EVERY = 5
LR_GRID = [3e-5, 1e-4, 3e-4]
LR_ONLY = {"weight_decay": 0.01, "dropout": 0.30, "focal_gamma": 2.0}


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def to(batch, dev):
    return {k: v.to(dev) for k, v in batch.items()}


def forward(model, b):
    return model(b["feats"], b["time"], b["tmask"], b["comp"], b["q_ids"], b["q_mask"])


@torch.no_grad()
def predict(model, ds, dev, return_probs=False):
    model.eval()
    pred, truth, probs = [], [], []
    for b in DataLoader(ds, batch_size=32, collate_fn=collate):
        b = to(b, dev)
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            bl, tl = forward(model, b)
        pred += decode(bl, tl).cpu().tolist()
        truth += b["cls"].cpu().tolist()
        probs += class_probs(bl, tl).cpu().tolist()
    return (np.array(pred), np.array(truth), np.array(probs)) if return_probs else (np.array(pred), np.array(truth))


def score(truth, pred):
    return macro_hm(per_class_f1(truth, pred, [0, 1, 2, 3]))


def fit(args, hp, train_ds, val_ds, dev, seed, report=None):
    set_seed(seed)
    model = Model(hp["dropout"], feat=args.feat).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=hp["lr"], weight_decay=hp["weight_decay"])
    # halves the learning rate after 11 steps (55 epochs) without a better HM-F1; early stopping (25 epochs) normally ends training first
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    focal = FocalLoss(hp["focal_gamma"])
    loader = DataLoader(train_ds, batch_sampler=BalancedBatches(train_ds.by_class, seed), collate_fn=collate)
    best, best_macro, best_state, stale = -1.0, -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for b in loader:
            b = to(b, dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                bl, tl = forward(model, b)
                change = b["binary"] == 1
                loss = focal(bl, b["binary"]) + (focal(tl[change], b["tri"][change]) if change.any() else 0.0)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        if epoch % args.eval_every:
            continue
        pred, truth = predict(model, val_ds, dev)
        macro, hm = score(truth, pred)
        if epoch % EVAL_EVERY == 0:
            sched.step(hm)
        if report is not None and report(hm, epoch):
            break
        if (hm, macro) > (best, best_macro):   # HM-F1 first, macro-F1 on a tie
            best, best_macro, stale = hm, macro, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += args.eval_every
            if stale >= args.patience:
                break
    return best_state, best, best_macro


def tune(args, train_p, feats, gt, tok, dev, seed):
    import optuna
    splits = [(mk(args, feats, gt, a, tok), mk(args, feats, gt, b, tok)) for a, b in inner_folds(train_p, args.tune_inner_folds, seed)]

    def objective(trial):
        hp = {"lr": trial.suggest_float("lr", 1e-5, 5e-4, log=True),
              "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
              "dropout": trial.suggest_float("dropout", 0.1, 0.5),
              "focal_gamma": trial.suggest_float("focal_gamma", 1.0, 5.0)}
        scores = []
        for i, (tr, va) in enumerate(splits):
            pruned = []

            def report(hm, epoch):
                trial.report(hm, epoch)
                pruned.append(trial.should_prune())
                return pruned[-1]
            _, best, _ = fit(args, hp, tr, va, dev, seed, report if i == 0 else None)
            if pruned and pruned[-1]:
                raise optuna.TrialPruned()
            scores.append(best)
        return float(np.mean(scores))
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=8))
    study.optimize(objective, n_trials=args.tune_trials)
    return study.best_params


def tune_lr(args, train_p, feats, gt, tok, dev, seed):
    tr_p, va_p = inner_split(train_p, args.inner_frac, seed)
    tr, va = mk(args, feats, gt, tr_p, tok), mk(args, feats, gt, va_p, tok)
    grid, scores = list(LR_GRID), {}
    for step in range(3):
        for lr in grid:
            if lr not in scores:
                _, hm, macro = fit(args, {"lr": lr, **LR_ONLY}, tr, va, dev, seed)
                scores[lr] = (hm, macro, lr == LR_GRID[1])
        best = max(grid, key=scores.get)
        if step == 2 or best not in (grid[0], grid[-1]):
            return {"lr": best, **LR_ONLY}
        grid = [float(f"{best / 3:.3g}")] + grid if best == grid[0] else grid + [float(f"{best * 3:.3g}")]


def fold_hp(args, base, k, train_p, feats, gt, tok, dev, seed):
    tuned = json.load(open(args.hp_file)).get(args.cohort, {}).get(f"fold{k}") if args.hp_file else None
    if tuned:
        return {**base, **tuned}
    if args.tune_trials:
        best = tune(args, train_p, feats, gt, tok, dev, seed)
        json.dump(best, open(os.path.join(args.out, f"s{args.seed}", f"hp_fold{k}.json"), "w"), indent=1)
        return {**base, **best}
    if args.tune_lr:
        best = tune_lr(args, train_p, feats, gt, tok, dev, seed)
        json.dump(best, open(os.path.join(args.out, f"s{args.seed}", f"hp_fold{k}.json"), "w"), indent=1)
        return best
    if base:
        return base
    raise SystemExit(f"no hyperparameters for fold {k}: pass --hp, --hp-file with --cohort, --tune-trials or --tune-lr")


def check_run_dir(args, out):
    """Finished folds are reused, so a run folder must only ever hold one setting."""
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "only_fold", "save_models", "gt", "folds_file", "hp", "hp_file", "feat")}
    cfg["gt"] = zlib.crc32(open(args.gt, "rb").read())
    cfg["folds_file"] = zlib.crc32(open(args.folds_file, "rb").read()) if args.folds_file else None
    cfg["hp"] = json.load(open(args.hp_file)).get(args.cohort) if args.hp_file else json.load(open(args.hp)) if args.hp else None
    path = os.path.join(out, "settings.json")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}"
        json.dump(cfg, open(tmp, "w"), indent=1)
        os.replace(tmp, path)
        return
    old = json.load(open(path))
    changed = sorted(k for k in cfg if cfg[k] != old.get(k))
    if changed:
        raise SystemExit(f"{out} holds a run with other settings ({', '.join(changed)}): use another output folder or run name")


def mk(args, feats, gt, patients, tok):
    return Trajectories(feats, gt, patients, tok, args.ablation)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cv-seed", type=int, default=42)
    ap.add_argument("--folds-file", help="CSV (Patient_ID, fold) with explicit outer folds, e.g. configs/folds_lumiere.csv")
    ap.add_argument("--inner-frac", type=float, default=0.2)
    ap.add_argument("--hp", help="json with lr, weight_decay, dropout, focal_gamma")
    ap.add_argument("--tune-trials", type=int, default=0, help="Optuna trials per outer fold, on inner cross-validation")
    ap.add_argument("--tune-lr", action="store_true",
                    help="per outer fold, choose only the learning rate from a small grid (other settings fixed, see LR_ONLY)")
    ap.add_argument("--tune-inner-folds", type=int, default=3, help="inner cross-validation folds per tuning trial")
    ap.add_argument("--only-fold", type=int, help="run a single outer fold (parallel tuning); pooled scores are skipped")
    ap.add_argument("--hp-file", help="tuned hyperparameters per cohort and outer fold, e.g. configs/hp.json")
    ap.add_argument("--cohort", choices=["lumiere", "mu"], help="key in --hp-file")
    ap.add_argument("--ablation", choices=["none", "no_images", "no_order"], default="none",
                    help="input ablation: zero every image feature, or shuffle the scans of a series and zero the times")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25, help="epochs without a better validation score before stopping")
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY, help="score the validation patients every this many epochs (1 = every epoch)")
    ap.add_argument("--save-models", action="store_true", help="save the trained layers of each fold as <out>/s<seed>/fold<k>.pt (9 MB each)")
    ap.add_argument("--models", help="folder with saved fold<k>.pt files: score their test folds, no training")
    args = ap.parse_args()
    if args.hp_file and not args.cohort:
        ap.error("--hp-file needs --cohort")
    if not 1 <= args.eval_every <= args.epochs:
        ap.error("--eval-every must be between 1 and --epochs")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(args.out, f"s{args.seed}")
    os.makedirs(out, exist_ok=True)
    check_run_dir(args, out)
    gt = load_gt(args.gt)
    patients = sorted(p[:-3] for p in os.listdir(args.features) if p.endswith(".pt") and p[:-3] in gt)
    feats = load_features(args.features, patients)
    args.feat = feats[patients[0]]["feats"].shape[-1]
    from transformers import AutoTokenizer
    tok = tokenize(AutoTokenizer.from_pretrained(bert_path()))
    base_hp = json.load(open(args.hp)) if args.hp else {}

    frames = []
    folds = folds_from_file(args.folds_file, patients) if args.folds_file else build_folds(gt, patients, args.folds, args.cv_seed)
    if args.folds_file:
        missing = sorted(set(pd.read_csv(args.folds_file).Patient_ID) - set(patients))
        if missing:
            print(f"warning: {len(missing)} patients of {args.folds_file} have no features or labels: {' '.join(missing)}", flush=True)
    for k, (train_p, test_p) in enumerate(folds, 1):
        if args.only_fold and k != args.only_fold:
            continue
        csv = os.path.join(out, f"fold{k}.csv")
        if not os.path.exists(csv):
            seed = args.seed + k
            test = mk(args, feats, gt, test_p, tok)
            if args.models:
                saved = torch.load(os.path.join(args.models, f"fold{k}.pt"), map_location="cpu", weights_only=True)
                hp, state, best = saved["hp"], saved["state"], saved["selection_hm_f1"]
            else:
                hp = fold_hp(args, base_hp, k, train_p, feats, gt, tok, dev, seed)
                tr_p, va_p = inner_split(train_p, args.inner_frac, seed)
                state, best, _ = fit(args, hp, mk(args, feats, gt, tr_p, tok), mk(args, feats, gt, va_p, tok), dev, seed)
                state = {n: v for n, v in state.items() if not n.startswith("bert.")}   # BioBERT is frozen
                if args.save_models:
                    torch.save({"hp": hp, "state": state, "selection_hm_f1": best}, os.path.join(out, f"fold{k}.pt"))
            model = Model(hp["dropout"], feat=args.feat).to(dev)
            missing, unexpected = model.load_state_dict(state, strict=False)
            assert not unexpected and all(n.startswith("bert.") for n in missing), (missing, unexpected)
            pred, truth, prob = predict(model, test, dev, return_probs=True)
            rows = [(p, c, q, CLASSES[cls_of(d)], CLASSES[y], *np.round(pr, 6)) for (p, c, q, d), y, pr in zip(test.s, pred, prob)]
            pd.DataFrame(rows, columns=["Patient_ID", "Component", "Question_ID", "GT_Label", "Pred_Label",
                                        *[f"P_{c}" for c in CLASSES]]).to_csv(csv, index=False)
            print(f"fold {k}: selection HM-F1 {best:.3f} | outer macro-F1 {score(truth, pred)[0]:.3f} | hp {hp}", flush=True)
        frames.append(pd.read_csv(csv))
    if args.only_fold:
        return
    oof = pd.concat(frames).sort_values(["Patient_ID", "Component", "Question_ID"])
    oof.to_csv(os.path.join(out, "oof.csv"), index=False)
    macro, hm, f, n = score_csv(os.path.join(out, "oof.csv"))
    print(f"pooled out-of-fold ({n} samples): macro-F1 {macro:.4f} HM-F1 {hm:.4f} | " + " ".join(f"{c} {v:.3f}" for c, v in zip(CLASSES, f)))
    au = auroc_csv(os.path.join(out, "oof.csv"))
    if au:
        print(f"  macro AUROC (one-vs-rest) {au[0]:.4f} | " + " ".join(f"{c} {v:.3f}" for c, v in zip(CLASSES, au[1])))


if __name__ == "__main__":
    main()
