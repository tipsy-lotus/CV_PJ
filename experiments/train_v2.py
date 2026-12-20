"""ABC1: AB with C8 scale consistency, selected by the v2 VAL100 protocol."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
import yaml

from datasets.data import SyntheWorld, read_pairs
from experiments.provenance import provenance
from experiments.real_validation import RealValidation
from experiments.runtime import (amp_enabled, device_for, evaluate, make_loader, read_config,
                                 replace_json, save_checkpoint, seed_everything)
from experiments.selection import VERSION, SYNTHETIC_SHA, scores, summarize
from experiments.train import learning_rate, train_epoch, write_history
from models.unet import build_model


def run(cfg, root, val100, out, device, resume=False, stop_after=None):
    training = cfg["training"]
    seed = cfg["experiment"]["seed"]
    epochs = training["epochs"]
    size = cfg["data"]["size"]
    if "scale_consistency" not in cfg:
        raise ValueError("Use configs/ABC1.yaml or configs/AB_control.yaml")
    if training.get("checkpoint_epochs") != list(range(5, 41, 5)):
        raise ValueError("Expected five-epoch snapshots from 5 through 40")
    if not 0 <= training["warmup_epochs"] <= epochs or size % 32 or size < 64:
        raise ValueError("Invalid warmup schedule or input size")
    if epochs != 40 or (stop_after is not None and not 1 <= stop_after <= epochs):
        raise ValueError("Use the 40-epoch schedule, optionally pausing at epochs 1–40")
    if sha256((root / "pairs.csv").read_bytes()).hexdigest() != SYNTHETIC_SHA:
        raise ValueError("Expected the frozen SyntheWorld split")
    pairs = read_pairs(root)
    cfg["data"].update(root=str(root), manifest_sha256=SYNTHETIC_SHA,
                       train_count=len(pairs["train"]), val_count=len(pairs["validation"]))
    cfg["evaluation"]["protocol"] = VERSION
    seed_everything(seed)
    train = SyntheWorld(pairs["train"], size, crop_min_scale=cfg["data"]["crop_min_scale"],
                        color_jitter=cfg["modules"]["color_jitter"])
    val = make_loader(SyntheWorld(pairs["validation"], size), cfg, device)
    real = RealValidation(val100, cfg)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                            weight_decay=training["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled(cfg, device))
    from experiments.ema import EMA
    ema = EMA(model, opt, cfg["ema"]["decay"]) if "ema" in cfg else None
    eval_model = ema.net if ema else model
    last = out / "last_checkpoint.pth"
    winner = out / "best_val100.pth"
    history = []
    if resume:
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["config"] != cfg or saved["amp"] != scaler.is_enabled():
            raise ValueError("Resume requires the same configuration, data and AMP mode")
        history = saved["history"]
        if not 1 <= saved["epoch"] <= epochs:
            raise ValueError("Invalid saved epoch")
        selected = summarize(history, saved["epoch"])["selected"]
        eval_model.load_state_dict(saved["model"])
        if ema:
            model.load_state_dict(saved["online_model"])
            ema.steps = saved["ema_steps"]
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        if selected["epoch"] == saved["epoch"]:
            save_checkpoint(winner, {k: saved[k] for k in ("model", "config", "epoch", "S1")})
        del saved
        verify(winner, cfg, selected)
        write_history(out, history)
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "epoch_checkpoints").mkdir()
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    replace_json(out / ("resume_environment.json" if resume else "environment.json"), provenance())
    for epoch in range(len(history) + 1, epochs + 1):
        started = perf_counter()
        seed_everything(seed + epoch)
        loader = make_loader(train, cfg, device, train_seed=seed + epoch)
        rate = learning_rate(epoch, training)
        for group in opt.param_groups:
            group["lr"] = rate
        row = {"epoch": epoch, "lr": rate}
        row["train_loss"] = train_epoch(model, loader, opt, scaler, cfg, device, epoch, diagnostics=row)
        syn = evaluate(eval_model, val, cfg, device, with_loss=True)
        row.update(val_loss=syn["loss"], mean_dice=syn["mean_dice"], miou=syn["miou"],
                   pixel_accuracy=syn["pixel_accuracy"], boundary_f1=syn["boundary_f1"])
        for metric in ("dice", "iou"):
            row.update({metric + "_" + k: v for k, v in syn["class_" + metric].items()})
        row.update(real.evaluate(eval_model, cfg, device))
        if ema:
            row["ema_steps"] = ema.steps
            row["online_val100_dice3"] = real.evaluate(model, cfg, device)["val100_dice3"]
        row.update(scores(row))
        row["seconds"] = perf_counter() - started
        history.append(row)
        current = summarize(history, epoch)
        snapshot = dict(model=eval_model.state_dict(), config=cfg, epoch=epoch, S1=row["S1"])
        if epoch in training.get("checkpoint_epochs", []):
            save_checkpoint(out / "epoch_checkpoints" / f"epoch_{epoch:03d}.pth", snapshot)
        extra = dict(online_model=model.state_dict(), ema_steps=ema.steps) if ema else {}
        save_checkpoint(last, dict(**snapshot, **extra, amp=scaler.is_enabled(), history=history,
                                    optimizer=opt.state_dict(), scaler=scaler.state_dict()))
        if current["selected"]["epoch"] == epoch:
            save_checkpoint(winner, snapshot)
        write_history(out, history)
        print(f"epoch={epoch} S1={row['S1']:.6f} S2={row['S2']:.6f} S3={row['S3']:.6f} "
              f"best_S1_epoch={current['selected']['epoch']}", flush=True)
        if epoch == stop_after and epoch < epochs:
            return
    result = summarize(history)
    selected = result["selected"]
    # Check the saved winner itself, even when the best epoch was much earlier.
    model.load_state_dict(verify(winner, cfg, selected))
    replay = real.evaluate(model, cfg, device)["val100_dice3"]
    if not abs(replay - selected["S1"]) < 1e-4:
        raise ValueError("Saved S1 winner failed VAL100 replay")
    result.update(best_epoch=selected["epoch"], val100_best=history[selected["epoch"] - 1],
                  checkpoint=winner.name, sha256=sha256(winner.read_bytes()).hexdigest(),
                  seed=seed, replay_S1=replay,
                  synthetic_best=max(history, key=lambda r: r["mean_dice"]))
    replace_json(out / "final_results.json", result)


def verify(path, cfg, selected):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["config"] != cfg or saved["epoch"] != selected["epoch"]
            or saved["S1"] != selected["S1"]):
        raise ValueError("The VAL100 checkpoint does not match the primary selection")
    return saved["model"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--val100", "--val100-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int)
    args = parser.parse_args()
    cfg = read_config(args.config)
    out = args.output or Path("outputs") / cfg["experiment"]["name"]
    run(cfg, args.data_root, args.val100, out, device_for(args.device), args.resume, args.stop_after_epoch)


if __name__ == "__main__":
    main()
