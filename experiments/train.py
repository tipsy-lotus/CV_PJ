import argparse
import csv
import hashlib
import logging
import math
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

import torch
import yaml
from tqdm import tqdm

from constants import CLASSES, IGNORE_INDEX
from datasets.data import SyntheWorld, choose_pairs, read_pairs
from datasets.manifest import read_cluster_ids, read_validation_pairs
from datasets.fourier import fourier_style_mix
from losses.segmentation import segmentation_loss
from models import build_model
from experiments.scale_consistency import ScaleConsistency, enabled as use_scale
from experiments.runtime import (
    amp_enabled, device_for, evaluate, make_loader, read_config, replace_json,
    save_checkpoint, seed_everything,
)


def train_epoch(model, loader, optimizer, scaler, config, device, epoch, mixer=None, *, diagnostics=None):
    model.train()
    total_loss = torch.zeros((), device=device)
    scale = ScaleConsistency(config, epoch) if use_scale(config) else None
    kl_total = torch.zeros_like(total_loss) if scale else None
    total_shape = torch.zeros_like(total_loss) if "shape" in config else None
    count = 0
    for images, targets, *cluster_batch in tqdm(loader, desc=f"train {epoch}", leave=False):
        if not (targets != IGNORE_INDEX).any():
            continue
        images = images.to(device, non_blocking=True)
        if config["modules"]["fourier_style_mix"]:
            images = fourier_style_mix(images, **config["fourier"])
        targets = targets.to(device, non_blocking=True)
        cluster_batch = [ids.to(device, non_blocking=True) for ids in cluster_batch]
        optimizer.zero_grad(set_to_none=True)
        if mixer is not None:
            from models.fosmix import fosmix_losses
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                loss, consistency = fosmix_losses(model, mixer, images, targets, config)
            # Consistency trains the segmentation network, never the mask generator.
            if config["fosmix"]["consistency"]:
                scaler.scale(consistency).backward(inputs=list(model.parameters()), retain_graph=True)
            loss = loss + consistency.detach()
        else:
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                output = model(images, *cluster_batch)
            loss_options = config["loss"]
            if isinstance(output, dict):
                loss = segmentation_loss(output["logits"], targets, loss_options)
                if "shape" in output:
                    from losses.shape import shape_loss
                    options = config["shape"]
                    auxiliary = shape_loss(output["shape"], targets, options["radius"])
                    total_shape += auxiliary.detach() * len(images)
                    loss += options["weight"] * auxiliary
                else:
                    from losses.boundary import boundary_loss
                    loss += loss_options["boundary_weight"] * boundary_loss(output["boundary"], targets)
            elif isinstance(output, tuple):
                logits, aux = output
                loss = segmentation_loss(logits, targets, loss_options)
                loss += loss_options["aux_weight"] * segmentation_loss(aux, targets, loss_options)
            else:
                loss = segmentation_loss(output, targets, loss_options)
        scaler.scale(loss).backward()
        if scale:
            # Both views share the same color jitter and Fourier donor. Only the
            # native view supervises the boundary head and updates BN statistics.
            teacher = output["logits"].detach()
            del output
            kl = scale.loss(model, images, targets, teacher, scaler.is_enabled())
            if kl is not None:
                scaler.scale(kl).backward()
                kl_total += kl.detach() * len(images)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach() * len(images)
        count += len(images)
    if not count:
        raise ValueError("Training epoch contains no labeled pixels")
    if scale:
        total_loss += kl_total
        if diagnostics is not None:
            diagnostics.update(auxiliary_batches=scale.batches, scale_weight=scale.weight,
                               train_weighted_scale_kl=kl_total.item() / count)
    if total_shape is not None and diagnostics is not None:
        diagnostics["train_shape_loss"] = total_shape.item() / count
    return total_loss.item() / count


def learning_rate(epoch, training):
    warmup = training["warmup_epochs"]
    peak = training["learning_rate"]
    if epoch <= warmup:
        return peak * epoch / warmup
    progress = (epoch - warmup - 1) / max(1, training["epochs"] - warmup - 1)
    # A nonzero floor keeps the last epoch trainable.
    return peak * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)


def save_val100_best(path, state, row):
    score = row["val100_present_mean_dice"]
    save_checkpoint(path, {
        "model": state["model"], "config": state["config"], "epoch": row["epoch"],
        "val100_present_mean_dice": score,
    })
    logging.info("Saved %s at epoch %d (VAL100 present_mean_dice=%.6f)", path, row["epoch"], score)


def restore_val100_best(output, history, local_epoch, previous_epoch):
    """For older runs, only select epochs whose weights are still available."""
    destination = output / "best_val100_checkpoint.pth"
    paths = {local_epoch: output / "best_checkpoint.pth",
             history[-1]["epoch"]: output / "last_checkpoint.pth"}
    if previous_epoch and previous_epoch != history[-1]["epoch"] and destination.is_file():
        paths[previous_epoch] = destination
    ranked = sorted((r for r in history if "val100_present_mean_dice" in r),
                    key=lambda r: r["val100_present_mean_dice"], reverse=True)
    for row in ranked:
        epoch = row["epoch"]
        path = paths.get(epoch, output / f"checkpoint_epoch_{epoch:03d}.pth")
        if not path.is_file():
            continue
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["epoch"] != epoch:
            raise ValueError(f"Unexpected epoch in {path}")
        if path != destination:
            save_val100_best(destination, state, row)
        if epoch != ranked[0]["epoch"]:
            logging.warning("VAL100 peak epoch %d unavailable; using retained epoch %d",
                            ranked[0]["epoch"], epoch)
        return row
    return None


def write_history(output, history):
    temporary = output / "metrics.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        # A resumed run may have started before VAL100 was available.
        fields = dict.fromkeys(key for row in history for key in row)
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(output / "metrics.csv")


def main():
    parser = argparse.ArgumentParser(description="Train a four-class SyntheWorld baseline.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--val100-root", type=Path, help="Team validation folder containing pairs.csv")
    parser.add_argument("--cluster-csv", type=Path, help="Override the MixStyle cluster assignment CSV")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume last_checkpoint.pth in the run directory")
    parser.add_argument("--stop-after-epoch", type=int, help="Save and exit at an epoch boundary without changing the schedule")
    for option in ("epochs", "warmup-epochs", "batch-size", "workers", "size", "train-limit", "val-limit"):
        parser.add_argument(f"--{option}", type=int)
    args = parser.parse_args()
    config = read_config(args.config)
    if "scale_consistency" in config:
        parser.error("Use python -m experiments.train_v2 with --val100 for ABC1 and AB_control")
    training = config["training"]
    for key in ("epochs", "warmup_epochs", "batch_size", "workers"):
        value = getattr(args, key)
        if value is not None:
            training[key] = value
    if args.size is not None:
        config["data"]["size"] = args.size
    if args.data_root is not None:
        config["data"]["root"] = str(args.data_root)
    if not 0 <= training["warmup_epochs"] <= training["epochs"] or training["epochs"] < 1:
        parser.error("Require epochs >= 1 and 0 <= warmup-epochs <= epochs")
    if training["batch_size"] < 2 or training["workers"] < 0:
        parser.error("Require batch-size >= 2 and workers >= 0")
    size = config["data"]["size"]
    if size < 64 or size % 32:
        parser.error("Size must be a multiple of 32 and at least 64")
    if not 0 < config["data"]["crop_min_scale"] <= 1:
        parser.error("Crop minimum scale must be in (0, 1]")

    seed = config["experiment"]["seed"]
    seed_everything(seed)
    device = device_for(args.device)
    root = Path(config["data"]["root"])
    splits = read_pairs(root)
    train_pairs = choose_pairs(splits["train"], args.train_limit, seed)
    val_pairs = choose_pairs(splits["validation"], args.val_limit, seed)
    if len(train_pairs) < 2:
        parser.error("At least two training samples are needed")
    config["data"].update({
        "train_count": len(train_pairs), "val_count": len(val_pairs),
        "manifest_sha256": hashlib.sha256((root / "pairs.csv").read_bytes()).hexdigest(),
    })
    clustering = config.get("mixstyle_clustering")
    cluster_ids = None
    if args.cluster_csv is not None and clustering is None:
        parser.error("--cluster-csv requires a MixStyle cluster pairing config")
    if clustering is not None:
        if args.cluster_csv is not None:
            clustering["csv"] = str(args.cluster_csv)
        cluster_ids, clustering["csv_sha256"] = read_cluster_ids(Path(clustering["csv"]), train_pairs)
        if not set(clustering["clusters"]).issubset(cluster_ids):
            parser.error("Both MixStyle clusters must be present in the selected training split")
    train_set = SyntheWorld(train_pairs, size, crop_min_scale=config["data"]["crop_min_scale"],
                            color_jitter=config["modules"]["color_jitter"], cluster_ids=cluster_ids)
    val_set = SyntheWorld(val_pairs, size)
    val_loader = make_loader(val_set, config, device)
    val100_root = args.val100_root or Path(__file__).resolve().parents[1] / "data" / "VAL100"
    val100_loader = None
    if args.val100_root is not None or val100_root.exists():
        team_pairs = read_validation_pairs(val100_root)
        val100_loader = make_loader(SyntheWorld(team_pairs, size), config, device)
    output = args.output or Path("outputs") / config["experiment"]["name"]
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    mixer = None
    if config["modules"].get("fosmix"):
        from models.fosmix import FOSMix
        mixer = FOSMix(size).to(device)
        optimizer.add_param_group({"params": mixer.parameters()})
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled(config, device))
    last = output / "last_checkpoint.pth"
    best = output / "best_checkpoint.pth"
    best_team = output / "best_val100_checkpoint.pth"
    team_row = None
    previous_team_epoch = None
    history = []
    best_mean_dice = -math.inf
    best_epoch = 0
    best_results = None
    legacy_resume = False
    if args.resume:
        checkpoint = torch.load(last, weights_only=True, map_location="cpu")
        if checkpoint["config"] != config or checkpoint["amp"] != scaler.is_enabled():
            parser.error("Resume requires the same resolved configuration and AMP mode")
        model.load_state_dict(checkpoint["model"])
        if mixer is not None:
            mixer.load_state_dict(checkpoint["fosmix"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint["history"]
        previous_team_epoch = checkpoint.get("best_val100_epoch")
        best_epoch = checkpoint["best_epoch"]
        best_results = checkpoint["best_results"]
        best_mean_dice = best_results["mean_dice"]
        legacy_resume = "best_mean_dice" not in checkpoint
        saved_epoch = checkpoint["epoch"]
        if legacy_resume and history[-1]["mean_dice"] > best_mean_dice:
            # Legacy runs retain only the mIoU-best weights and the latest weights.
            best_epoch = saved_epoch
            best_results = evaluate(model, val_loader, config, device, with_loss=True)
            best_mean_dice = best_results["mean_dice"]
        if best_epoch != saved_epoch and not best.is_file():
            parser.error("The saved best checkpoint is missing")
        if legacy_resume:
            checkpoint.pop("best_miou")
            checkpoint.update(best_epoch=best_epoch, best_mean_dice=best_mean_dice,
                              best_results=best_results)
            save_checkpoint(last, checkpoint)
        if best_epoch == saved_epoch:
            save_checkpoint(best, {key: checkpoint[key] for key in ("model", "config", "epoch")})
        del checkpoint
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(output / "train.log", encoding="utf-8"), logging.StreamHandler()],
    )
    from experiments.provenance import provenance
    if val100_loader is not None:
        logging.info("VAL100: %d samples from %s", len(team_pairs), val100_root)
    elif any("val100_mean_dice" in row for row in history):
        parser.error("This run used VAL100. Supply --val100-root to resume.")
    else:
        logging.warning("VAL100 missing at %s; local validation only", val100_root)
    replace_json(output / ("resume_environment.json" if args.resume else "environment.json"), provenance())
    params = sum(parameter.numel() for parameter in model.parameters())
    logging.info("%s | %s | %s parameters | train=%s val=%s | seed=%s",
                 config["model"]["name"], device, params, len(train_pairs), len(val_pairs), seed)
    if legacy_resume:
        logging.info("Resumed a run previously selected by mIoU. Historical mean Dice selection "
                     "uses the retained checkpoints. Starting best=%.4f at epoch %d.",
                     best_mean_dice, best_epoch)
    if history:
        team_row = restore_val100_best(output, history, best_epoch, previous_team_epoch)
        write_history(output, history)
    for epoch in range(len(history) + 1, training["epochs"] + 1):
        epoch_start = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_seed = seed + epoch
        seed_everything(epoch_seed)
        train_loader = make_loader(train_set, config, device, train_seed=epoch_seed)
        rate = learning_rate(epoch, training)
        for group in optimizer.param_groups:
            group["lr"] = rate
        diagnostics = {}
        train_loss = train_epoch(model, train_loader, optimizer, scaler, config, device, epoch, mixer,
                                 diagnostics=diagnostics)
        scores = evaluate(model, val_loader, config, device, with_loss=True)
        team = None
        if val100_loader is not None:
            team = evaluate(model, val100_loader, config, device, "VAL100", with_loss=True,
                            report_present_dice=True)
        elapsed = perf_counter() - epoch_start
        row = {
            "epoch": epoch, "lr": rate, "train_loss": train_loss, "val_loss": scores["loss"],
            "miou": scores["miou"], "mean_dice": scores["mean_dice"],
            "pixel_accuracy": scores["pixel_accuracy"], "boundary_f1": scores["boundary_f1"],
            "seconds": elapsed,
        }
        row.update(diagnostics)
        row.update({f"iou_{name}": scores["class_iou"][name] for name in CLASSES})
        row.update({f"dice_{name}": scores["class_dice"][name] for name in CLASSES})
        if team is not None:
            for key in ("loss", "miou", "mean_dice", "present_mean_dice", "pixel_accuracy", "boundary_f1"):
                row[f"val100_{key}"] = team[key]
            for metric in ("iou", "dice"):
                for name in CLASSES:
                    row[f"val100_{metric}_{name}"] = team[f"class_{metric}"][name]
            logging.info("epoch=%d VAL100 mean_dice=%.4f mIoU=%.4f present_mean_dice=%.4f",
                         epoch, team["mean_dice"], team["miou"], team["present_mean_dice"])
        for k, count in enumerate(scores.get("other_prototype_hits", [])):
            row[f"other_prototype_{k}_hits"] = count
        row["peak_cuda_mb"] = torch.cuda.max_memory_allocated(device)/1024**2 if device.type == "cuda" else 0
        history.append(row)
        team_improved = team is not None and (
            team_row is None or row["val100_present_mean_dice"] > team_row["val100_present_mean_dice"]
        )
        if team_improved:
            team_row = row
        improved = scores["mean_dice"] > best_mean_dice
        if improved:
            best_mean_dice, best_epoch, best_results = scores["mean_dice"], epoch, scores
        state = {
            "model": model.state_dict(), "config": config, "epoch": epoch, "amp": scaler.is_enabled(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": history,
            "best_epoch": best_epoch, "best_mean_dice": best_mean_dice, "best_results": best_results,
        }
        if mixer is not None:
            state["fosmix"] = mixer.state_dict()
        if team_row is not None:
            state["best_val100_epoch"] = team_row["epoch"]
            state["best_val100_present_mean_dice"] = team_row["val100_present_mean_dice"]
        save_checkpoint(last, state)
        if team_improved:
            save_val100_best(best_team, state, team_row)
        if improved:
            save_checkpoint(best, {"model": model.state_dict(), "config": config, "epoch": epoch})
        if epoch % 5 == 0:
            snapshot = output / f"checkpoint_epoch_{epoch:03d}.pth"
            save_checkpoint(snapshot, state)
            logging.info("Saved %s", snapshot)
        write_history(output, history)
        logging.info("epoch=%d train_loss=%.4f val_mean_dice=%.4f val_mIoU=%.4f time=%.1fs",
                     epoch, train_loss, scores["mean_dice"], scores["miou"], elapsed)
        if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch and epoch < training["epochs"]:
            logging.info("Stopped after saved epoch %d; use --resume with the same configuration", epoch)
            return

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parent) if shutil.which("git") else None
    replace_json(output / "final_results.json", {
        "model": config["model"], "parameters": params, "seed": seed,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "git_commit": commit.stdout.strip() if commit and commit.returncode == 0 else None,
        "selection_metric": "mean_dice", "best_mean_dice": best_mean_dice,
        "best_epoch": best_epoch, "validation": best_results,
        "best_val100_epoch": team_row["epoch"] if team_row else None,
        "best_val100_present_mean_dice": team_row["val100_present_mean_dice"] if team_row else None,
        "val100_at_local_best": {k: v for k, v in history[best_epoch - 1].items()
                                 if k.startswith("val100_")} or None,
        "total_seconds": sum(row["seconds"] for row in history),
    })
    logging.info("Best validation mean Dice %.4f at epoch %d | %s", best_mean_dice, best_epoch, output)


if __name__ == "__main__":
    main()
