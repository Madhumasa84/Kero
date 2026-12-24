"""Generate synthetic Placido data and train the compact ring segmenter.

Run with the optional training environment (PyTorch, CPU is sufficient)::

    python scripts/train_ring_segmentation.py generate OUT/dataset \
        --train 2400 --validation 300
    python scripts/train_ring_segmentation.py train OUT/dataset OUT/run --epochs 30
    python scripts/train_ring_segmentation.py export OUT/run/best.pt OUT/model.onnx

v2.1 options (defaults reproduce v2.0): ``generate --realism 2`` adds eyebrow
hair fields, lower lashes and strong JPEG blocking; ``train --init CKPT``
fine-tunes existing weights; ``--extra-augment`` adds random JPEG re-encoding
and motion blur; ``--loss bce_dice_cldice`` adds a centreline-Dice term.

Only synthetic scenes are used. No real photograph, pseudo-label or
evaluation output is read by this script. Seeds of the training, validation
and test splits are disjoint, and the "swirl" deformation family appears
only in the test split. Outputs belong under the Git-ignored ``artifacts/``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from corneal_screening.ring_extraction.ridge import normalised_input
from corneal_screening.ring_extraction.synthetic import (
    generate_scene,
    scene_ground_truth_json,
    split_seed,
)

CROP = 192
MARGIN = 24


def _scene_size(seed: int) -> tuple[int, int]:
    rng = np.random.default_rng(seed + 7_777_777)
    return int(rng.integers(256, 513)), int(rng.integers(256, 513))


def _write_scene(task: tuple[str, int, str, int]) -> str:
    split, index, out, realism = task
    seed = split_seed(split, index)
    scene = generate_scene(seed, split, _scene_size(seed), realism=realism)
    gray = cv2.cvtColor(scene.image_bgr, cv2.COLOR_BGR2GRAY)
    path = Path(out) / split / f"{index:06d}.npz"
    np.savez_compressed(
        path,
        gray=gray,
        heat=np.round(scene.centreline_heatmap * 255).astype(np.uint8),
        pattern=scene.pattern_mask,
    )
    if index < 20:
        cv2.imwrite(str(path.with_suffix(".jpg")), scene.image_bgr)
        path.with_suffix(".json").write_text(json.dumps(scene_ground_truth_json(scene)))
    return path.name


def generate(args: argparse.Namespace) -> None:
    out = Path(args.output)
    tasks = []
    for split, count in (("train", args.train), ("validation", args.validation)):
        (out / split).mkdir(parents=True, exist_ok=True)
        tasks += [(split, index, str(out), args.realism) for index in range(count)]
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(_write_scene, tasks, chunksize=8), 1):
            if done % 500 == 0:
                print(
                    f"{done}/{len(tasks)} scenes ({time.time() - start:.0f}s)",
                    flush=True,
                )
    (out / "dataset.json").write_text(
        json.dumps(
            {
                "generator": "corneal_screening.ring_extraction.synthetic",
                "train": args.train,
                "validation": args.validation,
                "seed_blocks": {"train": 0, "validation": 10_000_000},
                "realism": args.realism,
                "note": "Synthetic engineering simulations only.",
            },
            indent=2,
        )
    )
    print(f"{len(tasks)} scenes -> {out}")


# --------------------------------------------------------------------------
# training (torch is imported lazily so ``generate`` needs only the runtime)


def _augment_gray(
    gray: np.ndarray, rng: random.Random, extra: bool = False
) -> np.ndarray:
    image = gray.astype(np.float32)
    image = image * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40)
    image = 255.0 * np.power(np.clip(image, 0, 255) / 255.0, rng.uniform(0.7, 1.4))
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:
        image = image + np.random.default_rng(rng.randrange(1 << 30)).normal(
            0, rng.uniform(1, 6), image.shape
        )
    image = np.clip(image, 0, 255).astype(np.uint8)
    if extra:
        if rng.random() < 0.25:
            length = rng.randint(2, 7)
            kernel = np.zeros((length, length), np.float32)
            kernel[length // 2, :] = 1.0 / length
            rotation = cv2.getRotationMatrix2D(
                ((length - 1) / 2, (length - 1) / 2), rng.uniform(0, 180), 1
            )
            kernel = cv2.warpAffine(kernel, rotation, (length, length))
            image = cv2.filter2D(image, -1, kernel / max(kernel.sum(), 1e-6))
        if rng.random() < 0.4:
            # JPEG blocks shift ring segments; the crop origin varies the grid.
            ok, encoded = cv2.imencode(
                ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(15, 70)]
            )
            if ok:
                image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return image


def _sample(path: Path, rng: random.Random, augment: bool, extra: bool = False):
    data = np.load(path)
    gray, heat, pattern = data["gray"], data["heat"], data["pattern"]
    height, width = gray.shape
    size = CROP + 2 * MARGIN
    pad_y, pad_x = max(0, size - height), max(0, size - width)
    if pad_y or pad_x:
        gray = cv2.copyMakeBorder(gray, 0, pad_y, 0, pad_x, cv2.BORDER_REFLECT)
        heat = cv2.copyMakeBorder(heat, 0, pad_y, 0, pad_x, cv2.BORDER_CONSTANT)
        pattern = cv2.copyMakeBorder(pattern, 0, pad_y, 0, pad_x, cv2.BORDER_CONSTANT)
        height, width = gray.shape
    # Bias half of the crops towards the ring pattern so positives are common.
    ys, xs = np.nonzero(heat > 128)
    if len(ys) and rng.random() < 0.6:
        pick = rng.randrange(len(ys))
        cy, cx = ys[pick], xs[pick]
        top = int(np.clip(cy - size // 2 + rng.randint(-60, 60), 0, height - size))
        left = int(np.clip(cx - size // 2 + rng.randint(-60, 60), 0, width - size))
    else:
        top, left = rng.randint(0, height - size), rng.randint(0, width - size)
    window = (slice(top, top + size), slice(left, left + size))
    gray, heat, pattern = gray[window], heat[window], pattern[window]
    if augment:
        gray = _augment_gray(gray, rng, extra)
        turns = rng.randrange(4)
        flip = rng.random() < 0.5
        gray, heat, pattern = (np.rot90(a, turns).copy() for a in (gray, heat, pattern))
        if flip:
            gray, heat, pattern = (a[:, ::-1].copy() for a in (gray, heat, pattern))
    inputs = normalised_input(gray)[:, MARGIN:-MARGIN, MARGIN:-MARGIN]
    target = np.stack(
        [
            heat[MARGIN:-MARGIN, MARGIN:-MARGIN].astype(np.float32) / 255.0,
            pattern[MARGIN:-MARGIN, MARGIN:-MARGIN].astype(np.float32),
        ]
    )
    return inputs, target


def _centreline_f1(probability: np.ndarray, target: np.ndarray, tolerance: int = 2):
    """Pixel F1 of thresholded peaks vs the target centreline with tolerance."""

    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    true_positive = predicted = actual = matched = 0
    for prob, heat in zip(probability, target, strict=True):
        local_max = cv2.dilate(prob, np.ones((3, 3), np.uint8))
        pred = ((prob >= 0.5) & (prob >= local_max - 1e-6)).astype(np.uint8)
        gt = (heat >= 0.6).astype(np.uint8)
        predicted += int(pred.sum())
        actual += int(gt.sum())
        true_positive += int((pred & cv2.dilate(gt, kernel)).sum())
        matched += int((gt & cv2.dilate(pred, kernel)).sum())
    precision = true_positive / predicted if predicted else 0.0
    recall = matched / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def train(args: argparse.Namespace) -> None:
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Dataset

    from corneal_screening.ring_extraction.network import (
        CompactRingUNet,
        parameter_count,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    root = Path(args.dataset)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    class Scenes(Dataset):
        def __init__(self, split: str, augment: bool, repeats: int = 1):
            self.files = sorted((root / split).glob("*.npz")) * repeats
            self.augment = augment

        def __len__(self):
            return len(self.files)

        def __getitem__(self, index):
            # Deterministic per (epoch-independent) index for validation.
            seed = index if not self.augment else random.randrange(1 << 30)
            inputs, target = _sample(
                self.files[index],
                random.Random(seed),
                self.augment,
                self.augment and args.extra_augment,
            )
            return torch.from_numpy(inputs), torch.from_numpy(target)

    def worker_init(worker_id):
        base = torch.initial_seed() % (1 << 30)
        random.seed(base + worker_id)
        np.random.seed((base + worker_id) % (1 << 31))

    train_loader = DataLoader(
        Scenes("train", True),
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        worker_init_fn=worker_init,
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        Scenes("validation", False, repeats=2),
        batch_size=args.batch,
        num_workers=args.workers,
    )
    model = CompactRingUNet()
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr, total_steps=total_steps, pct_start=0.1
    )

    def loss_fn(logits, target):
        heat_logit, region_logit = logits[:, 0], logits[:, 1]
        heat, region = target[:, 0], target[:, 1]
        # Thin centrelines are a few percent of pixels: up-weight positives.
        weight = 1.0 + 9.0 * heat
        bce = F.binary_cross_entropy_with_logits(heat_logit, heat, weight=weight)
        prob = torch.sigmoid(heat_logit)
        dice = 1 - (2 * (prob * heat).sum((1, 2)) + 1) / (
            prob.sum((1, 2)) + heat.sum((1, 2)) + 1
        )
        region_bce = F.binary_cross_entropy_with_logits(region_logit, region)
        loss = bce + dice.mean() + 0.3 * region_bce
        if args.loss == "bce_dice_cldice":
            loss = loss + 0.5 * _soft_cldice(prob, (heat >= 0.5).float())
        return loss

    def _soft_skeleton(x, iterations=3):
        # Soft morphological skeleton (Shit et al., clDice, CVPR 2021).
        def erode(t):
            return -F.max_pool2d(-t, 3, 1, 1)

        def dilate(t):
            return F.max_pool2d(t, 3, 1, 1)

        x = x[:, None]
        skeleton = F.relu(x - dilate(erode(x)))
        for _ in range(iterations):
            x = erode(x)
            delta = F.relu(x - dilate(erode(x)))
            skeleton = skeleton + F.relu(delta - skeleton * delta)
        return skeleton[:, 0]

    def _soft_cldice(prob, mask):
        # The target centreline is already one or two pixels wide, so it is
        # its own skeleton; only the prediction is skeletonised.
        skeleton = _soft_skeleton(prob)
        precision = ((skeleton * mask).sum((1, 2)) + 1) / (skeleton.sum((1, 2)) + 1)
        sensitivity = ((mask * prob).sum((1, 2)) + 1) / (mask.sum((1, 2)) + 1)
        return (1 - 2 * precision * sensitivity / (precision + sensitivity)).mean()

    history = []
    best_f1, best_epoch, stale = -1.0, -1, 0
    print(f"parameters: {parameter_count(model)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.time()
        running = 0.0
        for step, (inputs, target) in enumerate(train_loader, 1):
            optimiser.zero_grad()
            loss = loss_fn(model(inputs), target)
            loss.backward()
            optimiser.step()
            scheduler.step()
            running += float(loss.detach())
            if args.max_steps and step >= args.max_steps:
                break
        model.eval()
        val_loss, probabilities, targets = 0.0, [], []
        with torch.no_grad():
            for inputs, target in val_loader:
                logits = model(inputs)
                val_loss += float(loss_fn(logits, target)) * len(inputs)
                probabilities.append(torch.sigmoid(logits[:, 0]).numpy())
                targets.append(target[:, 0].numpy())
        val_loss /= len(val_loader.dataset)
        precision, recall, f1 = _centreline_f1(
            np.concatenate(probabilities), np.concatenate(targets)
        )
        record = {
            "epoch": epoch,
            "train_loss": running / step,
            "validation_loss": val_loss,
            "validation_precision": precision,
            "validation_recall": recall,
            "validation_f1": f1,
            "lr": scheduler.get_last_lr()[0],
            "seconds": round(time.time() - start, 1),
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        torch.save(model.state_dict(), out / "last.pt")
        if f1 > best_f1:
            best_f1, best_epoch, stale = f1, epoch, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print("early stopping", flush=True)
                break
    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "training.json").write_text(
        json.dumps(
            {
                "dataset": str(root),
                "seed": args.seed,
                "epochs_run": len(history),
                "best_epoch": best_epoch,
                "best_validation_f1": best_f1,
                "batch": args.batch,
                "lr": args.lr,
                "crop": CROP,
                "parameters": parameter_count(model),
                "torch": torch.__version__,
                "training_data": "synthetic only",
                "init": args.init,
                "loss": args.loss,
                "extra_augment": args.extra_augment,
            },
            indent=2,
        )
    )


def export(args: argparse.Namespace) -> None:
    import hashlib

    import torch

    from corneal_screening.ring_extraction.network import (
        CompactRingUNet,
        parameter_count,
    )

    model = CompactRingUNet()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()
    dummy = torch.zeros(1, 2, 256, 256)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {2: "height", 3: "width"},
            "logits": {2: "height", 3: "width"},
        },
        opset_version=13,
        dynamo=False,
    )
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    run = Path(args.checkpoint).parent
    card = {
        "model": out.name,
        "sha256": digest,
        "bytes": out.stat().st_size,
        "architecture": "CompactRingUNet (depthwise-separable U-Net)",
        "parameters": parameter_count(model),
        "inputs": "2 channels: grey/255 and local-contrast-normalised grey",
        "outputs": "2 logits: ridge centreline, reflected-pattern region",
        "opset": 13,
        "checkpoint": Path(args.checkpoint).name,
        "training_data": (
            "procedural synthetic Placido scenes only; no real photograph, "
            "pseudo-label or annotation was used"
        ),
        "intended_use": (
            "experimental ridge evidence for engineering review; not "
            "validated on real captures and not for diagnosis"
        ),
    }
    for name in ("training.json", "history.json"):
        if (run / name).is_file():
            card[name.split(".")[0]] = json.loads((run / name).read_text())
    card_path = out.with_suffix(".model.json")
    card_path.write_text(json.dumps(card, indent=2))
    print(f"exported {out} sha256={digest}; model card {card_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("output")
    gen.add_argument("--train", type=int, default=2400)
    gen.add_argument("--validation", type=int, default=300)
    gen.add_argument("--workers", type=int, default=8)
    gen.add_argument("--realism", type=int, default=1, choices=(1, 2))
    tr = commands.add_parser("train")
    tr.add_argument("dataset")
    tr.add_argument("output")
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--lr", type=float, default=3e-3)
    tr.add_argument("--seed", type=int, default=20261220)
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--threads", type=int, default=6)
    tr.add_argument("--patience", type=int, default=8)
    tr.add_argument("--max-steps", type=int, default=0)
    tr.add_argument("--init", help="checkpoint to fine-tune from")
    tr.add_argument(
        "--loss", choices=("bce_dice", "bce_dice_cldice"), default="bce_dice"
    )
    tr.add_argument("--extra-augment", action="store_true")
    ex = commands.add_parser("export")
    ex.add_argument("checkpoint")
    ex.add_argument("output")
    arguments = parser.parse_args()
    {"generate": generate, "train": train, "export": export}[arguments.command](
        arguments
    )


if __name__ == "__main__":
    main()
