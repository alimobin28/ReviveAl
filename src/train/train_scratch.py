import argparse
import logging
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.datasets import PairedDataset, _crop, _read_rgb
from src.eval.metrics import seg_metrics
from src.logging_config import log_startup, setup_logging
from src.models.unet_scratch import ScratchUNet
from src.train.common import Timer, ckpt_path, linear_decay, make_loader
from src.train.losses import focal_loss
from src.utils import ROOT, load_config, seed_everything, to_tensor

logger = logging.getLogger(__name__)


class AnnotatedRealDataset(Dataset):
    # This method prepares real photos that have hand drawn damage masks.
    # It looks for JPG and PNG images in the chosen `images` folder.
    # If none are found, it raises an error.
    # It also stores the mask folder, crop size and training flag.
    def __init__(self, subdir, cfg, train=True, size=256):
        d = ROOT / cfg["paths"].get("real", "datasets/real") / subdir
        self.files = sorted(p for p in (d / "images").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) \
            if (d / "images").exists() else []
        if not self.files:
            logger.error("No annotated photos in %s/images", d)
            raise FileNotFoundError(f"no annotated photos in {d}/images (masks in {d}/masks)")
        logger.info("AnnotatedRealDataset %s images=%d", subdir, len(self.files))
        self.mask_dir, self.train, self.size = d / "masks", train, size

    # This method gives the number of annotated photos.
    # It counts the stored image paths.
    # The data loader uses this number.
    # It does not load any files.
    def __len__(self):
        return len(self.files)

    # This method loads one photo and its mask.
    # It joins them before cropping, so both are cut at the same place.
    # It uses a random crop in training and a center crop otherwise.
    # It returns the photo and mask as tensors.
    def __getitem__(self, i):
        img = _read_rgb(self.files[i])
        m = (cv2.imread(str(self.mask_dir / f"{self.files[i].stem}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        stacked = np.concatenate([img, m[..., None] * 255], 2)  # crop image and mask together
        rng = np.random.default_rng()
        c = _crop(stacked, self.size, rng, self.train)
        return {"x": to_tensor(c[..., :3].copy()), "mask": torch.from_numpy((c[..., 3] > 127).astype(np.float32))[None]}


# This function tests the scratch detector during training.
# It runs the model on dataset images without gradients.
# It marks pixels with a probability above 0.5 as damaged.
# It restores training mode and returns precision, recall, F1 and IoU.
@torch.no_grad()
def evaluate(net, ds, dev, n=None):
    net.eval()
    p, g = [], []
    for i in range(min(n or len(ds), len(ds))):
        b = ds[i]
        p.append((torch.sigmoid(net(b["x"][None].to(dev))) > 0.5).cpu().numpy())
        g.append(b["mask"][None].numpy() > 0.5)
    net.train()
    return seg_metrics(np.concatenate(p), np.concatenate(g))


# This function trains or fine tunes the scratch detector.
# It uses synthetic data, or annotated real photos when the finetune option is given.
# It trains with focal loss and lowers the learning rate on a schedule.
# After each epoch, it checks the results and saves a checkpoint.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--decay-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--finetune", default=None, help="checkpoint name to start from; trains on annotated real photos")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--name", default="scratch_unet")
    args = ap.parse_args()
    setup_logging(f"train_{args.name}")
    cfg = load_config()
    log_startup(logger, "Scratch detector training", **vars(args))
    seed_everything(cfg["seed"])
    dev = "cuda"
    bs = args.batch_size or cfg["train"]["batch_size"]
    net = ScratchUNet().to(dev)
    if args.finetune:
        net.load_state_dict(torch.load(ckpt_path(f"{args.finetune}.pth", cfg), map_location=dev)["net"])
        train_ds, val_ds = AnnotatedRealDataset("scratch_finetune", cfg), AnnotatedRealDataset("scratch_eval", cfg, False)
    else:
        train_ds, val_ds = PairedDataset("train", cfg), PairedDataset("val", cfg)
    loader = make_loader(train_ds, min(bs, len(train_ds)), True, cfg["train"]["num_workers"])
    opt = torch.optim.Adam(net.parameters(), args.lr or cfg["train"]["lr"], betas=tuple(cfg["train"]["betas"]))
    sched = linear_decay(opt, args.epochs, args.decay_epochs)
    timer, it = Timer(), 0
    for ep in range(args.epochs):
        net.train()
        for b in loader:
            opt.zero_grad()
            loss = focal_loss(net(b["x"].to(dev)), b["mask"].to(dev))
            loss.backward()
            opt.step()
            it += 1
            if it % 50 == 0:
                if not math.isfinite(loss.item()):
                    logger.error("Non-finite focal loss at iteration %d: training has diverged", it)
                logger.info("ep %d it %d focal %.5f %.0fs", ep, it, loss.item(), timer.elapsed())
            if args.max_iters and it >= args.max_iters:
                break
        sched.step()
        m = evaluate(net, val_ds, dev, n=100)
        logger.info("epoch %d val %s", ep, " ".join(f"{k}={v:.3f}" for k, v in m.items()))
        torch.save({"net": net.state_dict(), "epoch": ep}, ckpt_path(f"{args.name}.pth", cfg))
        logger.info("Checkpoint saved: %s (epoch %d)", ckpt_path(f"{args.name}.pth", cfg).name, ep)
        if args.max_iters and it >= args.max_iters:
            break
    logger.info("done %d iters %.0fs", it, timer.elapsed())


if __name__ == "__main__":
    main()
