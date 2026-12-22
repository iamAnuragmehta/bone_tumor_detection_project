"""Create train/val/test folders from data/raw/{normal,tumor}."""
import argparse
import random
import shutil
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="data/split")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of moving them")
    args = parser.parse_args()
    if args.train <= 0 or args.val <= 0 or args.train + args.val >= 1:
        raise ValueError("train and val fractions must be > 0 and sum to < 1")
    src, out = Path(args.input), Path(args.output)
    rng = random.Random(args.seed)
    operation = shutil.copy2 if args.copy else shutil.move
    for cls in ("normal", "tumor"):
        folder = src / cls
        if not folder.exists():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
        if len(images) < 3:
            raise ValueError(f"Need at least 3 images in {folder}; found {len(images)}")
        rng.shuffle(images)
        n = len(images)
        n_train = max(1, int(n * args.train))
        n_val = max(1, int(n * args.val))
        if n_train + n_val >= n:
            n_train, n_val = n - 2, 1
        groups = {"train": images[:n_train],
                  "val": images[n_train:n_train+n_val],
                  "test": images[n_train+n_val:]}
        for split, paths in groups.items():
            dest = out / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for i, path in enumerate(paths):
                target = dest / path.name
                if target.exists():
                    target = dest / f"{path.stem}_{i}{path.suffix}"
                operation(str(path), str(target))
            print(f"{split:5} | {cls:6} | {len(paths)} images")
    print(f"Done. Dataset written to {out.resolve()}")
    if not args.copy:
        print("Note: source images were moved. Use --copy to preserve originals.")

if __name__ == "__main__":
    main()
