"""Measure how fast augmented training images can be loaded."""
import time

from torch.utils.data import DataLoader

from boneage.data import HandDataset, load_labels, split

if __name__ == "__main__":
    ds = HandDataset(split(load_labels("data/raw/rsna/boneage-training-dataset.csv"))[0], "data/cache/640", True)
    it = iter(DataLoader(ds, 8, shuffle=True, num_workers=4))
    for _ in range(10):
        next(it)
    t = time.time()
    for n in range(150):
        next(it)
    print(f"{1200 / (time.time() - t):.0f} img/s with 4 workers")
