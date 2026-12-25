"""RSNA labels, fixed splits and the PyTorch dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.transforms import v2

from .preprocess import read_grey


def load_labels(csv) -> pd.DataFrame:
    """Return columns id (str), age (months), male (0/1)."""
    df = pd.read_csv(csv)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"id", "boneage", "male"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv} lacks columns {sorted(missing)}")
    male = df["male"].astype(str).str.strip().str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    if male.isna().any():
        raise ValueError("unrecognised value in the male column")
    out = pd.DataFrame({"id": df["id"].astype(str), "age": df["boneage"].astype(float), "male": male.astype(int)})
    if out["id"].duplicated().any():
        raise ValueError("duplicate image ids would leak between splits")
    return out


def load_official_val(csv, cache) -> pd.DataFrame:
    """RSNA's own 1,425-film validation set, used here as extra training films."""
    d = pd.read_csv(csv)
    out = pd.DataFrame({"id": d["Image ID"].astype(str), "age": d["Bone Age (months)"].astype(float),
                        "male": d["male"].astype(int), "cache": str(cache)})
    if out.isna().any().any() or out["id"].duplicated().any():
        raise ValueError("bad rows in the extra label file")
    return out


def split(df: pd.DataFrame, seed: int = 0):
    """80/10/10 train/val/test, balanced by sex and two-year age band."""
    def strata(d):
        key = d["male"].astype(str) + "_" + (d["age"] // 24).astype(int).astype(str)
        rare = key.map(key.value_counts()) < 10
        return key.where(~rare, "rare_" + d["male"].astype(str))

    def cut(d, frac):
        s = strata(d)
        return train_test_split(d, test_size=frac, random_state=seed,
                                stratify=s if s.value_counts().min() >= 2 else None)

    df = df.sort_values("id")
    train, rest = cut(df, 0.2)
    val, test = cut(rest, 0.5)
    return tuple(d.reset_index(drop=True) for d in (train, val, test))


class HandDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache, augment: bool = False):
        self.df = df.reset_index(drop=True)
        # Films from another source name their own folder in the "cache" column.
        own = self.df["cache"] if "cache" in self.df else pd.Series(index=self.df.index, dtype=object)
        self.files = [Path(c if isinstance(c, str) else cache) / f"{i}.png" for i, c in zip(self.df["id"], own)]
        gone = [f.stem for f in self.files if not f.exists()]
        if gone:
            raise FileNotFoundError(f"{len(gone)} images missing from {cache}, e.g. {gone[:3]}. Run boneage.preprocess.")
        self.aug = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(0.05),  # a few films are upside down
            v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            v2.ColorJitter(brightness=0.2, contrast=0.2),
        ]) if augment else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = torch.from_numpy(np.ascontiguousarray(read_grey(self.files[i])))[None]
        if self.aug:
            img = self.aug(img)
        x = (img.float() / 255 - 0.5) / 0.25
        return x, torch.tensor([float(r["male"])]), torch.tensor(float(r["age"]))
