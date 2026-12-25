import numpy as np
import pandas as pd
import pytest

from boneage.data import load_labels, split
from boneage.preprocess import normalise


def hand(h=400, w=300):
    img = np.full((h, w), 20, np.uint8)
    img[h // 5:4 * h // 5, w // 5:4 * w // 5] = 200
    return img


def test_output_is_padded_not_stretched():
    out = normalise(hand(400, 200), 256)
    assert out.shape == (256, 256)
    assert out[:, :60].max() == 0 and out[:, -60:].max() == 0


def test_white_frame_does_not_invert_the_hand():
    img = hand()
    img[:15], img[-15:], img[:, :15], img[:, -15:] = 255, 255, 255, 255
    out = normalise(img, 128)
    assert out[64, 64] > out[64, 28]  # hand stays brighter than background


def test_blank_image_rejected():
    with pytest.raises(ValueError):
        normalise(np.zeros((100, 100), np.uint8))


def test_split_is_disjoint_complete_repeatable_and_balanced():
    r = np.random.default_rng(0)
    df = pd.DataFrame({"id": [str(i) for i in range(1000)], "age": r.uniform(1, 228, 1000), "male": r.integers(0, 2, 1000)})
    parts = split(df)
    ids = [set(p["id"]) for p in parts]
    assert sum(map(len, ids)) == 1000 and len(set.union(*ids)) == 1000
    assert [len(i) for i in ids] == [800, 100, 100]
    assert ids == [set(p["id"]) for p in split(df.sample(frac=1, random_state=1))]
    assert all(abs(p["male"].mean() - df["male"].mean()) < 0.05 for p in parts)


def test_labels(tmp_path):
    f = tmp_path / "l.csv"
    f.write_text("id,boneage,male\n1,120,True\n2,90,False\n")
    assert load_labels(f)["male"].tolist() == [1, 0]
    f.write_text("id,boneage,male\n1,120,True\n1,90,False\n")
    with pytest.raises(ValueError):
        load_labels(f)


def test_extra_films_only_join_training():
    from pathlib import Path

    import pytest

    from boneage.data import HandDataset, load_labels, load_official_val, split
    csv, raw = Path("data/raw/official/val_raw.csv"), Path("data/raw/rsna/boneage-training-dataset.csv")
    if not (csv.exists() and raw.exists()):
        pytest.skip("needs the RSNA data")
    more = load_official_val(csv, "data/cache/official_val")
    train, val, test = split(load_labels(raw))
    assert len(more) == 1425 and not set(more["id"]) & (set(train["id"]) | set(val["id"]) | set(test["id"]))
    d = HandDataset(pd.concat([train[:3], more[:3]], ignore_index=True), "data/cache/640")
    assert [f.parent.name for f in d.files] == ["640"] * 3 + ["official_val"] * 3
    assert d[4][0].shape == (1, 640, 640) and float(d[4][2]) == more["age"][1]
