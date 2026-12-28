"""Train the ensemble members one after another, resuming after any crash.

    python scripts/train_queue.py      (safe to run again; finished runs are skipped)
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "v2s_640": "boneage.train --backbone efficientnet_v2_s --batch 4 --accum 8 --epochs 40",
    "perbone_v2s": "boneage.perbone --splits runs/v2s_640 --backbone efficientnet_v2_s --batch 4 --accum 8 --epochs 30",
    "convnext_640": "boneage.train --backbone convnext_tiny --batch 4 --accum 8 --epochs 30 --lr 2e-4 --seed 0",
    # The "plus" runs repeat the same recipe with RSNA's 1,425 official validation films added to training.
    "convnext_plus": "boneage.train --backbone convnext_tiny --batch 4 --accum 8 --epochs 30 --lr 2e-4 --seed 0 --extra data/raw/official/val_raw.csv",
    "v2s_plus": "boneage.train --backbone efficientnet_v2_s --batch 4 --accum 8 --epochs 40 --extra data/raw/official/val_raw.csv",
    "perbone_plus": "boneage.perbone --splits runs/v2s_640 --backbone efficientnet_v2_s --batch 4 --accum 8 --epochs 30 --extra data/raw/official/val_raw.csv",
    "b0_640": "boneage.train --backbone efficientnet_b0 --batch 8 --accum 4 --epochs 40",
    "sex": "boneage.sex --backbone convnext_tiny --batch 4 --accum 8 --epochs 15 --extra data/raw/official/val_raw.csv",
    "sex_wrists": "boneage.sex --backbone convnext_tiny --batch 4 --accum 8 --epochs 15 --extra data/raw/official/val_raw.csv --wrists data/external/graz.csv",
    # A second design for the boy-or-girl model, to average with the first.
    "sex_v2s": "boneage.sex --backbone efficientnet_v2_s --batch 4 --accum 8 --epochs 15 --extra data/raw/official/val_raw.csv",
    # Sharper pictures: 960 pixels, not 640, continuing from the 640 network.
    "convnext_960": "boneage.train --backbone convnext_tiny --batch 2 --accum 16 --epochs 15 --lr 1e-4 --cache data/cache/960 "
                    "--extra data/raw/official/val_raw.csv --extra-cache data/cache/official_val_960 --init runs/convnext_plus/best.pt",
}
MAX_TRIES = 6


def say(*a):
    print(time.strftime("%d %b %H:%M:%S"), *a, flush=True)


def training_alive():
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                        "Where-Object {$_.CommandLine -match '-m boneage.(train|perbone|sex) '}).Count"],
                       capture_output=True, text=True)
    return r.stdout.strip() != "0"  # any doubt counts as alive, so two runs never overlap


def main():
    while training_alive():
        time.sleep(30)
    for name, args in RUNS.items():
        out = ROOT / "runs" / name
        out.mkdir(parents=True, exist_ok=True)
        if (out / "DONE").exists():
            continue
        for attempt in range(1, MAX_TRIES + 1):
            say(name, "attempt", attempt)
            with open(out / "train.log", "a") as log:
                module, *opts = args.split()
                if module in ("boneage.train", "boneage.sex"):
                    opts += ["--csv", "data/raw/rsna/boneage-training-dataset.csv"]
                code = subprocess.run([sys.executable, "-m", module, *opts, "--workers", "2",
                                       "--out", str(out), "--resume"],
                                      cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
            if code == 0:
                (out / "DONE").touch()
                say(name, "finished")
                break
            say(name, "stopped with code", code)
            time.sleep(60)
        else:
            say(name, "GAVE UP after", MAX_TRIES, "attempts")
    say("QUEUE COMPLETE")


if __name__ == "__main__":
    main()
