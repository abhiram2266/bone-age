# Explainable bone age

Estimates bone age from a hand X-ray and shows which bones drove the result.
**Research prototype. Not a diagnostic device.**

## Results
Each test was scored once, after the choice of model was fixed and committed (`runs/final/`). The chosen model is the plain
average of two whole-hand networks (ConvNeXt-Tiny and EfficientNetV2-S). Average error in months:

| X-rays | Hands | Chosen model (95% interval) | Within 12 months | Worst | Per-bone model |
|---|---|---|---|---|---|
| RSNA 2017 test, six experts' ages | 200 | **4.27** (3.82-4.77) | 95.5% | 22 | 4.17 |
| Digital Hand Atlas, two readers | 1,117 | **5.48** (5.18-5.79) | 90.4% | 58 | 7.39 |
| Our held-out RSNA test | 1,262 | **6.21** (5.90-6.52) | 86.9% | 40 | 6.26 |
| Validation, used to pick the models | 1,261 | 5.50 | 90.6% | 41 | 5.81 |

- The held-out test came out 0.71 worse than validation. Repeating 141 films gave identical answers, no test film was used
  in training, and age and sex mix do not explain it (6.22 after adjusting). Picking each network's best pass on validation
  explains about 0.08: one network's last pass, which was not picked, still shows a gap of 0.63. Every model does worse on
  these hands; why is not known.
- Girls are harder than boys on all three tests. 15 of the 1,262 held-out hands are more than 24 months off.
- The per-bone model, which gives the explanations, carries over less well to the atlas X-rays.
- The bones' ages times their weights add up exactly to the result.
- Bone weights matter only modestly: every bone gets about 7-8% on average, and equal weights are just 0.025 months worse.
- The app's 90% range covered 90.1% of validation hands not used to set it, but 87.6% of the held-out test.
- Known weak spots: girls over 16 (about 18 months too young, only 6 cases), and 13 hands more than 24 months off.
- The first per-bone run failed: batch normalisation let bones see each other during training. Fixed, with a test.

## Girl or boy from the X-ray alone
Bones mature earlier in girls, so the age model needs the sex. `boneage/sex.py` reads it from the X-ray. The final model
averages a ConvNeXt-Tiny and an EfficientNetV2-S. The choice was committed before testing and each test was scored once
(`runs/sex_final/`). The last two columns are the bone age error in months.

| X-rays | Hands | Right | Right when at least 95% sure | True sex given | Sex read from the X-ray |
|---|---|---|---|---|---|
| Our held-out RSNA test | 1,262 | **96.8%** | 99.7% (1,089 hands) | 6.21 | 6.49 |
| RSNA 2017 test, six experts' ages | 200 | **93.5%** | 97.6% (169) | 4.27 | 5.09 |
| Digital Hand Atlas | 1,117 | **95.0%** | 98.7% (846) | 5.48 | 6.07 |

- A wrong sex moves the bone age by 15-20 months on average, so below 95% the app shows the age for both.
- Weak under 5 years: about 88% right on the two larger tests, and 11 of 27 atlas girls aged 2 or under were wrong.
- **Uneven between groups.** Share wrong on the atlas, about 280 children each: Black 8.8%, Asian 5.0%, Hispanic 3.6%,
  white 2.5%. The cause is not known.
- It reads the hand, not markers on the film: with everything around the hand blacked out it scores 96.4% on validation
  against 96.8% for the whole film, and 52.4% with the hand hidden (guessing scores 50%). Measured on the ConvNeXt network.
- 6,988 extra wrist X-rays gave no clear gain (96.6% against 96.8% on validation), so that network is not used.

## How closely can anyone agree?
The Digital Hand Atlas (USC, research and education use) stores two radiologists' readings in its DICOM headers.
On the 1,117 hands with both readings, the two experts differ by **4.8 months on average** (median 3, largest 30).
They are within 1 month on 45% of hands. `scripts/dha_labels.py` reads the labels.
The column order comes from the atlas website's table; the real ages match the atlas's age folders on every hand.

## Phases
1. Whole-hand baseline: done; a 960-pixel version is in training
2. Locate the 13 TW3 bone regions: done
3. One estimate per bone, combined into a weighted age: done
4. Growth plate stages and measurements: not built, the data has no stage labels
5. Validation: done, see Results
6. App with interactive X-ray and report: working

## Trained models
Weights are attached to the GitHub release, one file per model. Put each one at `runs/<name>/best.pt`,
for example `v2s_640.pt` becomes `runs/v2s_640/best.pt`.

## Phase 1
Get the RSNA 2017 bone age data (about 10 GB from Kaggle, `kmader/rsna-bone-age`):


    .venv\Scripts\activate
    python scripts/download_rsna.py
    python scripts/extract_rsna.py
    python -m boneage.preprocess --images data/raw/rsna/boneage-training-dataset/boneage-training-dataset
    python -m boneage.train --csv data/raw/rsna/boneage-training-dataset.csv

Add `--resume` to continue a stopped run. Lower `--batch` if the GPU runs out of memory.
`test.csv` in each run folder is the held-out test split: leave it alone until phase 5.

Train all three networks unattended: `python scripts/train_queue.py`
Compare them on the validation images: `python -m boneage.evaluate runs/v2s_640 runs/convnext_640 runs/b0_640`

## Phase 2: finding the 13 bones
`annotations/keypoints_ai.json` holds the marked growth plates. They were placed and checked by an AI
(Claude), **not by a clinician**. Growth plates that cannot be seen are listed as `not_visible`, never estimated.

    python -m boneage.landmarks train --out runs/landmarks_r2 --hold 2690 6862 11881 7840
    python scripts/locate_all.py runs/landmarks_r2/best.pt data/landmarks.json
    python -m boneage.crops --landmarks data/landmarks.json --images data/raw/rsna/boneage-training-dataset/boneage-training-dataset

To add or correct marks by hand, run `python -m boneage.annotate`. Marks made there take priority over the AI's.

## Phase 3: per-bone model
Each bone is read alone and gives its own age; the result is exactly their weighted average.
Bones learn from the hand's overall bone age, because the dataset has no per-bone labels.

    python -m boneage.perbone
    python -m boneage.check_explanations runs/perbone_v2s

## App

    python -m boneage.app

Open http://127.0.0.1:8770. It needs the trained models from the Results section.
The large number is the whole-hand result. The bones are read separately to explain it, so their average can differ a little.
The sex is read from the X-ray unless you choose it. Choosing it is more accurate, and your choice always wins.

The heat map shows which part of each bone picture the model relied on. Compare spots within one bone, not between bones.
Check, on 50 validation hands (`hiding_test` in `boneage/heat.py`): hiding the hottest fifth of each picture moved
that bone's age by 38.0 months on average, the central fifth 23.4, a random fifth 5.2 and the coldest fifth 0.8.
A second per-bone model trained with 1,425 more films scored 5.78 against 5.81 (difference -0.03, 95% interval -0.11 to
0.04), and its heat maps were less faithful (28.3 against 22.8 for the centre), so the app keeps the first one.

Tests: `python -m pytest`

## Data and credit
X-rays are not included. They come from the RSNA Pediatric Bone Age Challenge (2017), which allows academic, educational
and other non-commercial use with attribution: Halabi SS et al., *The RSNA Pediatric Bone Age Machine Learning
Challenge*, Radiology 2019. `annotations/marking_guide.png` shows one film from that set.

Extra training films for the boy-or-girl network: GRAZPEDWRI-DX, Nagy E et al., *A pediatric wrist trauma X-ray dataset
(GRAZPEDWRI-DX) for machine learning*, Scientific Data 2022, CC BY 4.0.
