# Portrait Mode from a Single Photo

IN312 Final Project · Chien-An Lo (1133512) and Chia-Chia Yeh (1133508) · Yuan Ze University

This project turns one ordinary photo into a portrait-mode photo, with a sharp subject and a blurred background, using only software on a laptop CPU. No training, no GPU and no extra camera hardware are needed.

1. A pretrained monocular depth model, **Depth Anything V2 Small**, estimates how near or far each pixel is.
2. **Our own renderer** decides what stays sharp and how much to blur everything else:
   - focus depth = the median depth around the centre of the photo, or around a point the user clicks;
   - blur level per pixel: `b = clip(3s(|d − f| − τ), 0, 1)`, where `d` is the pixel's depth, `f` the focus depth, `τ = 0.08` the depth-of-field margin and `s` the strength;
   - six Gaussian blur layers, computed at quarter resolution and blended per pixel so the blur grows smoothly;
   - an **anti-halo step** (normalized convolution) that blurs the background from background pixels only, so the subject's colour does not leak into it.
3. An interactive window lets you click to refocus and drag a slider to change the blur strength. Depth is computed once, so only the blur re-runs.

## Results

| Experiment | Result |
| --- | --- |
| Synthetic scene with known depth | Anti-halo cut the colour leak at the subject edge by about 80% (red value 44.7 → 32.7; original 30.0), with the same subject sharpness |
| Speed on a laptop CPU (AMD Ryzen 5 7535HS) | Small model 1.73 s depth + 0.77 s blur per photo; Base model 3.89 s + 0.74 s |
| 19 paired scenes vs. iPhone 17 portrait mode | Ours better 7, similar 5, phone better 7; never worse on the 4 ordinary portraits |

Most failures came from the depth map (thin parts, very dark clothing). A hand reaching towards the camera was blurred even with correct depth, which is a limit of the distance-only blur rule. Full numbers are in [`results/results_summary.txt`](results/results_summary.txt) and per-scene labels in [`results/scores.csv`](results/scores.csv).

## How the code is organized

```
depth-bokeh-portrait/
├── README.md
├── results/
│   ├── results_summary.txt   all numbers reported in the paper
│   └── scores.csv            per-scene judgement and failure notes
└── code/
    ├── requirements.txt
    ├── bokeh.py              our renderer: focus, blur map, blur layers, anti-halo
    ├── run.py                runs depth + blur on photos; --interactive demo
    ├── test_synthetic.py     Experiment 1: synthetic scene with known depth
    ├── pair_photos.py        sorts raw phone photos into input/reference pairs
    ├── shrink_photos.py      resizes photos to 1600 px and removes EXIF (incl. GPS)
    ├── make_figures.py       speed table, side-by-side figures, score tally
    ├── run_all.py            runs every experiment in order
    ├── photos/               input photos (normal mode), scene01.jpg …
    └── phone/                reference photos (phone portrait mode), scene01.jpg …
```

## Install

Tested on Windows 11 with Python 3.12 and 3.14.

```bash
cd code
pip install -r requirements.txt
```

The first run downloads the Depth Anything V2 Small weights (about 100 MB) from Hugging Face. After that it also works offline:

```bash
# Windows PowerShell
$env:HF_HUB_OFFLINE=1
```

## Run

All commands are run inside the `code` folder.

**Interactive demo** (click to refocus, slider for strength, `s` saves, `q` quits):

```bash
python run.py --input photos/scene03.jpg --interactive --max-size 700
```

**Process a folder of photos** (depth map, blurred result and comparison image for each photo, saved in `outputs/<model>/`):

```bash
python run.py --input photos --model small
python run.py --input photos --model base
```

## Replicate the experiments

1. **Experiment 1, synthetic scene:**
   ```bash
   python test_synthetic.py
   ```
   Prints Table I and saves figures in `outputs/synthetic/`.
2. **Experiments 2 and 3, real photos:**
   ```bash
   python run_all.py
   ```
   This checks that `photos/` and `phone/` are paired, runs the synthetic test, runs both model sizes, and then `make_figures.py` prints the speed table (Table II), builds side-by-side figures in `outputs/vs_phone/` and tallies `scores.csv` (Table III). Add `--skip-base` to skip the slower Base model.
3. **Your own photos:** take each scene twice without moving, first in normal mode and then in portrait mode, and put all photos in `code/raw/`. Then run `python pair_photos.py`; it sorts them by capture time into `photos/` and `phone/` as `scene01`, `scene02`, …

Timing depends on the CPU, so your seconds will differ from ours.

## Dataset

No public dataset is used, and nothing is trained. The test set is 19 paired scenes we shot ourselves with an iPhone 17 in December 2026: each scene once in normal mode (our input) and once in portrait mode (the reference).

- **Included in this repository:** the 9 object scenes, `scene01`–`scene09`, in `code/photos/` and `code/phone/`. They are resized to 1600 px on the longer side with EXIF (including location) removed; `run.py` resizes to 1280 px anyway, so results are unchanged.
- **Not included:** the 10 portrait scenes, `scene10`–`scene19`, because they show the authors' faces. Their judgements and notes are still listed in `results/scores.csv`.

The depth model is [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) (Yang et al., NeurIPS 2024), loaded through the Hugging Face `transformers` library.
