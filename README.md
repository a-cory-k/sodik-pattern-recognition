# SODIK — railway sign classification by template matching

A **deterministic template-matching classifier** for railway signs that needs **no training**, compared with learned
classifiers (ResNet-18, ImageNet features, chamfer matching, a reimplementation of the synthetic-data recipe of Silva
and Fernandes). Candidate signs are detected in video frames as quadrilaterals and classified by comparing them with
distorted copies of vector (SVG) templates. A second domain, the German road signs of GTSRB, is used to check how far
the method carries over.

![Processing pipeline](docs/images/pipeline.png)

## How the classifier works

1. A candidate quadrilateral is rectified into a crop; templates whose aspect ratio does not fit the crop are excluded
   (per-class bands calibrated on annotated crops).
2. The crop is compared with 17 distorted copies of every remaining template (rotations, scales, anisotropic scales,
   shears, small shifts) by three HOG descriptors (coarse unsigned, fine signed, sharp signed) and an HSV colour descriptor.
3. Each of the four scores is z-normalised over the templates and the scores are added with **equal weights**, so no
   weights are fitted. The class is the one of the best-matching template.
4. A candidate is rejected as a non-sign when the mean of the three HOG similarities of its best template is below a
   threshold taken from the 5th percentile of real signs.

Every decision can be traced step by step: the matched template and the contribution of each cue are available for
inspection, which makes errors easy to analyse.

![Classification of one crop](docs/images/classification_example.png)

## Results

Railway signs: 5 834 annotated crops of 16 classes, split by track (3 053 train / 583 validation / 2 198 test).
The test set is dominated by one class, so both overall and mean per-class accuracy are reported.

| Method | Real crops for training | Accuracy [%] | Mean per-class [%] |
|---|---|---|---|
| Chamfer matching | none | 94.8 | 72.1 |
| ImageNet ResNet-50 features | none | 97.2 | 89.0 |
| ResNet-18, synthetic data from the templates | none | 98.4 | 79.7 |
| ResNet-18, real data | 3 053 | 97.2 | 70.4 |
| **Template matching (ours)** | none | **98.6** | **96.8** |

Overall accuracy is on par with the trained networks, but template matching is far more reliable on rare classes.
On road signs (GTSRB, 43 classes) the picture is the opposite: template matching reaches 90.5 % without any training
image, a ResNet-18 trained on all 31 379 real images 97.7 %, and the reimplemented recipe of Silva and Fernandes 98.9 %.

![Per-class accuracy](docs/images/results_per_class.png)

![Accuracy by crop size](docs/images/results_by_size.png)

![Network trained on a part of the real data](docs/images/results_training_amount.png)

![Rejection of non-signs](docs/images/results_reject.png)

## Setup (uv)

Install `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Sync the project environment:

```bash
uv sync
```

Run CLI via uv:

```bash
uv run sodik -h
```

Or activate the environment once and run:

```bash
source .venv/bin/activate
sodik -h
```

## Data Mounting

If you are a CIIRC employee and have access to `data.ciirc.cvut.cz` SSH server, you can run:

```bash
./scripts/mount_remote.sh
```

You will be asked for your CIIRC username and password.
On Linux, the default mounting location is `/mnt/videopi`, on Mac `~/mnt/videopi`.

## CLI (`sodik`)

The CLI supports two modes:

- No arguments: interactive mode (Inquirer menu).
- With arguments: flags mode.

### Flags mode quick usage

Show help:

```bash
uv run sodik -h
```

List configured dataset roots from `config/settings.json`:

```bash
uv run sodik -l
```

List sequences for one dataset root:

```bash
uv run sodik -ls -d FoxCom
```

`-d/--dataset-root` accepts either:

- full path, e.g. `/Users/me/mnt/Data/FoxCom`
- configured dataset name from `datasets_paths`, e.g. `FoxCom`

Process whole sequence:

```bash
uv run sodik -d FoxCom -s good_light
```

Process every nth image in a sequence:

```bash
uv run sodik -d FoxCom -s good_light -n 10
```

Process only annotated images:

```bash
uv run sodik -d FoxCom -s good_light --annotated-only
```

Process every nth annotated image:

```bash
uv run sodik -d FoxCom -s good_light --annotated-only -n 10
```

Open the viewer for the selected images:

```bash
uv run sodik -d FoxCom -s good_light --viewer -n 10
```

Process one file from sequence:

```bash
uv run sodik -d FoxCom -s good_light -f IMG_0001.jpg
```

Use comma-separated filenames to process multiple files:

```bash
uv run sodik -d FoxCom -s good_light -f IMG_0001.jpg,IMG_0002.jpg
```

### Settings

Dataset roots are configured in `config/settings.json`:

```json
{
  "data_root": "~/mnt/sodik/Data",
  "log_level": "INFO",
  "datasets_paths": [
    "FoxCom",
    "SZ"
  ]
}
```

`data_root` is optional. When omitted, the default data root is `~/mnt/sodik/Data` on macOS
and `/mnt/sodik/Data` on Linux. `datasets_paths` may also contain full dataset-root paths
for backwards compatibility. Invalid or unavailable roots are skipped at runtime.

## Expected data structure

Expected hierarchy:

```text
dataset_root/
	sequence_A/
		images/
			000001.jpg
			000002.jpg
			...
		annotations.json
	sequence_B/
		images/
			...
		annotations.json
```

Notes:

- `dataset_root` contains multiple sequence directories.
- Each `sequence` should contain sortable image filenames (lexicographic order is used).
- Images can also be directly in the sequence root (if `images/` is missing).
- Annotation file is expected as `annotations.json` (or `instances_default.json` fallback).
- Annotation format is COCO (v1.0-style keys): top-level `images`, `annotations`, `categories`. Supports tracks.

When getting a warning that TBB version is not what numba is expecting, run this command:

```
LD_LIBRARY_PATH=<project_root>/.venv/lib:$LD_LIBRARY_PATH
```

## Experiments (template matching vs. learned classifiers)

The classifier-comparison experiments live in `scripts/`. Run them with `uv run python scripts/<name>.py`
(on macOS the SVG renderer needs `DYLD_LIBRARY_PATH=/opt/homebrew/lib`). Paths to data and caches are read from
environment variables (`SODIK_DATA_ROOT`, `SODIK_CACHE`, `REAL_CROPS_ROOT`, `GTSRB_*`); see the top of each script.

| Purpose | Scripts |
|---|---|
| Template-matching classifier (no training) | `classical_predictor.py`, `gaussian_hog_scorer.py`, `color_scorer.py`, `eval_tm_type_classifier.py` |
| Railway evaluation, cues, shape filter | `eval_railway_all_templatemask.py`, `eval_railway_more_cues.py`, `eval_shape_filter_calibrated.py` |
| Rejection of non-signs | `eval_reject_junk_scores.py`, `analyze_reject_rules.py` |
| GTSRB (road signs) | `gtsrb_inputs.py`, `gtsrb_cv_lab.py`, `eval_gtsrb_template_matching.py`, `gtsrb_color_cue.py` |
| Learned baselines | `resnet_engine.py`, `resnet_railway.py`, `resnet_gtsrb.py`, `baselines_edge_cnn.py`, `silva_generator.py`, `silva_train.py` |
| Result figures | `make_results_figures.py` |

The annotated railway crops and the junk crops are not part of this repository; they will be released separately.
The GTSRB templates are SVG files from Wikimedia Commons, each with its own licence.

## License

The code is released under the MIT license (see `LICENSE`). Templates and datasets may carry their own licences.
