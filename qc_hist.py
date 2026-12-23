#!/usr/bin/env python3
"""Per-cohort histogram of the template-correlation QC score. Output = counts only.

No subject identifier, file name or image is written or printed.

Example (on the pod, adapt the globs to where the preprocessed v2 images are):
    python qc_hist.py \
        --template /path/to/mni_template_128.nii.gz \
        --cohort ADNI="/path/to/v2/ADNI/*.nii.gz" \
        --cohort OASIS="/path/to/v2/OASIS/*.nii.gz" \
        --cohort NACC="/path/to/v2/NACC/*.nii.gz" \
        --out qc_hist_counts.csv

IMPORTANT: ncc() below is a plain Pearson correlation between the image and the template
inside the template's brain (template > 0). If evaluate.py computes the score differently,
replace ncc() with that function (e.g. `from evaluate import <name> as ncc`).
Built-in check: with the study's rule (cut-off 0.2) you should read
"below cut-off: 0 / 0 / 2" for ADNI / OASIS / NACC. Another count means another definition.
"""
import argparse, glob
import numpy as np
import nibabel as nib

ap = argparse.ArgumentParser()
ap.add_argument("--template", required=True)
ap.add_argument("--cohort", action="append", required=True, help='NAME="glob of images"')
ap.add_argument("--cut", type=float, default=0.2)
ap.add_argument("--out", default="qc_hist_counts.csv")
a = ap.parse_args()

tpl = nib.load(a.template).get_fdata().astype(np.float32)
mask = tpl > 0
t = tpl[mask]


def ncc(img):
    x = img[mask]
    return float(np.corrcoef(x, t)[0, 1])


edges = np.round(np.arange(-0.2, 1.0001, 0.02), 2)          # 60 bins; values < -0.2 go in the first bin
rows, n_below = [], {}
for spec in a.cohort:
    name, pattern = spec.split("=", 1)
    files = sorted(glob.glob(pattern))
    vals = np.array([ncc(nib.load(f).get_fdata().astype(np.float32)) for f in files])
    counts, _ = np.histogram(np.clip(vals, edges[0], edges[-1] - 1e-9), bins=edges)
    n_below[name] = (int((vals < a.cut).sum()), len(vals))
    rows += [(name, float(l), float(r), int(c)) for l, r, c in zip(edges[:-1], edges[1:], counts)]
    print(f"{name}: n = {len(vals)}, below cut-off {a.cut}: {n_below[name][0]}, min {vals.min():.3f}, median {np.median(vals):.3f}")

with open(a.out, "w") as f:
    f.write("cohort,bin_left,bin_right,count\n")
    for r in rows:
        f.write(f"{r[0]},{r[1]},{r[2]},{r[3]}\n")
    for k, (b, n) in n_below.items():
        f.write(f"# {k}: n={n}, below_{a.cut}={b}\n")
print("written:", a.out)
