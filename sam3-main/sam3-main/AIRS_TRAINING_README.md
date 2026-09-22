# AIRS RGB + DSM semantic training

The prepared dataset contains six semantic classes. Use
`scripts/train_airs_semantic.py` to train the GMF and a semantic segmentation
head from the RGB, DSM, and mask files in `manifest.jsonl`.

The default mode freezes the pretrained SAM3 visual backbone and trains only
the AIRS GMF plus the six-class head. The loss is:

```text
CrossEntropy(ignore_index=255) + multiclass Dice loss
```

Run from this repository directory:

```bash
python scripts/train_airs_semantic.py \
  --data-root /path/to/processed_rgb_dsm \
  --checkpoint /path/to/sam3.pt \
  --output-dir airs_runs \
  --epochs 20 --batch-size 1
```

CPU smoke test:

```bash
python scripts/train_airs_semantic.py \
  --data-root /path/to/processed_rgb_dsm \
  --checkpoint /path/to/sam3.pt \
  --device cpu --resize 224 --max-train-samples 2 \
  --max-val-samples 1 --epochs 1
```

The output directory receives `latest.pt` and the best validation checkpoint
`best.pt`. Add `--unfreeze-backbone` only after the GMF/head-only run is
working and GPU memory is sufficient.
