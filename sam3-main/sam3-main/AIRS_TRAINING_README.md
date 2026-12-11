# GASAM3-RS training on the ISPRS datasets

scripts/prepare_airs_dataset.py prepares paired RGB, DSM, and semantic masks using the tile splits reported in the paper. It writes non-overlapping 1024×1024 patches by default, and the training script uses the paper's 1024×1024 input size by default. Dataset format 2 records and validates the fixed tile split, patch size, stride, manifest, and patch counts before training. Existing format-1 packages must be regenerated; the current local package uses format 1, patch size 1008, and the earlier random tile split, so it must not be used for paper results.

The default scripts/train_airs_semantic.py model enables all three paper modules:

- RDFF before the image encoder;
- DELRA on Q/K/V in every attention block;
- G-MoSE after the MLP in every Transformer block.

The default training policy freezes pretrained SAM3 weights and trains RDFF, DELRA, G-MoSE, and the semantic head. Potsdam and Vaihingen must be trained separately because the paper reports separate runs and test results. The paper does not specify a segmentation loss, so this script retains cross-entropy plus multiclass Dice as an implementation choice. Reported metrics are OA, mIoU, and mF1.

The paper's settings are 100 epochs, batch size 2, AdamW at learning rate 0.0006 and weight decay 0.01, with warm-up and cosine decay. Since the paper does not specify warm-up duration, this script uses 5 warm-up epochs. It applies synchronized horizontal/vertical flips and right-angle rotations to RGB, DSM, and masks. The segmentation head predicts all six labels, while OA, mIoU, and mF1 follow the paper's five reported classes and exclude clutter/background pixels from scoring. A pretrained SAM3 checkpoint is required; the script also verifies that the checkpoint contains the expected visual-encoder weights.

Run from this repository directory:

    pip install -e .
    python scripts/prepare_airs_dataset.py --data-root /path/to/isprs-data
    python scripts/train_airs_semantic.py --data-root /path/to/processed_rgb_dsm --dataset potsdam --checkpoint /path/to/sam3.pt --output-dir gasam3_potsdam
    python scripts/train_airs_semantic.py --data-root /path/to/processed_rgb_dsm --dataset vaihingen --checkpoint /path/to/sam3.pt --output-dir gasam3_vaihingen

For a smoke test, use a prepared small dataset, --device cpu --resize 224, and set --max-train-samples, --max-val-samples, and --epochs 1. This is a software check, not a paper evaluation.
