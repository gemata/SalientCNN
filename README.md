# End-to-End Salient Object Detection (SOD) Project

This repository implements an end-to-end Salient Object Detection pipeline from scratch using PyTorch:

- Custom dataset loading and preprocessing
- Data augmentation (horizontal flip, random crop, brightness)
- Encoder-decoder CNN model (no pre-trained backbone)
- Full training loop with validation logging
- Checkpoint save + automatic resume support
- Evaluation metrics and visualization
- Streamlit demo app for inference

## Project Structure

- `data_loader.py`: dataset loading, preprocessing, augmentation, DataLoaders
- `sod_model.py`: CNN encoder-decoder architecture
- `train.py`: training + validation, early stopping, checkpointing, resume
- `evaluate.py`: test metrics and sample prediction visualization
- `app.py`: interactive demo (image upload -> saliency prediction)
- `utils.py`: metrics, seed setup, checkpoint utilities
- `requirements.txt`: dependencies

## Dataset Format

Use DUTS with this folder structure:

```text
raw_data/
  DUTS-TR/
    images/
    masks/
  DUTS-TE/
    images/
    masks/
```

The scripts match files by stem name (for example `ILSVRC2012_test_00000001.jpg` and `ILSVRC2012_test_00000001.png`), then apply a required random split:

- Train 70%
- Validation 15%
- Test 15%

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --image_size 128 --epochs 15 --batch_size 8 --resume
```

Default path behavior:

- `--data_root` defaults to `raw_data`
- `--tr_subdir` defaults to `DUTS-TR`
- `--te_subdir` defaults to `DUTS-TE`
- `--images_subdir` defaults to `images`
- `--masks_subdir` defaults to `masks`

Default behavior:

- Uses DUTS-TR + DUTS-TE pairs, then splits into Train 70% / Val 15% / Test 15%
- Optimizer: Adam (`lr=1e-3`)
- Loss: `BCE + 0.5 * (1 - IoU)`
- Epochs: 15 (default)
- Early stopping patience: 15 epochs
- Saves checkpoints in `checkpoints/`:
  - `last.pt` (latest)
  - `best.pt` (best validation loss)
  - `data_split.json` (saved train/val/test split used later by `evaluate.py`)

## Evaluate

```bash
python evaluate.py --checkpoint "checkpoints/best.pt"
```

Default behavior:

- Uses the exact test split from `checkpoints/data_split.json`
- Falls back to a deterministic 70/15/15 split only if the split file is missing

Evaluation outputs:

- IoU
- Precision
- Recall
- F1-score
- MAE (optional metric)
- `outputs/sample_predictions.png` (Input, Ground Truth, Prediction, Overlay)
- `outputs/metrics.txt`

## Demo (Streamlit)

```bash
streamlit run app.py
```

Upload an image to get:

- Predicted saliency mask
- Overlay (prediction + input image)
- Inference time per image

## Experiments and Improvements

Run predefined baseline vs improved experiments:

```bash
python experiments.py
```

This creates:

- `runs/experiment_results.csv` (baseline vs improved table)
- per-experiment checkpoints and evaluation visuals under `runs/`

Expected `runs/` structure:

```text
runs/
  experiment_results.csv
  baseline/
    checkpoints/
      best.pt
      last.pt
      data_split.json
      train_log.csv
    outputs/
      metrics.txt
      sample_predictions.png
  improved_lr/
    checkpoints/
    outputs/
  improved_resolution/
    checkpoints/
    outputs/
```

## Notes for Report and Presentation

Suggested experiment improvements:

1. Add dropout or batch normalization layers
2. Deeper encoder channels
3. Stronger augmentations
4. Learning-rate scheduling

Compare baseline vs improved model in a table and include sample visual outputs.
