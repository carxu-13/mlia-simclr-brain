## Requirements
 
- Python 3.12 recommended
- `torch`, `torchvision`, `numpy`, `scikit-learn`, `matplotlib`, `joblib`
- `mmengine`.
 
---
 
## Running the Pipeline

After placing the data and pretrained checkpoint as described below, run `python run_all.py` to run the split check, both probes, fine-tuning, and validation/test comparisons in order (full training takes time). For a quick output without retraining, run `python run_all.py --results-only` to recompute metrics from the saved predictions; both commands print scores and save tables and plots in `outputs/run_results/`.

To run the same pipeline notebook by notebook, run the following steps in order. (Run everything from the repository root (notebooks also work from inside `notebooks)).
 
### Step 1: Find files and create the split
 
1. Put all of the data (brain_train_image_final.npy, brain_train_label.npy, brain_test_label.npy, and brain_test_image_final.npy) in a `/data` folder if not already present.
2. Run **`01_find_files.ipynb`**.
 
This will locate and inspect the data as well as create the train/validation split (80/20, seed 42) used in future steps. 
 
### Step 2: Pretrained encoder check and linear probe
 
1. Create a `/checkpoints` folder if not already present.
2. Download the pretrained SimCLR model into it:
   [simclr_resnet50_16xb256-coslr-200e_in1k](https://download.openmmlab.com/mmselfsup/1.x/simclr/simclr_resnet50_16xb256-coslr-200e_in1k/simclr_resnet50_16xb256-coslr-200e_in1k_20220825-4d9cce50.pth)
   (source: the [MMPretrain SimCLR page](https://mmpretrain.readthedocs.io/en/latest/papers/simclr.html), "Pretrained models" table).
   Save it as `checkpoints/simclr_resnet50_openmmlab_200e.pth` if not already present.
3. Run **`02_check_simclr_checkpoint.ipynb`**.
 
This converts the checkpoint to a weights-only file, loads the encoder, extracts features, trains the linear probe on the encoder, and saves the pretrained validation results.
 
### Step 3: Fine-tune the encoder
 
Run the fine-tuning script: 
 
```bash
python finetune.py --check    # optional: validate files without training
python finetune.py --smoke    # optional: 1-epoch test, not a real result
python finetune.py            # full run of FT-1, FT-2, FT-3
```

This writes the selected encoder and its settings to `outputs/finetuning/`.
 
### Step 4: Probe the adapted (fine-tuned) encoder
 
1. Move these two files from `/outputs/finetuning` into `/checkpoints`:
   - `best_encoder.pth`
   - `best_encoder_settings.json`
2. Run **`03_probe_adapted_encoder.ipynb`**.
 
This freezes the fine-tuned encoder, extracts features, and trains and evaluates a fresh linear probe on the adapted encoder. The notebook verifies the encoder, data, and split against the hashes recorded during fine-tuning.
 
### Step 5: Compare pretrained vs. adapted (validation)
 
Run **`04_compare_encoders.ipynb`**.
 
This compares the pretrained and adapted encoders on the validation split held out from the training data: metric differences, confusion matrices, ROC curves, and per-sample outcomes (`both_correct`, `corrected`, `regressed`, `both_wrong`).
 
### Step 6: Test-set inference
 
Run **`05_test_inference.ipynb`**.
 
This runs inference on the test set for **both** encoders, each with its own saved linear probe, and compares them. Nothing is refit on test data.

--- 
## Outputs
All outputs are written to their respective folders in `/outputs`. 
 