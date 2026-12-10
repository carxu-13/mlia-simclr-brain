import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def run_notebook(name):
    path = ROOT / 'notebooks' / name
    notebook = json.loads(path.read_text())
    code = '\n\n'.join(''.join(cell['source']) for cell in notebook['cells']
                       if cell['cell_type'] == 'code')
    print(f'Running {name}', flush=True)
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)


def run_pipeline():
    files = ['brain_train_image_final.npy', 'brain_train_label.npy',
             'brain_test_image_final.npy', 'brain_test_label.npy']
    missing = [str(ROOT / 'data' / name) for name in files
               if not (ROOT / 'data' / name).is_file()]
    checkpoint = ROOT / 'checkpoints/simclr_resnet50_openmmlab_200e_weights_only.pth'
    original = ROOT / 'checkpoints/simclr_resnet50_openmmlab_200e.pth'
    if not checkpoint.is_file() and not original.is_file():
        missing.append(str(original))
    if missing:
        raise FileNotFoundError('Add the files listed in INSTRUCTIONS.md first:\n' + '\n'.join(missing))

    import numpy as np
    import torch
    from evaluation.split import reproduce

    split_path = ROOT / 'splits/train_val_seed42.npz'
    split = reproduce(np.load(ROOT / 'data/brain_train_label.npy', allow_pickle=False))
    if split_path.exists():
        with np.load(split_path, allow_pickle=False) as saved:
            for key in ('train_idx', 'val_idx', 'labels'):
                if key not in saved or not np.array_equal(saved[key], split[key]):
                    raise ValueError(f'Shared split differs in {key}')
    else:
        split_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(split_path, **split)

    if not checkpoint.exists():
        print('Converting the OpenMMLab checkpoint', flush=True)
        weights = torch.load(original, map_location='cpu', weights_only=False)
        torch.save(weights['state_dict'], checkpoint)

    run_notebook('02_check_simclr_checkpoint.ipynb')
    training_output = f'finetuning_run_{time.time_ns()}'
    subprocess.run([sys.executable, str(ROOT / 'finetune.py'), '--output', training_output],
                   cwd=ROOT, check=True)
    for name in ('best_encoder.pth', 'best_encoder_settings.json'):
        shutil.copyfile(ROOT / 'outputs' / training_output / name, ROOT / 'checkpoints' / name)
    for name in ('03_probe_adapted_encoder.ipynb', '04_compare_encoders.ipynb',
                 '05_test_inference.ipynb'):
        run_notebook(name)


def show_results(saved):
    from evaluation.core import load_predictions
    from evaluation.reports import export_comparison

    for split in ('validation', 'test'):
        baseline = load_predictions(ROOT / f'outputs/pretrained_{split}/predictions.npz')
        adapted = load_predictions(ROOT / f'outputs/adapted_{split}/predictions.npz')
        folder = ROOT / 'outputs/run_results' / split
        export_comparison(baseline, adapted, folder)
        print(f'\n{split.title()} results' + (' (saved predictions)' if saved else ''))
        for name in ('pretrained', 'adapted'):
            metrics = json.loads((folder / name / 'metrics.json').read_text())['metrics']
            print(f'{name}: accuracy={metrics["accuracy"]:.4f}, '
                  f'macro F1={metrics["macro_f1"]:.4f}, AUROC={metrics["macro_auroc_ovr"]:.4f}')
        print(f'Tables and plots: {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-only', action='store_true',
                        help='Recompute reports from saved predictions without training or inference')
    args = parser.parse_args()
    os.environ.setdefault('MPLBACKEND', 'Agg')
    try:
        if not args.results_only:
            run_pipeline()
        show_results(args.results_only)
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
