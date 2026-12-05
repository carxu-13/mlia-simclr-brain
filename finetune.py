"""Run from repository root. Supervised adaptation, not final linear probing."""
import argparse
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet50
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
SPLIT = ROOT / 'splits/train_val_seed42.npz'
OTHER_SPLIT = ROOT / 'data/seed/train_val_seed42.npz'
CHECKPOINT = ROOT / 'checkpoints/simclr_resnet50_openmmlab_200e_weights_only.pth'
CONFIGS = {'FT-1': (1e-5, False), 'FT-2': (1e-4, False), 'FT-3': (1e-4, True)}
PREPROCESSING = 'bilinear224_antialias_repeat3_checkpoint_mean_std_div255'

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

def preprocess_mri(batch, mean, std):
    batch = torch.as_tensor(batch, dtype=torch.float32).unsqueeze(1)
    batch = F.interpolate(batch, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
    return (batch.repeat(1, 3, 1, 1) - mean) / std

def make_encoder(weights):
    encoder = resnet50(weights=None)
    encoder.fc = nn.Identity()
    encoder.load_state_dict({k.removeprefix('backbone.'): v for k,v in weights.items() if k.startswith('backbone.')}, strict=True)
    return encoder

def load_adapted_encoder(path, device='cpu'):
    encoder = resnet50(weights=None)
    encoder.fc = nn.Identity()
    encoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return encoder.requires_grad_(False).eval().to(device)

def load_data():
    images = np.load(DATA/'brain_train_image_final.npy', allow_pickle=False)
    labels = np.load(DATA/'brain_train_label.npy', allow_pickle=False)
    y = labels.argmax(axis=1) if labels.ndim == 2 and labels.shape[1] == 3 else labels.reshape(-1)
    assert set(np.unique(y)) == {0,1,2}
    with np.load(SPLIT, allow_pickle=False) as s:
        tr, va = s['train_idx'], s['val_idx']
        assert np.array_equal(y, s['labels']), 'Labels differ from shared split'
        if OTHER_SPLIT.exists():
            with np.load(OTHER_SPLIT, allow_pickle=False) as other:
                for key in ('train_idx', 'val_idx', 'labels'):
                    if key not in other or not np.array_equal(s[key], other[key]):
                        raise ValueError(f'Split copies differ in {key}; confirm with Caroline before training.')
    assert images.ndim == 4 and images.shape[1] == 2 and len(images) == len(y)
    assert tr.dtype.kind in 'iu' and va.dtype.kind in 'iu' and tr.ndim == va.ndim == 1
    assert np.array_equal(np.sort(np.concatenate([tr,va])), np.arange(len(y))), 'Split must be disjoint and exhaustive'
    assert set(y[tr]) == set(y[va]) == {0,1,2}
    x = images[:,1]
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    def subset(idx):
        return TensorDataset(torch.tensor(x[idx], dtype=torch.float32), torch.tensor(y[idx], dtype=torch.long))
    return subset(tr), subset(va)

def epoch_pass(encoder, head, loader, mean, std, device, optimizer=None, partial=False):
    training = optimizer is not None
    encoder.train(training); head.train(training)
    if training and partial:
        # Freeze earlier BatchNorm running statistics as well as parameters.
        encoder.eval(); encoder.layer4.train()
    total = 0.; ys = []; ps = []
    with torch.set_grad_enabled(training):
        for raw, y in loader:
            x = preprocess_mri(raw, mean, std).to(device); y = y.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            logits = head(encoder(x))
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            if training: loss.backward(); optimizer.step()
            total += loss.item()*len(y)
            ys.append(y.detach().cpu().numpy()); ps.append(logits.detach().softmax(1).cpu().numpy())
    y = np.concatenate(ys); p = np.concatenate(ps); pred = p.argmax(1)
    return {'loss':total/len(y), 'accuracy':float(accuracy_score(y,pred)), 'macro_f1':float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)), 'macro_auroc':float(roc_auc_score(y,p,labels=[0,1,2],multi_class='ovr',average='macro'))}

def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')

def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def run(args):
    out = ROOT/'outputs'/args.output
    if out.exists():
        raise FileExistsError(f'{out} already exists; choose --output with a new name.')
    checkpoint = CHECKPOINT
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    mean = weights['data_preprocessor.mean'].reshape(1,3,1,1)/255.0
    std = weights['data_preprocessor.std'].reshape(1,3,1,1)/255.0
    train, val = load_data()
    device = torch.device(args.device if args.device != 'auto' else 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Device: {device}; train={len(train)}, val={len(val)}', flush=True)
    out.mkdir(parents=True, exist_ok=False)
    common = {'seed':42,'batch_size':args.batch_size,'epochs':args.epochs,'optimizer':'AdamW','weight_decay':1e-4,'classifier_lr':1e-3,'loss':'cross_entropy','selection_metric':'validation_macro_f1_temporary_head','image_slot':1,'preprocessing_id':PREPROCESSING,'mean':mean.flatten().tolist(),'std':std.flatten().tolist(),'class_order':[0,1,2],'checkpoint_sha256':sha(checkpoint),'split_sha256':sha(SPLIT),'images_sha256':sha(DATA/'brain_train_image_final.npy'),'labels_sha256':sha(DATA/'brain_train_label.npy'),'torch_version':str(torch.__version__),'device':str(device),'smoke_test':args.smoke}
    summaries = []
    for name in args.configs:
        seed_all(42)
        lr, partial = CONFIGS[name]
        folder = out/name; folder.mkdir()
        encoder = make_encoder(weights)
        encoder.requires_grad_(not partial)
        if partial: encoder.layer4.requires_grad_(True)
        head = nn.Linear(2048,3)
        encoder.to(device); head.to(device)
        opt = torch.optim.AdamW([{'params':[p for p in encoder.parameters() if p.requires_grad],'lr':lr},{'params':head.parameters(),'lr':1e-3}],weight_decay=1e-4)
        train_loader = DataLoader(train,batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(42))
        val_loader = DataLoader(val,batch_size=args.batch_size,shuffle=False)
        history=[]; best=None
        for epoch in range(1,args.epochs+1):
            tr = epoch_pass(encoder,head,train_loader,mean,std,device,opt,partial)
            va = epoch_pass(encoder,head,val_loader,mean,std,device)
            row={'epoch':epoch,**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:v for k,v in va.items()}}
            history.append(row); write_csv(folder/'history.csv',history)
            print(f'{name} epoch {epoch}: train loss={tr["loss"]:.4f} val loss={va["loss"]:.4f} val F1={va["macro_f1"]:.4f}',flush=True)
            if best is None or va['macro_f1'] > best['val_macro_f1']:
                best=row.copy()
                torch.save({k:v.detach().cpu() for k,v in encoder.state_dict().items()},folder/'encoder.pth')
        summary={'configuration':name,'encoder_lr':lr,'trainable_encoder_layers':'layer4 only' if partial else 'all','trainable_encoder_parameters':sum(p.numel() for p in encoder.parameters() if p.requires_grad),**best}
        save_json(folder/'settings.json',{**common,**summary})
        summaries.append(summary)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,key in zip(axes,['loss','macro_f1']):
            for subset in ['train','val']: ax.plot([r['epoch'] for r in history],[r[subset+'_'+key] for r in history],label=subset)
            ax.set(xlabel='Epoch',ylabel=key,title=name+' '+key); ax.legend()
        fig.tight_layout(); fig.savefig(folder/'curves.png',dpi=160); plt.close(fig)
    write_csv(out/'comparison.csv',summaries)
    best=max(summaries,key=lambda s:s['val_macro_f1'])
    shutil.copyfile(out/best['configuration']/'encoder.pth',out/'best_encoder.pth')
    save_json(out/'best_encoder_settings.json',{**common,**best,'encoder_sha256':sha(out/'best_encoder.pth')})
    model=load_adapted_encoder(out/'best_encoder.pth',device)
    with torch.inference_mode():
        x,_=val[0]; features=model(preprocess_mri(x.unsqueeze(0),mean,std).to(device))
        assert features.shape==(1,2048) and torch.isfinite(features).all()
    print('Selected:',best['configuration'],'; files:',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--configs',nargs='+',choices=CONFIGS,default=list(CONFIGS))
    p.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    p.add_argument('--output',default='finetuning')
    p.add_argument('--check',action='store_true',help='Validate files and checkpoint without training')
    p.add_argument('--smoke',action='store_true',help='One epoch of FT-1; not final results')
    a=p.parse_args()
    if a.smoke:
        a.epochs=1; a.configs=['FT-1']
        if a.output == 'finetuning': a.output='finetuning_smoke'
    if a.epochs<1 or a.batch_size<2 or len(set(a.configs))!=len(a.configs): p.error('Invalid training settings')
    if a.check:
        train, val = load_data()
        weights = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        encoder = make_encoder(weights).eval()
        mean = weights['data_preprocessor.mean'].reshape(1,3,1,1)/255.0
        std = weights['data_preprocessor.std'].reshape(1,3,1,1)/255.0
        with torch.inference_mode():
            x, _ = train[0]
            features = encoder(preprocess_mri(x.unsqueeze(0), mean, std))
            assert features.shape == (1,2048) and torch.isfinite(features).all()
        print(f'Checks passed: train={len(train)}, val={len(val)}, features={tuple(features.shape)}')
    else:
        run(a)
