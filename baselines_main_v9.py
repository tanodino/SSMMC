# baselines_main_v9.py -- copy of baselines_main_v8.py (left unchanged). ONLY change (2026-12-11): the DataLoaders use num_workers=0 instead of 6
# (no persistent_workers / prefetch_factor), same fix as baselines_main_v7.py: on Jean Zay the worker processes of EUROSAT
# exceeded the job memory and segfaulted (sifc_EUROSAT_5_1 / 5_4, 2026-12-10). Same computation, same output folder (FC_SIMCLRINIT).
# baselines_main_v8.py -- copy of baselines_main_v6.py (left unchanged). ONLY change (agreed with the author 2026-12-09, extension of the
# same-initialization table with a standard SimCLR initialization): the two ViT encoders start from the per-modality
# SimCLR encoders (<DS>/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth = our pretraining recipe and budget WITHOUT the
# cross-modal term L3, simclr_init.py) instead of our cross-modal encoders. Output: <DS>/FC_SIMCLRINIT (or SF_SIMCLRINIT)/<perc>_<run>.pth (Semi-ViT stage 2)
"""baselines_main_v5.py -- copy of baselines_main_v4.py (left untouched), Semi-ViT stage 2 (agreed 2026-11-22):
supervised SF/FC baseline whose two ViT-S encoders start from the per-modality MAE encoders (mae_pretrain.py,
<DS>/MAE/<MOD>_encoder.pth), same recipe as v4 (encoders lr 5e-6, heads 1e-4, weight decay 1e-4). Everything else
unchanged.  Output: <DS>/<SF|FC>_MAE/<perc>_<run>.pth   Usage: python baselines_main_v5.py SUNRGBD_STD RGB DEPTH 5 0 SF
"""
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
import numpy as np
from model import ViTEncoder
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingWarmRestarts
import time
import sys
from torch.utils.data import TensorDataset, DataLoader
from simclr_init import load_simclr_encoders   # v8
from functions import evaluation, weak_augment_pair, strong_augment_pair, MOMENTUM_EMA, cumulate_EMA, WARM_UP_EPOCH_EMA, EPOCHS, load_pretrained_encoders, freeze_pretrained_encoders
import random
import bitsandbytes as bnb
#from torch.amp import GradScaler, autocast
from torch.cuda.amp import GradScaler, autocast
from torch.utils.checkpoint import checkpoint
import os
import warnings
from model import SFFCConfig, ScoreFusion, FusionConcat
import time
from sklearn.metrics import f1_score
import copy

#warnings.filterwarnings("ignore", category=FutureWarning, module="torch.cuda.amp")
warnings.filterwarnings("ignore")

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True




if __name__ == "__main__":
    batch_size = 16
    dataset_path = sys.argv[1]
    first_prefix = sys.argv[2]
    second_prefix = sys.argv[3]
    perc = sys.argv[4]
    run_id = sys.argv[5]
    sf_or_fc = sys.argv[6] # SF = score fusion / FC = Feature Concat
    print(sys.argv)
    
    first_data = np.load("%s/%s_data_normalized.npy"%(dataset_path, first_prefix) )
    second_data = np.load("%s/%s_data_normalized.npy"%(dataset_path, second_prefix) )
    full_labels = np.load("%s/labels.npy"%dataset_path)
    train_idx = np.load("%s/train_idx.npy"%dataset_path)
    labelled_idx = np.load("%s/labelled_samples_%s_%s.npy"%(dataset_path, perc, run_id))
    
    full_train_idx = np.arange(len(train_idx))
    unlabelled_idx = np.setdiff1d(full_train_idx, labelled_idx)
    
    f_lab_data_train = first_data[train_idx][labelled_idx]
    s_lab_data_train = second_data[train_idx][labelled_idx]
    f_unlab_data_train = first_data[train_idx][unlabelled_idx]
    s_unlab_data_train = second_data[train_idx][unlabelled_idx]

    labels = full_labels[train_idx][labelled_idx]

    print("f_lab_data_train %d"%len(f_lab_data_train))
    print("f_unlab_data_train %d"%len(f_unlab_data_train))

    n_classes = len(np.unique(labels))

    dir_name = dataset_path + "/%s_SIMCLRINIT"%sf_or_fc   # v8
    
    os.makedirs(dir_name, exist_ok=True)
    output_file = dir_name+"/%s_%s.pth"%(perc, run_id)

    #batch_size = pretraining_batch_size
    print("batch_size %d"%batch_size)

    ########## TEST DATA ##########
    test_idx = np.setdiff1d(np.arange(full_labels.shape[0]), train_idx)
    f_data_test = first_data[test_idx]
    s_data_test = second_data[test_idx]
    labels_test = full_labels[test_idx]

    x_tensor_f_test = torch.tensor(f_data_test, dtype=torch.float32)
    x_tensor_s_test = torch.tensor(s_data_test, dtype=torch.float32)
    y_tensor_test = torch.tensor(labels_test, dtype=torch.int64)
    test_dataset = TensorDataset(x_tensor_f_test, x_tensor_s_test, y_tensor_test)
    dataloader_test = DataLoader(test_dataset, shuffle=False, batch_size=batch_size*8, 
        num_workers=0,           # parallel CPU data loading
        pin_memory=True,         # faster CPU→GPU transfer
        drop_last=False
    )
    ########## TEST DATA ##########
    print("TEST DATA built")
    sys.stdout.flush()

    x_tensor_f_lab = torch.tensor(f_lab_data_train, dtype=torch.float32)
    x_tensor_s_lab = torch.tensor(s_lab_data_train, dtype=torch.float32)
    y_tensor = torch.tensor(labels, dtype=torch.int64)
    lab_dataset = TensorDataset(x_tensor_f_lab, x_tensor_s_lab, y_tensor)
    
    x_tensor_f_unl = torch.tensor(f_unlab_data_train, dtype=torch.float32)
    x_tensor_s_unl = torch.tensor(s_unlab_data_train, dtype=torch.float32)
    unl_dataset = TensorDataset(x_tensor_f_unl, x_tensor_s_unl)

    dataloader_lab_train = DataLoader(lab_dataset, shuffle=True, batch_size=batch_size, 
        num_workers=0,           # parallel CPU data loading
        pin_memory=True,         # faster CPU→GPU transfer
        drop_last=False
    )

    dataloader_unl_train = DataLoader(unl_dataset, shuffle=True, batch_size=batch_size*8, 
        num_workers=0,           # parallel CPU data loading
        pin_memory=True,         # faster CPU→GPU transfer
        drop_last=True
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("all dataloader built")
    sys.stdout.flush()

    config = SFFCConfig(
        img_size_m1 = f_lab_data_train.shape[2], img_size_m2 = s_lab_data_train.shape[2], 
        patch_size_m1 = 8, patch_size_m2 = 8, 
        in_chans_m1 = f_lab_data_train.shape[1], in_chans_m2 = s_lab_data_train.shape[1], 
        num_classes=n_classes, hidden_dim=256, dropout=0.1
    )

    if sf_or_fc == "SF":
        model = ScoreFusion(config).to(device)
        loss_fn = nn.NLLLoss()
    elif sf_or_fc == "FC":
        model = FusionConcat(config).to(device)
        loss_fn = nn.CrossEntropyLoss() #MSCLoss(config)
    else:
        print("NO METHOD DEFINED")
        exit(0)

    load_simclr_encoders(model, dataset_path, first_prefix, second_prefix, device)   # v8
    
    model.compile()

    

    # v4: differential lr (existing pretrained-encoder recipe of baselines_main.py): encoders 5e-6, heads 1e-4, wd 1e-4
    special_params, normal_params = [], []
    for name, param in model.named_parameters():
        (special_params if ("modality_1_encoder" in name or "modality_2_encoder" in name) else normal_params).append(param)
    optimizer = torch.optim.AdamW([{"params": normal_params, "lr": 1e-4}, {"params": special_params, "lr": 5e-6}], weight_decay=1e-4)

    scaler = GradScaler()
    print("model created and compiled")
    sys.stdout.flush()

    #for epoch in range(start_epoch, max_num_epochs):
    step = 0
    ema_weights = None
    for epoch in range(EPOCHS):
    #for epoch in range(1000):
        #for f_batch, s_batch, y_batch in dataloader_lab_train:
        start_time = time.time()
        total_loss = torch.zeros((), device=device) 
        n_batches = 0
        for f_batch, s_batch, y_batch in dataloader_lab_train:           

            model.train()
            optimizer.zero_grad(set_to_none=True)
            f_batch = f_batch.to(device, non_blocking=True)
            s_batch = s_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            
            with autocast():
                pred = model(f_batch, s_batch)
                if sf_or_fc == "SF":
                    loss = loss_fn(torch.log(pred.clamp(min=1e-8)), y_batch)
                else:
                    loss = loss_fn(pred, y_batch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.detach()
            n_batches += 1

        elapsed_time = time.time() - start_time

        if epoch >= WARM_UP_EPOCH_EMA:
            ema_weights = cumulate_EMA(model, ema_weights, MOMENTUM_EMA)
            current_state_dict = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_weights)
            predictions, test_labels = evaluation(model, dataloader_test, device)    
            model.load_state_dict(current_state_dict)
        else:
            predictions, test_labels = evaluation(model, dataloader_test, device)

        f1_val = f1_score(test_labels, predictions, average="weighted")

        total_loss = total_loss.item()  

        if epoch % 5 == 0:
            print(f"epoch {epoch} "
                f"total={np.mean(total_loss / max(n_batches, 1)):.4f} "
                f"elapsed_time={elapsed_time:.2f} "
                f"F1-score={(f1_val * 100):.2f}")
            sys.stdout.flush()
    
    model.load_state_dict(ema_weights)
    torch.save(model.state_dict(), output_file)