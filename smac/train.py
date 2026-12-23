"""Fit the seven-system reference model with one valid examination per person."""
import argparse
import copy
import random

import numpy as np
import pandas as pd
import torch

from .model import ReferenceClock, age_loss
from .prepare import baseline, fit_preprocessing, private_directory, read_split, transform

SEEDS = (20260914, 20260915, 20260916)
# Initial learning rate and weight decay. The middle pair was used in the study.
CANDIDATES = ((0.0005, 0.001), (0.001, 0.001), (0.001, 0.003))


@torch.inference_mode()
def validation_mae(model, inputs, target, prep):
    model.eval()
    parts = []
    for start in range(0, len(target), 512):
        pred, _, _ = model(*(v[start:start + 512] for v in inputs))
        parts.append(pred.numpy())
    values = np.concatenate(parts) * prep["age_std"] + prep["age_mean"]
    return float(np.abs(values - target).mean())


def fit(train, validation, seed=SEEDS[0], ablation="full", epochs=70, config=1):
    first, val = baseline(train[0]), baseline(validation[0])
    if set(first.patient_key) & set(val.patient_key):
        raise ValueError("Participant overlap between training and validation.")
    if epochs < 1:
        raise ValueError("At least one epoch is required.")
    prep = fit_preprocessing(first)
    inputs = tuple(map(torch.from_numpy, transform(first, train[1], prep)))
    val_inputs = tuple(map(torch.from_numpy, transform(val, validation[1], prep)))
    target = torch.from_numpy(first.age.to_numpy(dtype=np.float32))
    target = (target - prep["age_mean"]) / prep["age_std"]
    val_age = val.age.to_numpy(dtype=np.float32)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ReferenceClock("multisystem", prep)
    model.ablation = ablation
    lr, wd = CANDIDATES[config]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, patience=4, factor=0.5, min_lr=1e-5
    )
    best, stale, history = float("inf"), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(first)).split(256):
            p, s, aux = model(*(v[ids] for v in inputs))
            loss = age_loss(p, s, aux, target[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
        score = validation_mae(model, val_inputs, val_age, prep)
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite validation MAE.")
        history.append(dict(epoch=epoch, validation_MAE=score, lr=opt.param_groups[0]["lr"]))
        if score < best:
            best, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        scheduler.step(score)
        if stale >= 10:
            break
    checkpoint = dict(name="multisystem", ablation=ablation, seed=seed, state_dict=best_state,
                      preprocessing=prep, best_epoch=best_epoch, epochs_run=epoch,
                      validation_MAE=best, learning_rate=lr, weight_decay=wd)
    return checkpoint, pd.DataFrame(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "validation"):
        parser.add_argument("--" + key, nargs=2, metavar=("CSV", "NPY"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--ablation", default="full",
                        choices=["full", "no_text", "no_shared_specific"])
    parser.add_argument("--config", type=int, default=1, choices=range(len(CANDIDATES)))
    parser.add_argument("--epochs", type=int, default=70)
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = private_directory(args.out)
    name = f"{args.ablation}_{args.seed}"
    if args.config != 1:
        name += f"_config{args.config}"
    no_text = args.ablation == "no_text"
    ck, history = fit(read_split(args.train, no_text), read_split(args.validation, no_text),
                      args.seed, args.ablation, args.epochs, args.config)
    torch.save(ck, out / f"{name}.pt")
    history.to_csv(out / f"{name}_history.csv", index=False)
    print(f"Selected epoch {ck['best_epoch']} by validation MAE.")


if __name__ == "__main__":
    main()
