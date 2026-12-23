"""
Staged fine-tuning of Conformer-CTC-Small + NeMo-SLURP Transformer decoder.

  epochs [0, stage1)        encoder fully frozen      -> bridge + decoder learn   (lr 3e-4)
  epochs [stage1, stage2)   + last Conformer block     (lr 1e-5, own warm-up + cosine)
  epochs [stage2, end)      + 2 blocks below it        (lr 2e-6, own warm-up + cosine)

Frozen blocks are kept in eval() so BatchNorm statistics and dropout of the
pretrained encoder never change. Once encoder blocks train, a small auxiliary
CTC loss through the *frozen* pretrained CTC head keeps them close to ASR.

  python train.py --train data/train_all_slu.json --val data/devel_slu.json
"""
import argparse
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import SLUConfig
from data import SemanticsTokenizer, SLUDataset, build_tokenizer, make_collate
from model import ConformerSLU
from semantics import SLUMetrics


# ----------------------------------------------------------------------------- schedules
def cosine(progress, floor):
    progress = min(max(progress, 0.0), 1.0)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def make_lambda(start_step, warmup, total, floor):
    def f(step):
        if step < start_step:
            return 0.0
        s = step - start_step
        if s < warmup:
            return (s + 1) / warmup
        return cosine((s - warmup) / max(1, total - start_step - warmup), floor)
    return f


def stage_for_epoch(cfg, epoch):
    return 0 if epoch < cfg.stage1_epoch else (1 if epoch < cfg.stage2_epoch else 2)


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, loader, tok, device, max_batches=None):
    model.eval()
    metrics, tot_loss, n_tok = SLUMetrics(), 0.0, 0
    for i, (audio, al, sem, sl, *_rest) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        sem_str = _rest[2]
        audio, al, sem, sl = audio.to(device), al.to(device), sem.to(device), sl.to(device)
        lp, _, _ = model(audio, al, sem, sl)
        tgt = sem[:, 1:]
        loss = F.nll_loss(lp.reshape(-1, lp.size(-1)), tgt.reshape(-1), ignore_index=tok.pad_id, reduction="sum")
        tot_loss += float(loss)
        n_tok += int((tgt != tok.pad_id).sum())
        hyps = model.greedy(audio, al, max_len=200)
        metrics.update([tok.decode(h[0]) for h in hyps], sem_str)
    out = metrics.compute()
    out["val_loss"] = tot_loss / max(n_tok, 1)
    return out


# ----------------------------------------------------------------------------- main
def run(cfg: SLUConfig, asr_model=None, max_steps_per_epoch=None, max_val_batches=None):
    torch.manual_seed(cfg.seed); random.seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.out_dir, exist_ok=True)

    if not os.path.exists(cfg.tokenizer_model):
        print("training semantics tokenizer ...")
        cfg.tokenizer_model = build_tokenizer([cfg.train_manifest], os.path.dirname(cfg.tokenizer_model) or ".",
                                              cfg.vocab_size)
    tok = SemanticsTokenizer(cfg.tokenizer_model)
    print(f"semantics vocab = {tok.vocab_size}")

    model = ConformerSLU(cfg, tok.vocab_size, tok.pad_id, tok.bos_id, tok.eos_id, asr_model=asr_model).to(device)
    n_dec = sum(p.numel() for g in model.param_groups()[:1] for p in g)
    print(f"encoder layers = {model.n_enc_layers}, decoder(+bridge) params = {n_dec/1e6:.1f}M")

    asr_tok = model._asr_tokenizer if cfg.ctc_aux_weight > 0 else None
    collate = make_collate(tok.pad_id)
    tr_ds = SLUDataset(cfg.train_manifest, tok, asr_tok, cfg.sample_rate, cfg.max_duration, cfg.min_duration)
    va_ds = SLUDataset(cfg.val_manifest, tok, asr_tok, cfg.sample_rate, 1e9, 0.0)
    tr_dl = DataLoader(tr_ds, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, collate_fn=collate,
                       drop_last=True, pin_memory=device.type == "cuda")
    va_dl = DataLoader(va_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=collate)

    spe = min(len(tr_dl), max_steps_per_epoch or len(tr_dl))
    total = cfg.max_epochs * spe
    g_dec, g_last, g_extra = model.param_groups()
    opt = torch.optim.AdamW(
        [{"params": g_dec, "lr": cfg.decoder_lr, "name": "decoder"},
         {"params": g_last, "lr": cfg.last_layer_lr, "name": "enc_last"},
         {"params": g_extra, "lr": cfg.extra_layers_lr, "name": "enc_extra"}],
        betas=cfg.betas, weight_decay=cfg.weight_decay)
    floor = cfg.min_lr_ratio
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [
        make_lambda(0, cfg.warmup_steps, total, floor),
        make_lambda(cfg.stage1_epoch * spe, cfg.encoder_warmup_steps, total, floor),
        make_lambda(cfg.stage2_epoch * spe, cfg.encoder_warmup_steps, total, floor),
    ])
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, step = -1.0, 0
    for epoch in range(cfg.max_epochs):
        stage = stage_for_epoch(cfg, epoch)
        if stage != model.stage:
            model.set_stage(stage)
            print(f"==> epoch {epoch}: stage {stage}, trainable encoder blocks {model.trainable_enc_layers}")
        model.train()
        run_loss = run_ctc = 0.0
        for i, (audio, al, sem, sl, tr, tl, _, _) in enumerate(tr_dl):
            if i >= spe:
                break
            audio, al, sem, sl = audio.to(device), al.to(device), sem.to(device), sl.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                lp, enc, enc_len = model(audio, al, sem, sl)
                loss = F.nll_loss(lp.reshape(-1, lp.size(-1)), sem[:, 1:].reshape(-1), ignore_index=tok.pad_id)
                ctc = torch.zeros((), device=device)
                if stage > 0 and cfg.ctc_aux_weight > 0 and int(tl.sum()) > 0:
                    clp = model.ctc_log_probs(enc).float().transpose(0, 1)  # (T, B, V)
                    keep = tl > 0
                    ctc = F.ctc_loss(clp[:, keep.to(device)], tr[keep].to(device), enc_len[keep.to(device)],
                                     tl[keep].to(device), blank=model.ctc_blank, zero_infinity=True)
                    loss = loss + cfg.ctc_aux_weight * ctc
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_loss += float(loss); run_ctc += float(ctc)
            if step % 50 == 0:
                lrs = " ".join(f"{g['name']}={g['lr']:.2e}" for g in opt.param_groups)
                print(f"ep {epoch} step {step} loss {run_loss/(i+1):.4f} ctc {run_ctc/(i+1):.4f} | {lrs}")

        m = evaluate(model, va_dl, tok, device, max_val_batches)
        print(f"epoch {epoch} | " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
        ckpt = {"model": model.state_dict(), "cfg": cfg.to_dict(), "epoch": epoch, "metrics": m}
        torch.save(ckpt, os.path.join(cfg.out_dir, "last.pt"))
        score = 0.5 * (m["intent_acc"] + m["slot_f1"])
        if score > best:
            best = score
            torch.save(ckpt, os.path.join(cfg.out_dir, "best.pt"))
            print(f"   new best ({score:.4f}) saved")
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    return model, tok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=SLUConfig.train_manifest)
    ap.add_argument("--val", default=SLUConfig.val_manifest)
    ap.add_argument("--tokenizer", default=SLUConfig.tokenizer_model)
    ap.add_argument("--out_dir", default=SLUConfig.out_dir)
    ap.add_argument("--epochs", type=int, default=SLUConfig.max_epochs)
    ap.add_argument("--batch_size", type=int, default=SLUConfig.batch_size)
    ap.add_argument("--stage1_epoch", type=int, default=SLUConfig.stage1_epoch)
    ap.add_argument("--stage2_epoch", type=int, default=SLUConfig.stage2_epoch)
    ap.add_argument("--decoder_hidden", type=int, default=512, help="0 = use encoder width (176)")
    a = ap.parse_args()
    cfg = SLUConfig(train_manifest=a.train, val_manifest=a.val, tokenizer_model=a.tokenizer, out_dir=a.out_dir,
                    max_epochs=a.epochs, batch_size=a.batch_size, stage1_epoch=a.stage1_epoch,
                    stage2_epoch=a.stage2_epoch, decoder_hidden=a.decoder_hidden or None)
    run(cfg)
