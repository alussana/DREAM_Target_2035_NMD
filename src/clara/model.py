#!/usr/bin/env python

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L

try:
    from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision
except Exception:
    BinaryAUROC = None
    BinaryAveragePrecision = None


@dataclass
class ClaraConfig:
    # Latent sizes
    local_latent_dim: int = 64          # dim of each per-modality latent L
    z_dim: int = 64                     # dim of global latent z ~ N(mu, sigma)
    
    # MLP widths
    fp_hidden: int = 512                # hidden for 2048-bit fingerprints
    maccs_hidden: int = 256             # hidden for 167-bit MACCS
    prop_hidden: int = 64               # hidden for (mw, alogp)
    comb_hidden: int = 512              # hidden for combined latent processing
    dec_hidden: int = 512               # hidden in decoder
    cls_hidden: int = 256               # hidden in classifier head

    # Loss weights
    beta_kl: float = 1.0                # KL weight
    w_recon_fp: float = 1.0             # weight for fingerprint BCE recon
    w_recon_maccs: float = 1.0          # weight for MACCS BCE recon
    w_recon_prop: float = 1.0           # weight for property MSE recon
    w_cls: float = 1.0                  # weight for classification BCE

    # Optimization
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 0               # optional LR warmup (0 disables)

    # Numerical stability
    logvar_clip: Tuple[float, float] = (-12.0, 12.0)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Clara(L.LightningModule):
    """
    Clara (Combined Latent Representations Autoencoder)

    Encoding:
      Each modality -> local latent L_i
      concat(L_i) = C
      C -> (mu, logvar) for z ~ N(mu, sigma)

    Decoding:
      z -> C_hat
      split(C_hat) -> local latents L_hat_i
      each L_hat_i -> reconstruct modality

    Classification:
      z -> classifier -> binary logit
    """

    FP_KEYS_2048: Tuple[str, ...] = ("ecfp4", "ecfp6", "fcfp4", "fcfp6", "toptor", "rdk", "avalon", "atompair")

    def __init__(self, cfg: ClaraConfig = ClaraConfig()):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(cfg.__dict__)

        # ---- Encoders: modality -> L ----
        self.enc_fp = nn.ModuleDict({
            k: MLP(in_dim=2048, hidden_dim=cfg.fp_hidden, out_dim=cfg.local_latent_dim, dropout=0.1)
            for k in self.FP_KEYS_2048
        })
        self.enc_maccs = MLP(in_dim=167, hidden_dim=cfg.maccs_hidden, out_dim=cfg.local_latent_dim, dropout=0.1)
        self.enc_prop = MLP(in_dim=2, hidden_dim=cfg.prop_hidden, out_dim=cfg.local_latent_dim, dropout=0.1)

        # Combined latent C size
        self.num_locals = len(self.FP_KEYS_2048) + 1 + 1  # 8 fps + maccs + props
        self.c_dim = self.num_locals * cfg.local_latent_dim

        # ---- Combine -> global posterior params ----
        self.to_mu = nn.Sequential(
            nn.Linear(self.c_dim, cfg.comb_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.comb_hidden, cfg.z_dim),
        )
        self.to_logvar = nn.Sequential(
            nn.Linear(self.c_dim, cfg.comb_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.comb_hidden, cfg.z_dim),
        )

        # ---- Decoder: z -> C_hat ----
        self.z_to_c = nn.Sequential(
            nn.Linear(cfg.z_dim, cfg.dec_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.dec_hidden, self.c_dim),
        )

        # ---- Per-modality reconstruction heads: L_hat -> x_hat ----
        # We output *logits* for bit vectors; use BCEWithLogitsLoss against {0,1} floats.
        self.dec_fp = nn.ModuleDict({
            k: MLP(in_dim=cfg.local_latent_dim, hidden_dim=cfg.fp_hidden, out_dim=2048, dropout=0.1)
            for k in self.FP_KEYS_2048
        })
        self.dec_maccs = MLP(in_dim=cfg.local_latent_dim, hidden_dim=cfg.maccs_hidden, out_dim=167, dropout=0.1)
        self.dec_prop = MLP(in_dim=cfg.local_latent_dim, hidden_dim=cfg.prop_hidden, out_dim=2, dropout=0.1)

        # ---- Classifier head: z -> logit ----
        self.classifier = nn.Sequential(
            nn.Linear(cfg.z_dim, cfg.cls_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(cfg.cls_hidden, 1),
        )

        # ---- Metrics ----
        if BinaryAUROC is not None:
            self.val_auroc = BinaryAUROC()
            self.val_auprc = BinaryAveragePrecision()
        else:
            self.val_auroc = None
            self.val_auprc = None

    # ---------------------------
    # Core VAE functions
    # ---------------------------
    def encode_locals(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        locals_: Dict[str, torch.Tensor] = {}
        for k in self.FP_KEYS_2048:
            x = batch[k].float()
            locals_[k] = self.enc_fp[k](x)

        locals_["maccs"] = self.enc_maccs(batch["maccs"].float())

        props = torch.cat([batch["mw"].float().view(-1, 1), batch["alogp"].float().view(-1, 1)], dim=1)
        locals_["props"] = self.enc_prop(props)
        return locals_

    def combine_locals(self, locals_: Dict[str, torch.Tensor]) -> torch.Tensor:
        # fixed order for reproducibility
        parts: List[torch.Tensor] = [locals_[k] for k in self.FP_KEYS_2048] + [locals_["maccs"], locals_["props"]]
        return torch.cat(parts, dim=1)  # (B, c_dim)

    def posterior(self, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = self.to_mu(c)
        logvar = self.to_logvar(c)
        lo, hi = self.cfg.logvar_clip
        logvar = torch.clamp(logvar, lo, hi)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # z = mu + eps * sigma
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        c_hat = self.z_to_c(z)  # (B, c_dim)
        # Split into local latent chunks
        chunks = torch.chunk(c_hat, chunks=self.num_locals, dim=1)
        # Map to modality names in same order as combine_locals
        names = list(self.FP_KEYS_2048) + ["maccs", "props"]
        l_hat = {n: ch for n, ch in zip(names, chunks)}

        # Reconstruct
        out: Dict[str, torch.Tensor] = {}
        for k in self.FP_KEYS_2048:
            out[k] = self.dec_fp[k](l_hat[k])          # logits (B, 2048)
        out["maccs"] = self.dec_maccs(l_hat["maccs"])  # logits (B, 167)
        props_hat = self.dec_prop(l_hat["props"])      # (B, 2) real-valued
        out["mw"] = props_hat[:, 0:1]
        out["alogp"] = props_hat[:, 1:2]
        out["_c_hat"] = c_hat
        return out

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        locals_ = self.encode_locals(batch)
        c = self.combine_locals(locals_)
        mu, logvar = self.posterior(c)
        z = self.reparameterize(mu, logvar)
        recons = self.decode(z)
        cls_logit = self.classifier(z)  # (B, 1)
        return {
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "cls_logit": cls_logit,
            **recons,
        }

    # ---------------------------
    # Losses
    # ---------------------------
    @staticmethod
    def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # KL(q(z|x) || N(0,1)) per sample
        # 0.5 * sum( exp(logvar) + mu^2 - 1 - logvar )
        return 0.5 * torch.sum(torch.exp(logvar) + mu.pow(2) - 1.0 - logvar, dim=1)

    def reconstruction_loss(self, batch: Dict[str, torch.Tensor], out: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        losses: Dict[str, torch.Tensor] = {}

        # BCE over bit vectors (use logits)
        fp_losses = []
        for k in self.FP_KEYS_2048:
            target = batch[k].float()
            logits = out[k]
            fp_losses.append(F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(dim=1))
        losses["recon_fp"] = torch.stack(fp_losses, dim=1).mean(dim=1)  # (B,)

        maccs_target = batch["maccs"].float()
        losses["recon_maccs"] = F.binary_cross_entropy_with_logits(out["maccs"], maccs_target, reduction="none").mean(dim=1)

        # Properties (MW, ALogP): MSE
        mw_t = batch["mw"].float().view(-1, 1)
        al_t = batch["alogp"].float().view(-1, 1)
        mw_hat = out["mw"]
        al_hat = out["alogp"]
        losses["recon_prop"] = (F.mse_loss(mw_hat, mw_t, reduction="none") + F.mse_loss(al_hat, al_t, reduction="none")).mean(dim=1)

        # Weighted sum per sample
        recon = (
            self.cfg.w_recon_fp * losses["recon_fp"]
            + self.cfg.w_recon_maccs * losses["recon_maccs"]
            + self.cfg.w_recon_prop * losses["recon_prop"]
        )
        losses["recon_total"] = recon
        return recon.mean(), {k: v.mean() for k, v in losses.items()}

    def classification_loss(self, batch: Dict[str, torch.Tensor], out: Dict[str, torch.Tensor]) -> torch.Tensor:
        y = batch["label"].float().view(-1, 1)
        logit = out["cls_logit"]
        return F.binary_cross_entropy_with_logits(logit, y)

    # ---------------------------
    # Lightning steps
    # ---------------------------
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        out = self.forward(batch)

        recon_loss, recon_parts = self.reconstruction_loss(batch, out)
        kl = self.kl_divergence(out["mu"], out["logvar"]).mean()
        cls = self.classification_loss(batch, out)

        loss = recon_loss + self.cfg.beta_kl * kl + self.cfg.w_cls * cls

        self.log("train/loss", loss, prog_bar=True)
        self.log("train/recon", recon_loss)
        self.log("train/kl", kl)
        self.log("train/cls", cls)
        for k, v in recon_parts.items():
            self.log(f"train/{k}", v)

        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        out = self.forward(batch)

        recon_loss, recon_parts = self.reconstruction_loss(batch, out)
        kl = self.kl_divergence(out["mu"], out["logvar"]).mean()
        cls = self.classification_loss(batch, out)
        loss = recon_loss + self.cfg.beta_kl * kl + self.cfg.w_cls * cls

        self.log("val/loss", loss, prog_bar=True)
        self.log("val/recon", recon_loss, prog_bar=False)
        self.log("val/kl", kl, prog_bar=False)
        self.log("val/cls", cls, prog_bar=True)
        for k, v in recon_parts.items():
            self.log(f"val/{k}", v)

        # Optional AUROC/AUPRC
        if self.val_auroc is not None:
            y = batch["label"].int().view(-1)
            p = torch.sigmoid(out["cls_logit"]).view(-1)
            self.val_auroc.update(p, y)
            self.val_auprc.update(p, y)

    def on_validation_epoch_end(self) -> None:
        if self.val_auroc is not None:
            auroc = self.val_auroc.compute()
            auprc = self.val_auprc.compute()
            self.log("val/auroc", auroc, prog_bar=True)
            self.log("val/auprc", auprc, prog_bar=False)
            self.val_auroc.reset()
            self.val_auprc.reset()

    def predict_step(self, batch: Dict[str, torch.Tensor], batch_idx: int, dataloader_idx: int = 0) -> Dict[str, torch.Tensor]:
        out = self.forward(batch)
        prob = torch.sigmoid(out["cls_logit"])
        return {
            "prob": prob.detach(),
            "logit": out["cls_logit"].detach(),
            "z": out["z"].detach(),
            "mu": out["mu"].detach(),
            "logvar": out["logvar"].detach(),
        }

    # ---------------------------
    # Optim
    # ---------------------------
    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        if self.cfg.warmup_steps <= 0:
            return opt

        # Simple warmup then cosine decay across estimated steps.
        # (Works best when Trainer has max_steps set.)
        def lr_lambda(step: int):
            warm = self.cfg.warmup_steps
            if step < warm:
                return float(step) / float(max(1, warm))
            # if max_steps isn't known, keep constant after warmup
            max_steps = getattr(self.trainer, "max_steps", None)
            if max_steps is None or max_steps <= warm:
                return 1.0
            progress = float(step - warm) / float(max(1, max_steps - warm))
            return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535))).item()

        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sch, "interval": "step"},
        }
