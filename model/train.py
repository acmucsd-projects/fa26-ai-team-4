"""Train the age-conditioned SD 1.5 U-Net.

Run from the repo root:   python model/train.py
Edit the CONFIG block and age_encoder() first.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from diffusers import AutoencoderKL, DDPMScheduler

sys.path.insert(0, str(Path(__file__).parent))
from unet_setup import REPO, build_unet, CondProjector
from dataset import AgePairDataset

# ---------------- CONFIG ----------------
ROOT = Path(r"C:\path\to\ACM_Datasets")   # folder containing imdb_images/, wiki_images/, ArcFace_embeddings/
CSV = ROOT / "cleaned_dataset_with_ids.csv"
BATCH_SIZE = 4
EPOCHS = 1
LR = 1e-5
MAX_STEPS = 20       # smoke test. Set to None for a real run.
TRAIN_ALL = False    # False: train only conv_in + cross-attention + projector (far less GPU memory)
OUT_DIR = Path("checkpoints")
# -----------------------------------------


def age_encoder(ages):
    """EVAN: plug in the age encoder here.
    Input: float tensor of target ages, shape (B,). Output: tensor of shape (B, 512).
    """
    raise NotImplementedError("plug in the age encoder")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    ds = AgePairDataset(CSV, ROOT, split="train")
    print("people in train split:", len(ds))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)

    vae = AutoencoderKL.from_pretrained(REPO, subfolder="vae").to(device).eval()
    vae.requires_grad_(False)
    sf = vae.config.scaling_factor
    sched = DDPMScheduler.from_pretrained(REPO, subfolder="scheduler")

    unet = build_unet(pretrained=True).to(device)
    proj = CondProjector(age_dim=512).to(device)
    if device == "cuda":
        unet.enable_gradient_checkpointing()

    if TRAIN_ALL:
        params = list(unet.parameters())
    else:
        unet.requires_grad_(False)
        params = []
        for name, p in unet.named_parameters():
            if name.startswith("conv_in") or "attn2" in name:   # attn2 = cross-attention
                p.requires_grad_(True)
                params.append(p)
    params += list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=LR)
    unet.train()

    step = 0
    for epoch in range(EPOCHS):
        for src, tgt, arc, tgt_age in loader:
            src, tgt, arc = src.to(device), tgt.to(device), arc.to(device)
            with torch.no_grad():
                src_lat = vae.encode(src).latent_dist.sample() * sf
                tgt_lat = vae.encode(tgt).latent_dist.sample() * sf
                age_emb = age_encoder(tgt_age.float()).to(device)

            noise = torch.randn_like(tgt_lat)
            t = torch.randint(0, sched.config.num_train_timesteps, (tgt_lat.shape[0],), device=device)
            noisy = sched.add_noise(tgt_lat, noise, t)

            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                pred = unet(
                    torch.cat([noisy, src_lat], dim=1),
                    t,
                    encoder_hidden_states=proj(arc, age_emb),
                ).sample
            loss = F.mse_loss(pred.float(), noise.float())

            loss.backward()
            opt.step()
            opt.zero_grad()

            step += 1
            if step % 10 == 0 or step == 1:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}")
            if MAX_STEPS and step >= MAX_STEPS:
                break
        if MAX_STEPS and step >= MAX_STEPS:
            break

    OUT_DIR.mkdir(exist_ok=True)
    trainable = {n: p.detach().cpu() for n, p in unet.named_parameters() if p.requires_grad}
    torch.save({"unet_trainable": trainable, "proj": proj.state_dict()}, OUT_DIR / "last.pt")
    print("saved", OUT_DIR / "last.pt")


if __name__ == "__main__":
    main()