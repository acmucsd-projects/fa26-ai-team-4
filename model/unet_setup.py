import torch
from diffusers import UNet2DConditionModel

unet = UNet2DConditionModel.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="unet"
)

# Widen conv_in from 4 -> 12 channels, new channels zero-initialized
old = unet.conv_in
new = torch.nn.Conv2d(12, old.out_channels, old.kernel_size, old.stride, old.padding)
with torch.no_grad():
    new.weight.zero_()
    new.weight[:, :4] = old.weight
    new.bias.copy_(old.bias)
unet.conv_in = new
unet.register_to_config(in_channels=12)

# Turn ArcFace (512) + age embedding into 4 cross-attention tokens of dim 768
class CondProjector(torch.nn.Module):
    def __init__(self, age_dim, n_tokens=4):
        super().__init__()
        self.n = n_tokens
        self.proj = torch.nn.Linear(512 + age_dim, 768 * n_tokens)
    def forward(self, arc, age):
        x = self.proj(torch.cat([arc, age], dim=-1))
        return x.view(-1, self.n, 768)

# Training step: noise_pred = unet(
#     torch.cat([noisy_latent, img1_latent, img2_latent], dim=1),
#     t, encoder_hidden_states=cond_projector(arc, age)).sample

if __name__ == "__main__":
    x = torch.randn(1, 12, 64, 64)          # noisy latent + 2 image latents
    t = torch.tensor([10])
    arc = torch.randn(1, 512)
    age = torch.randn(1, 64)                 # 64 is a placeholder age size
    proj = CondProjector(age_dim=64)
    out = unet(x, t, encoder_hidden_states=proj(arc, age)).sample
    print(out.shape)                         # expect [1, 4, 64, 64]