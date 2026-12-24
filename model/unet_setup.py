import torch
from diffusers import UNet2DConditionModel

REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
IN_CHANNELS = 8  # noisy target latent (4) + source image latent (4)


def build_unet(pretrained=True):
    """SD 1.5 U-Net with conv_in widened from 4 to IN_CHANNELS channels.

    pretrained=False builds the same architecture with random weights, so the
    shape test runs without downloading the 3.4 GB of weights.
    """
    if pretrained:
        unet = UNet2DConditionModel.from_pretrained(REPO, subfolder="unet")
    else:
        config = UNet2DConditionModel.load_config(REPO, subfolder="unet")
        unet = UNet2DConditionModel.from_config(config)

    old = unet.conv_in
    new = torch.nn.Conv2d(IN_CHANNELS, old.out_channels, old.kernel_size, old.stride, old.padding)
    with torch.no_grad():
        new.weight.zero_()                 # new channels start at zero
        new.weight[:, :4] = old.weight     # keep the pretrained weights for the noisy latent
        new.bias.copy_(old.bias)
    unet.conv_in = new
    unet.register_to_config(in_channels=IN_CHANNELS)
    return unet


class CondProjector(torch.nn.Module):
    """ArcFace (512) + age embedding -> n_tokens cross-attention tokens of dim 768."""

    def __init__(self, age_dim=512, n_tokens=4):
        super().__init__()
        self.n = n_tokens
        self.proj = torch.nn.Linear(512 + age_dim, 768 * n_tokens)

    def forward(self, arc, age):
        x = self.proj(torch.cat([arc, age], dim=-1))
        return x.view(-1, self.n, 768)


if __name__ == "__main__":
    # Shape test with random weights (no big download)
    unet = build_unet(pretrained=False)
    x = torch.randn(1, IN_CHANNELS, 32, 32)   # 256x256 images -> 32x32 latents
    t = torch.tensor([10])
    arc = torch.randn(1, 512)
    age = torch.randn(1, 512)
    proj = CondProjector(age_dim=512)
    out = unet(x, t, encoder_hidden_states=proj(arc, age)).sample
    print(out.shape)  # expect torch.Size([1, 4, 32, 32])