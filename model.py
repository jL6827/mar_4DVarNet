"""
Simple unrolled reconstruction:
- data-consistency: hard replace observed locations in the current estimate with observed values
- regularizer: small 3D UNet (shared across iterations)
- K iterations of (DC + denoise)
Input channels: in_ch = C (values) + C (mask)  -> we will pass init_grid concatenated with mask for initial input.
Output channels: C (predicted variables)
This version ensures the UNet output is resized back to the input spatial shape (Z,Y,X)
to avoid size-mismatch issues when input dimensions are not divisible by 2^n pooling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# small 3D UNet components
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool3d(2)
    def forward(self, x):
        y = self.conv(x)
        return self.pool(y), y

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.conv = ConvBlock(in_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        # pad/crop to match skip if needed (use min dims)
        if x.shape != skip.shape:
            minz = min(x.shape[2], skip.shape[2])
            miny = min(x.shape[3], skip.shape[3])
            minx = min(x.shape[4], skip.shape[4])
            x = x[:, :, :minz, :miny, :minx]
            skip = skip[:, :, :minz, :miny, :minx]
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class SmallUNet3D(nn.Module):
    def __init__(self, in_ch, base_ch=32, out_ch=None):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = ConvBlock(base_ch, base_ch*2)
        self.pool2 = nn.MaxPool3d(2)
        self.bottleneck = ConvBlock(base_ch*2, base_ch*4)
        # note: Up expects concatenated channels, so in_ch for Up is (bottleneck_out + skip_channels)
        self.up2 = Up(base_ch*4 + base_ch*2, base_ch*2)
        self.up1 = Up(base_ch*2 + base_ch, base_ch)
        self.final = nn.Conv3d(base_ch, out_ch if out_ch is not None else in_ch, 1)

    def forward(self, x):
        """
        x: [B, C, Z, Y, X]
        We'll remember original spatial shape and, after forward, resize output to that shape
        to ensure compatibility for residual addition to the original estimate.
        """
        target_shape = x.shape[2:]   # (Z, Y, X)
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        b = self.bottleneck(p2)
        u2 = self.up2(b, e2)
        u1 = self.up1(u2, e1)
        out = self.final(u1)
        # if spatial shape mismatches due to pooling rounding, interpolate back to original shape
        if out.shape[2:] != target_shape:
            out = F.interpolate(out, size=target_shape, mode='trilinear', align_corners=False)
        return out

class UnrolledRecon(nn.Module):
    def __init__(self, in_ch, out_ch, K=6, base_channels=32):
        super().__init__()
        self.K = K
        self.out_ch = out_ch
        # regularizer network (shared across unrolled iterations)
        # denoiser expects input channels = in_ch (we will pass concat(value, mask) so set in_ch accordingly)
        self.denoiser = SmallUNet3D(in_ch, base_ch=base_channels, out_ch=out_ch)
        # final projection (identity for now)
        self.project = nn.Identity()

    def data_consistency(self, x, obs, mask):
        # hard replacement at observed positions
        return x * (1 - mask) + obs * mask

    def forward(self, init_grid, obs_grid, obs_mask):
        """
        init_grid: [B, C, Z, Y, X] (initial guess)
        obs_grid:  [B, C, Z, Y, X] (observed values at observed cells)
        obs_mask:  [B, C, Z, Y, X] (1 at observed entries)
        We'll prepare denoiser input as concat(current_estimate, obs_mask)
        """
        x = init_grid
        for k in range(self.K):
            # data consistency (hard replace)
            x = self.data_consistency(x, obs_grid, obs_mask)
            # denoiser input: concat value channels + mask channels
            den_in = torch.cat([x, obs_mask], dim=1)
            delta = self.denoiser(den_in)
            # ensure delta has same spatial dims as x (UNet now interpolates internally)
            if delta.shape[2:] != x.shape[2:]:
                delta = F.interpolate(delta, size=x.shape[2:], mode='trilinear', align_corners=False)
            x = x + delta  # residual update
        x = self.project(x)
        return x