"""FLUX.2 klein 9B's NVFP4 weights (black-forest-labs/FLUX.2-klein-9b-nvfp4), decoded as the checkpoint stores them.

The packed codes put the high nibble first (the even input is the high nibble of each byte), and the E4M3 block scales are stored in
the blocked layout of cuBLAS's block-scale tiles: 128 rows by 4 scale columns per tile, each tile's 512 bytes ordered by (row % 32,
row // 32, column % 4). diffusers' quantizers/bfl dequantize_nvfp4 reads the low nibble first and the scales row-major, so it decodes
this file to weights uncorrelated with the BF16 model's (relative error about 1.45). Decoded here, every quantised layer is within
0.096 relative error of the BF16 weight (the FP4 rounding error, the same for all 110 layers).

dequantize(packed, scale, scale2): packed U8 [out][in / 2], scale F8_E4M3 [out][in / 16] as stored, scale2 the F32 per-tensor scale
-> float32 [out][in] (value = E2M1(code) * e4m3(block scale) * scale2).
"""
import torch

from diffusers.quantizers.bfl.utils import E2M1_LUT, NVFP4_BLOCK


def blocked_index(out, groups):
    """[out][groups] int64: for each logical block scale, its position in the stored (blocked) byte order."""
    o = torch.arange(out).reshape(-1, 1)
    g = torch.arange(groups).reshape(1, -1)
    per_row_tile = (groups + 3) // 4  # scale columns per tile row: groups padded to 4
    return ((o >> 7) * per_row_tile + (g >> 2)) * 512 + (o & 31) * 16 + ((o >> 5) & 3) * 4 + (g & 3)


def dequantize(packed, scale, scale2):
    out, groups = scale.shape
    stored = scale.reshape(-1).float()
    block = stored[blocked_index(out, groups)] * scale2.float()
    codes = torch.stack([packed >> 4, packed & 0x0F], dim=-1).reshape(out, -1)
    return E2M1_LUT.to(codes.device)[codes.long()] * block.repeat_interleave(NVFP4_BLOCK, dim=1)
