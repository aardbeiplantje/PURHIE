# Qwen-Image 1, end to end in float32: the oracle of tests/qwenimage_e2e_verify.cpp. diffusers 0.43.0's pipeline on the ComfyUI
# files: the prompt and the negative prompt through the text encoder (the FP8 linears dequantised to BF16, as ref_pipeline.py), the
# 8-step flow-matching sampler with true classifier-free guidance 4 (the pipeline's combination and per-token norm rescale), the latent
# unpacked and denormalised as the pipeline does, and the VAE decoder in float32. The transformer is streamed block by block in float32
# (the whole model does not fit in float32 next to the text encoder). Input: the packed noise out/dit_lat.f32 ([256][64], seed 0).
# Writes out/e2e_ref.f32 (channel-major [3][256][256] in [0, 1], the pipeline's postprocess) and out/e2e_ref.png.
# QWEN_SIZE=1024 (any size of 16 multiples) runs the same at that size: the noise out/dit_lat_1024.f32 is made when missing
# (torch.randn(1, 1, 16, 2 gh, 2 gh) after manual_seed(0), packed as the pipeline does), and the outputs get the suffix (e2e_ref_1024.f32).
# Run with the venv python from /work/rocm-hip (no -I needed; it reads no files from the working directory):
#   /home/agent/venv/bin/python3 tools/qwenimage_e2e_ref.py
import json
import os

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImagePipeline, QwenImageTransformer2DModel
from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock, compute_text_seq_len_from_mask
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer, Qwen2_5_VLForConditionalGeneration

D = '/data/zimage-ref/qwenimage'
OUT = f'{D}/out'
PROMPT = 'a red square on a blue background'
NEGATIVE = ' '
STEPS, CFG, SIZE = 8, 4.0, int(os.environ.get('QWEN_SIZE', 256))
SUF = '' if SIZE == 256 else f'_{SIZE}'
MU = calculate_shift((SIZE // 16) ** 2, 256, 8192, 0.5, 0.9)  # the pipeline's shift for the image's tokens (0.5 at 256 px)
DIT = '/comfyui/diffusion_models/qwen_image_fp8_e4m3fn.safetensors'
TE = '/comfyui/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors'
VAE = '/comfyui/vae/qwen_image_vae.safetensors'
dev = 'cuda'
# the flash and memory-efficient SDPA kernels fail here with "device kernel image is invalid" (2026-12-04); the math backend is the
# exact one, so the reference uses it
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)

# text encoder: as ref_pipeline.py (FP8 weight * scale_weight, BF16)
tok = AutoTokenizer.from_pretrained(f'{D}/tokenizer')
te = Qwen2_5_VLForConditionalGeneration(AutoConfig.from_pretrained(f'{D}/text_encoder')).to(torch.bfloat16)
sd = {}
with safe_open(TE, 'pt') as f:
    keys = list(f.keys())
    scales = {k[:-len('.scale_weight')]: f.get_tensor(k).float() for k in keys if k.endswith('.scale_weight')}
    for k in keys:
        if k.endswith('.scale_weight') or k.endswith('.scale_input'):
            continue
        t = f.get_tensor(k)
        base = k[:-len('.weight')] if k.endswith('.weight') else None
        if t.dtype == torch.float8_e4m3fn:
            t = t.to(torch.float32) * scales[base] if base in scales else t.to(torch.float32)
        name = k
        if name.startswith('model.'):
            name = 'model.language_model.' + name[len('model.'):]
        elif name.startswith('visual.'):
            name = 'model.visual.' + name[len('visual.'):]
        sd[name] = t.to(torch.bfloat16)
te.load_state_dict(sd, strict=False)
te = te.to(dev).eval()
del sd

vcfg = json.load(open(f'{D}/vae/config.json'))
vcfg.pop('_class_name', None); vcfg.pop('_diffusers_version', None)
vae = AutoencoderKLQwenImage(**vcfg)
vae.load_state_dict(convert_wan_vae_to_diffusers(load_file(VAE)), strict=True)
vae = vae.to(dev, torch.float32).eval()

sched = FlowMatchEulerDiscreteScheduler(**{k: v for k, v in json.load(open(f'{D}/scheduler/scheduler_config.json')).items()
                                           if not k.startswith('_')})
# the pipeline's own prompt encoding (its template, the 34 dropped tokens, the mask)
pipe = QwenImagePipeline(scheduler=sched, vae=None, text_encoder=te, tokenizer=tok, transformer=None)
with torch.no_grad():
    pe, pm = pipe.encode_prompt(prompt=PROMPT, device=dev)
    ne, nm = pipe.encode_prompt(prompt=NEGATIVE, device=dev)
pe, ne = pe.float(), ne.float()
print('prompt tokens', tuple(pe.shape), 'negative', tuple(ne.shape), flush=True)
del te, pipe
torch.cuda.empty_cache()

# the transformer in float32: everything but the blocks resident, the blocks streamed in float32 for each call
tcfg = json.load(open(f'{D}/transformer/config.json'))
tcfg.pop('_class_name', None); tcfg.pop('_diffusers_version', None); tcfg.pop('pooled_projection_dim', None)
torch.set_default_dtype(torch.float32)
with torch.device(dev):
    m = QwenImageTransformer2DModel(**dict(tcfg, num_layers=0))
sd = m.state_dict()
F = safe_open(DIT, 'pt', device='cpu')
for k in F.keys():
    if not k.startswith('transformer_blocks.'):
        sd[k].copy_(F.get_tensor(k).to(dev).float())
m = m.eval()
blk = QwenImageTransformerBlock(dim=3072, num_attention_heads=24, attention_head_dim=128).to(dev).float().eval()
bsd = blk.state_dict()


def velocity(x, t, enc, mask):
    with torch.no_grad():
        hid = m.img_in(x)
        txt = m.txt_in(m.txt_norm(enc))
        tl, _, mk = compute_text_seq_len_from_mask(txt, mask)
        temb = m.time_text_embed(torch.tensor([t], device=dev, dtype=torch.float32), hid, None)
        rot = m.pos_embed([[(1, SIZE // 16, SIZE // 16)]], max_txt_seq_len=tl, device=torch.device(dev))
        for i in range(tcfg['num_layers']):
            for k in bsd:
                bsd[k].copy_(F.get_tensor(f'transformer_blocks.{i}.' + k).to(dev).float())
            txt, hid = blk(hidden_states=hid, encoder_hidden_states=txt, encoder_hidden_states_mask=mk, temb=temb,
                           image_rotary_emb=rot, joint_attention_kwargs={}, modulate_index=None)
        return m.proj_out(m.norm_out(hid, temb))


# the seeded noise: the packed torch.randn(1, 1, 16, 2 gh, 2 gh) after manual_seed(0) (the 256 px file is this too)
if not os.path.exists(f'{OUT}/dit_lat{SUF}.f32'):
    gh = SIZE // 16
    g = torch.Generator('cpu').manual_seed(0)
    x = torch.randn(1, 1, 16, 2 * gh, 2 * gh, generator=g)
    QwenImagePipeline._pack_latents(x, 1, 16, 2 * gh, 2 * gh).numpy().astype(np.float32).tofile(f'{OUT}/dit_lat{SUF}.f32')
    print('made the noise', f'{OUT}/dit_lat{SUF}.f32', flush=True)

# the sampler: the pipeline's schedule for the image's tokens (mu MU), the true CFG combination, the scheduler's step
sched.set_timesteps(sigmas=np.linspace(1.0, 1 / STEPS, STEPS), mu=MU, device=dev)
lat = torch.from_numpy(np.fromfile(f'{OUT}/dit_lat{SUF}.f32', dtype=np.float32).reshape(1, (SIZE // 16) ** 2, 64)).to(dev)
for i in range(STEPS):
    t = float(sched.sigmas[i])  # the model's timestep: sigma (the pipeline's timestep / 1000)
    vp = velocity(lat, t, pe, pm)
    vn = velocity(lat, t, ne, nm)
    comb = vn + CFG * (vp - vn)
    cond_norm = torch.norm(vp, dim=-1, keepdim=True)
    noise_norm = torch.norm(comb, dim=-1, keepdim=True)
    noise_pred = comb * (cond_norm / noise_norm)
    lat = sched.step(noise_pred, sched.timesteps[i], lat, return_dict=False)[0]
    print('step', i, 'sigma', t, flush=True)

# the pipeline's decode: unpack to [1, 16, 1, 2 * SIZE / 16, ...], denormalise, decode, the first frame, postprocess
lat5 = QwenImagePipeline._unpack_latents(lat, SIZE, SIZE, 8)
mean = torch.tensor(vcfg['latents_mean']).view(1, 16, 1, 1, 1).to(dev, torch.float32)
std = 1.0 / torch.tensor(vcfg['latents_std']).view(1, 16, 1, 1, 1).to(dev, torch.float32)
with torch.no_grad():
    img = vae.decode(lat5 / std + mean, return_dict=False)[0][:, :, 0]
img = (img / 2 + 0.5).clamp(0, 1)[0].float().cpu().numpy().astype(np.float32)
img.tofile(f'{OUT}/e2e_ref{SUF}.f32')
try:
    from PIL import Image
    Image.fromarray((img.transpose(1, 2, 0) * 255).round().astype(np.uint8)).save(f'{OUT}/e2e_ref{SUF}.png')
except ImportError:
    print('PIL not available: no e2e_ref.png', flush=True)
print('image', img.shape, 'range', float(img.min()), float(img.max()), flush=True)
print('done', flush=True)
