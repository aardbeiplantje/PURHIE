# Architecture

How the inference engine in this repository is built: a standalone, zero-copy LLM engine for **AMD Strix Halo
(gfx1151, RDNA3.5 APU, 128 GB unified memory)**, a C library (`libinference.so`) with a Perl XS binding
(`ROCm::Inference`). This file describes the design as it is; [PLAN.md](PLAN.md) holds what is open (next steps,
planned work, leads). The measurements behind each decision and the history are in the git history (PLAN.md as of
commit 7d4ed63 has them all up to 2026-11, as of 31df996 those up to 2026-12-22, and as of 792a043 those up to 2026-12-26).

## 1. Principles

- **Zero copy.** Model files are `mmap()`ed and registered with `hipHostRegister`; on the UMA APU the host
  pointer is the device pointer, so kernels read the weights in place, in their native GGUF block format. No
  `hipMemcpy` of weights or activations, no repacking.
- **GPU first, CPU too.** Everything per layer runs on the GPU as one queue per forward pass with a single sync;
  the CPU does what is cheap and irregular there: token-embedding rows, PLE hash rows, tokenization, sampling.
- **Bandwidth is the budget.** Generation reads every active weight once per token (~190–230 GB/s of the
  ~256 GB/s peak), so kernels are judged by bytes streamed and launches; prefill reads each weight once per
  tile of tokens.
- **Exactness by construction.** Every batched kernel sums each token in the order of its single-token kernel,
  so a prompt fed at once, token by token, split, restored from a checkpoint or verified speculatively gives
  the same bits (with `QMATVEC_NO_WMMA=1`; see section 5). Prefill against prefill is exact with WMMA on as well:
  a prompt cut anywhere into batches gives the bits of the whole (section 5).
- **Verified against a reference.** llama.cpp (the ROCmFPX fork in `llama.cpp/`, CPU build) is an oracle only:
  `tools/ref_oracle/ref_dump` dumps its activations, the tests compare with them. Nothing links it.
- **Thin bindings.** The C API is architecture neutral; the Perl module maps it function by function (handle
  first), with policy (chat templates, store eviction) in plain Perl.

## 2. Repository layout

| Path | Role |
|---|---|
| `src/gguf_mmap.{h,cpp}` | GGUF parser on a read-only mapping; split models (`-0000N-of-0000M.gguf`) as one model |
| `src/inference.{h,cpp}`, `inference_internal.h` | C API, model loading (hyperparameters, per-layer binding), sequence state, generation loop, prefix reuse, KV block store, draft head |
| `src/qwen_model.{h,cpp}` | The forward pass (`QwenModel`): scratch, recurrent state, layer kinds, MoE, hyper-connections, PLE, LM head, MTP, verify / rollback |
| `src/matvec_q.hip`, `qmatvec.{h,cpp}` | All weight matmuls: float, int8 (single / few / many tokens), WMMA tiles, expert-indexed variants |
| `src/gpu_ops.{hip,h,cpp}` | Small vector kernels: RMSNorm (+ residual), SwiGLU, MoE router / combine / grouping, HC norm / mix, PLE, MTP concat |
| `src/attention.{hip,h,cpp}` | Gated full attention: q/k norm, RoPE, KV write, split-K decode attention, FP16-WMMA flash attention for prefill |
| `src/deltanet.{hip,h,cpp}` | Gated DeltaNet: conv1d with state, L2 norms, gates, the delta rule, gated RMSNorm |
| `src/q8_device.h` | Device-side Q8_0 / Q8_K activation quantization (bit-identical to ggml's CPU quantizers) |
| `src/kv_cache.{h,cpp}` | KV cache: block-major layout, one file (slot) per block, attach / publish |
| `src/quant_types.{h,cpp}` | CPU decoders of every GGUF type used (bit-exact vs ggml) |
| `src/tokenizer.*`, `sampler.*`, `sha256.*` | Byte-level BPE from the GGUF, sampling, store hashing |
| `src/kernel_loader.*`, `kernels_embed.S`, `libinference.map` | Code objects embedded in the library; exported symbols |
| `src/demo_qwen.cpp` | `qwen_demo`: generation from the command line |
| `tests/` | Oracle and self-consistency tests (section 9); Phase 3 component tests |
| `tools/` | `ref_oracle/ref_dump` (reference dumps), `gguf_info.py`, `gguf_split.py`, `gen_qwen4exp_tiny.py`, `prof_summary.py`, `matvec_bench` |
| `perl/ROCm-Inference/` | The CPAN module (XS + Perl + tests) |
| other `src/*.hip` / `*_main*.cpp` | The original proof-of-concept demos and Phase 3 components (README.md) |

## 3. Memory

All GPU-visible memory is host memory registered with HIP; there are no device allocations.

| Region | Backing | Registration | Notes |
|---|---|---|---|
| Model weights | the GGUF file(s), `mmap(MAP_PRIVATE, PROT_READ)` | read-only, per file | Pages of CPU-only tensors (token embeddings when the LM head is not tied, the qwen4exp PLE table) are left out: they stay demand-paged, so a 94 GB model pins ~64 GB and its 27 GB PLE table can live on disk. A file on disk pins page-cache pages. Mapped 2 MB-aligned with `MADV_HUGEPAGE` (CPU-only tensors `MADV_NOHUGEPAGE`): a cold read caches the file in 2 MB folios, which the GPU's page tables map as 2 MB pages (Qwen3.5-27B BF16 short prompts +35-45%); a file the page cache already holds in 4 KB folios stays so (`INFERENCE_VERBOSE` logs the share; `GGUF_RECACHE=1` reads it again). |
| Experts of a model larger than memory (glm5-next) | the same mapping | read-only, per expert, on demand (`src/expert_pager.h`) | A registered range is kept resident by the driver (an SVM range: evicted pages are read back), so only what fits may be registered. The pager registers the experts a layer's router chose before they are read (the queue drained first) and mlocks them (a registered page is not safe from reclaim), up to a budget counted in the 2 MB folios held (`INFERENCE_EXPERT_PIN_MB`; by default on when the file is more than 3/4 of the memory: what is available less the rest of the model and 16 GB). Once the budget is full nothing more is registered: the experts beyond it are computed on the CPU from the unregistered mapping (`src/expert_cpu.h`: AVX-512 VNNI on the FP4 blocks against Q8_0 activations, the routed experts of a layer in parallel on a thread pool, MADV_WILLNEED first), their rows written into the GPU's buffer before the combine - plain page cache, so the kernel's own LRU keeps the used ones. A CPU expert used clearly more than the least used registered one takes its place, a few swaps a token (`INFERENCE_EXPERT_PROMOTE=0`: off). `INFERENCE_CPU_ONLY=1` registers nothing at all: the whole pass on the CPU (`src/glm5_ref.cpp`, fast mode; ~3 tok/s against ~4.9). `INFERENCE_EXPERT_EVICT=1` releases the least recently used instead (all experts on the GPU, bit for bit; several times slower on a model that does not fit). Releasing is `hipHostUnregister` and mapping the file over the range again (`gguf_remap`): unregistering alone leaves the range with the driver. Released pages are plain page cache. |
| Scratch (activations) | one anonymous `/dev/shm` file (`O_TMPFILE`) | coarse-grained | Carved into per-micro-batch arrays (up to 1,024 tokens); the GPU caches it, coherent at kernel boundaries |
| Recurrent state | `/dev/shm` file | coarse-grained | DeltaNet conv + delta-rule state per linear layer (thread-ordered for coalescing), PLE conv state and token history; checkpoints are GPU copies of the whole region; `rs_mid` holds the state after the first token of a verify pass |
| KV cache | one `O_TMPFILE` per 256-position block | per slot, when the attention reaches it (`kv_cache_reserve`; `register_on_use`, the engine's caches) | Block-major `[K_0 V_0 ... K_L V_L]` per block; a slot is replaced by `MAP_FIXED` remapping (store attach), published by `linkat`. The unused blocks of a context stay unregistered (sparse) |
| GLM-5.3 state | two `/dev/shm` files | scratch and KDA state: at once; the per-position rows (MLA latents, indexer keys, gates, pooled keys): in 2 MB steps as the positions reach them (`LazyRows`, `reserve()` before each forward) | A conversation pins its rows, not the whole context (about 38 KB a position at 12 MLA layers). The CPU pass (`INFERENCE_CPU_ONLY=1`) allocates none of it |
| Draft head | its own GGUF mapping (a sidecar) or the model's (its own MTP block) + one-layer KV cache | as above | Loaded on demand |

The `/dev/shm` files of the scratch, the recurrent state and the GLM-5.3 state are anonymous (`O_TMPFILE`: `shm_private_fd` in
`src/qwen_model.cpp`), private to their process: under a shared name
two processes loading at the same moment would write into each other's activations (`t/12-scratch-private.t`).

### Sharing the GPU with another program

Two processes can use the GPU at the same time: each gives the same results as alone, only slower, as long as the memory holds both
(the server cannot unload for a program it does not know). A process is limited to a part of the GPU with `HSA_CU_MASK` in its
environment, set before it starts (ROCm's own variable, no code needed): `0:0-7` is GPU 0, compute units 0 to 7 of the 40 (20%). Units go in pairs,
so use an even count from an even number. The limit holds for the whole process, for as long as it runs. Measured 2027-01-01, Qwen3.5-4B
decode (tokens a second):

| First program | Second program | First | Second |
|---|---|---|---|
| no limit | not running | 61 | - |
| `0:0-19` (50%) | not running | 52 | - |
| `0:0-7` (20%) | not running | 28 | - |
| no limit | no limit | 35 | 35 |
| no limit | `0:0-7` (20%) | 54 | 28 |
| `0:8-39` (80%) | `0:0-7` (20%) | 51 | 28 |

So limit the less important program and leave the server without a limit. The chat decode mostly waits for memory, which is why 20% of the units
give 46% of its speed; work that computes more (pictures) is expected to slow down more (not measured). The mask shares the compute units only,
not the memory bandwidth or the memory.

**Changing the share while a program runs.** `libgpushare.so` (`src/gpu_share.cpp`) is a preload for any ROCm program: it catches the queues HIP
creates and sets their compute units (`hsa_amd_queue_cu_set_mask`) whenever the percentage in the file `GPU_SHARE_FILE` changes. It reads the file 10
times a second, and a change takes about 0.2 ms, in the middle of a run too, with the same results. Measured with the chat above: 100% 59, 75% 56,
50% 49, 20% 28, 10% 20, 5% 12 tokens a second.

- **The server:** `app.sh` starts it with the library; `POST /v1/gpu/share {"percent": 20}` sets the share and `GET` tells it. It starts at
  `GPU_SHARE` (`run.sh`, 100 by default). One share for the whole process: chat and pictures alike.
- **Another program:** `LD_PRELOAD=/path/libgpushare.so GPU_SHARE_FILE=/path/share program ...`, then `echo 20 > /path/share` at any time.
  `make gpu_share` builds the library. In a container both files have to be mounted (the share's directory rather than the file).
- **Both limited:** every limit counts from unit 0, so two limited programs use the same units. Limit one of them.

A kernel must not count on its waves running together: beside another program one wave can be held up for long. Shared memory (`__shared__`) that every
thread reads and one thread then writes needs a `__syncthreads()` between the two (`qi21_attn_row` lacked it: right alone, wrong beside a chat).

### The memory policy: every model that fits on its own works next to the others

The goal: on the 128 GB box, any model that fits in memory by itself works, through the aicli harness, next to whatever else
is loaded, with no manual unloads. The server decides what stays, what goes and what waits:

- **Locked weights** (`src/weights_pin.h`). Every registration of file-backed weights locks the range (`mlock`) and then registers
  it (`hipHostRegister`); its release unregisters and unlocks it. A registered page is still page cache:
  unlocked, the kernel can reclaim it (or compaction move it), and each time the amdgpu driver stops the GPU's queues, validates the
  range again on the CPU and starts them again: the GPU idle, one or two cores busy.
  Locked, the pages stay; MemAvailable leaves them out, so the memory check sees the real room; and a lock that does not fit
  fails the load with "registration" in its message, which makes the server unload its least recently used idle model and try
  again (`load`, `aux_load`, `flux2_dev_load`). The host keeps `vm.compact_unevictable_allowed=0`, so compaction does not move
  locked pages. `INFERENCE_WEIGHTS_MLOCK=0` registers without the lock. The `/dev/shm` buffers are shmem: with no swap they
  cannot be reclaimed and need no lock.
- **`make_room`** (before a load): unloads idle models, least recently used first, until the new one fits in MemAvailable less
  `--models-margin` (`mem_room`). The loaded models' locked weights are not in MemAvailable; the KV store is taken off it while
  a chat model that reads and writes it stays (on disk it is page cache that MemAvailable counts as free, 32 GB here). A model's size is its files and KV caches; FLUX.2 dev's also counts its largest LoRA, which is
  registered whole next to the transformer (about 74 GB in all). Without the store counted, FLUX.2 dev was loaded
  next to Gemma 4 26B and a 32 GB store, 126 GB for 124, and the kernel evicted the weights the GPU reads (a text stage of 434 s against 21).
- **`held_back`** (a request for a model that is not loaded): while an image or audio model is loading or running a job, a model
  that does not fit next to it waits (its request deferred, `waits for X to finish: no room next to it` in the log), and loads
  once the job is done. `make_room` cannot unload a busy model, and a load anyway would push out the job's weights. A model
  that fits loads at once. The aicli flow with a large chat model and FLUX.2 dev: the image load unloads the idle chat model, a
  chat request during the picture waits, the chat model loads again after it (Gemma 4 26B: about 7 s).
- **`room_for`** (a chat or embedding model, before it is read): what it needs is what the engine will lock (`load_begin`'s bytes, not
  the file's size: Qwen3.8-Flash-Next locks 63 of 114 GB), its KV caches whole and the margin. It loads when that is there or idle
  models can go for it, waits (deferred, `waits for X to be idle` in the log) while a busy model holds it, and is refused (503, with
  the figures) when it cannot fit even then.
- **Read in before registration.** A cold file registered as it is faults its pages in one at a time inside `hipHostRegister`
  (which holds the process's memory map meanwhile): FLUX.2 dev's 35 GB transformer took over 5 minutes that way. GGUF models are
  read ahead in steps (`inference_load_begin`, io_uring); safetensors files are read in by `SafeTensors::register_device` and
  `register_tensors` (the text encoders' layer windows) in 16 MB pieces on 8 threads, then
  registered. Each 2 MB step is read with `MADV_WILLNEED` (single pages), then mapped with `MADV_POPULATE_READ`: populated alone, the
  faults ask for large folios, which on a fragmented memory means a failed compaction each (35.5 GB in 5.0 s against over 35 s). Each page is locked as it comes in (`weights_lock_ahead`, `mlock2` with `MLOCK_ONFAULT`): locked only after the read,
  part of a large file was reclaimed again in between when memory was short, and came back at 0.02 to 0.16 GB/s (FLUX.2 klein 9B, 18 GB: 1.1 s read from the page cache, 2.6 s with the lock and the registration). Not with
  `MADV_HUGEPAGE`: on a fragmented memory every fault then asks for a 2 MB folio and the kernel reclaims and compacts for it.
- **Kept in memory, read at load.** FLUX.2 dev registers its transformer (35.5 GB) and its VAE whole at load, each read in first,
  and a request's LoRA (2.8 GB) whole once. Its text encoder (35.6 GB: the 30 layers of Mistral Small 3.1 it uses, BF16) is
  registered whole by the text stage of a new prompt and released after it (`SafeTensors::release_device`: unregistered,
  unlocked, and the file mapped again over the same range, since `hipHostUnregister` alone leaves the driver's SVM range
  resident). Its pages stay in the page cache, movable and evictable, so the next prompt reads them in quickly. Kept locked
  for good it leaves 100 GB locked and no free block over 64 kB, and the text stage takes 494 s (PLAN.md, Tried and rejected). The text stage's rows of the last 4 prompts are
  kept (31.5 MB each): the same prompt again, with another seed, size or step count, skips the encoder.
- **A dev job starts on a thread** (`f2dev_job_start`): its LoRA's load and its text stage run there, holding the device's run
  mutex, and the server's loop polls it (`Flux2::Job::starting`, the job's stage `preparing`) and goes on answering chats and
  other requests.
- **An image job's prompt expansion is queued, not run in its request** (`expand_begin`, `exp_drive`): the job waits (stage
  `expanding`) while the expander is loaded in steps if needed and its chat runs as an `alone` job of the expander's queue (it
  starts when nothing else runs on that model, and nothing starts beside it, so the caption is a single run's, the one
  `chat()` gives). `expand_seed` (default 0; a number or `random`) seeds it, and the job's options report it. The synchronous
  image routes, and an expander with `--parallel 1`, still expand inside the request.
- Right after a server that held a large registration stops, the driver releases it, and a new load may be slow for a while
  (a 1.6 GB model read at 0.1 GB/s 20 s after such a restart, 3 GB/s a minute later).

### Registration limit (amdgpu SVM) and upstream references

`hipHostRegister` of a whole weight mapping can fail with `hipErrorInvalidValue` (1), and the kernel log then shows
`amdgpu: SVM mapping failed, exceeds resident system memory limit` with `User Buffer Address ... already allocated by SVM`. The
limit is the CPU-visible system RAM (`amdgpu_amdkfd_gpuvm_init_mem_limits`), reduced by resident SVM ranges; gfx1151 runs with
XNACK off, so a registered range must be resident at once. On the host, `amdgpu.no_system_mem_limit=1` (kernel command line,
reboot) clears it; the host's boot line (`/etc/default/grub`, `GRUB_CMDLINE_LINUX_DEFAULT`, the running kernel's command line too) is
`iommu=pt amdgpu.gttsize=131072 ttm.pages_limit=33554432 ttm.page_pool_size=33554432 amdgpu.uni_mes=1 amdgpu.cwsr_enable=1 amdgpu.noretry=1 amdgpu.no_system_mem_limit=1`; `sddev::register_weights` prints the HIP error and the registered ranges when a registration fails. Windowed
registration (one block's tensors at a time) avoids the whole-range charge.

- ROCm/TheRock#9267 (closed completed 2026-11-18, reopen if seen again): gfx1151 mmap-backed upload stalls with those SVM messages.
  AMD's answer: the limit is the resident system RAM, the retry storm is a work item that reschedules itself with no back-off.
  https://github.com/ROCm/TheRock/issues/9267
- ROCm/rocm-systems#10962 (merged 2026-09-23 into develop, CLR): skips host pinning for `hipMemcpy` H2D on unified-memory devices
  (staging instead). It is the `hipMemcpy` path, not `hipHostRegister`; tested on ROCm 7.11.
  https://github.com/ROCm/rocm-systems/pull/10962

## 4. Weights and matmuls

Weights stay in their GGUF blocks; each type has a CPU decoder (tests) and GPU kernels.

- **Float path** (`matvec_<type>`, `matmul_f_<type>`): decode and FMA; any type, any K; used where no int8
  kernel applies (e.g. Q8_0, F16).
- **F16 / BF16 WMMA** (`matmul_wmma_h_<type>`, prefill from 32 tokens): `v_wmma_f32_16x16x16_f16 / _bf16` on
  256-row x 128-token tiles (16 waves) of activations already rounded to the weight type, so the kernel reads 2 bytes
  per activation: in an all-float model the producer kernels write that copy as they write the float output
  (`q8_device.h`, tracked like the int8 copy), else one `round_half_<type>` pass per matmul. It is bound by L2 /
  MALL bytes, not by the WMMAs (~40 TFLOPS from LDS alone, 33-45 in practice). Weight rows a multiple of 2 or 4 KB
  apart (K = 5120, 6144, 17408) put a workgroup's loads in the same memory channels: each row block starts its K
  loop at a different chunk (13 per block), so the blocks in flight spread over the channels. `matmul_wmma_f_<type>`
  rounds float activations itself, for callers without a scratch.
- **Int8 path** (`matvec_q8_<type>`): the activation is quantized once (by the producing kernel, `q8_device.h`)
  to ggml's activation format for the weight type (Q8_0 for ROCmFP4, Q8_K for K-quants); weights are decoded
  four values at a time into packed int8 (`v_perm` codebook lookup for ROCmFP4) and multiplied with
  `v_dot4` (`__builtin_amdgcn_sudot4`); float scales per block. ROCmFP4 needs K % 64 (FAST: % 128), K-quants
  K % 256. `L` lanes per row (4..32) by K and the launch's row count; *virtual lanes* keep the 32-lane batched
  summation order for every L.
- **Few tokens** (`matvec_q8t_<type>`, 2–4 tokens): weights decoded once, applied to each token with the
  single-token order (speculative verify passes, the 2-row LM head).
- **Grouped** (`qmatvec_launch_q8_multi[_t]`): up to four matrices on the same input in one launch (DeltaNet
  qkv/z/alpha/beta, attention q/k/v, HC down + inject).
- **Batched** (`matmul_q8_<type>`, tiles of 16 tokens) and **WMMA** (`matmul_wmma_<type>`, int8 WMMA tiles of 64
  tokens × 128 rows for ROCmFP4 / FAST, × 64 rows for K-quants, from 32 tokens): prefill.
- **Experts** (`matvec_q8_id_*`, `matmul_q8_id_*`, `matmul_wmma_id_*`): expert-indexed; prefill batches of 8+
  tokens are grouped by expert (`moe_group`) into tiles (up to 64 entries on the WMMA path, so a 1,024-token
  batch reads each expert's weights about once; 16 otherwise); an id of -1 selects an extra matrix (the shared
  expert as one more slot when generating).
- **LM head**: on the last row only (two rows in a verify pass); a float head is read through an int8 (Q8_0) copy, half an F16 head's
  bytes a token (`inference_set_lm_head_q8`, `INFERENCE_LM_HEAD_Q8=0`: off; argmax equal at 99-100% of positions,
  perplexity +0.04-0.06%, `tests/head_q8_verify`).

Supported weight types: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K–Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4, ROCmFP4 and ROCmFP4_FAST; int8 kernels (single
token, batched, WMMA dense and expert) for all but the float types. Types that share a layout share the kernels
through a small policy struct: the 36-byte pair family (ROCmFP4, Q4_0, IQ4_NL, NVFP4), the 17-byte quad family
(ROCmFP4_FAST, MXFP4), a block per lane (Q4_1, Q5_0, Q5_1) and the K-quants (with IQ4_XS, which also reads Q8_K
activations). The IQ1 / IQ2 / IQ3 / TQ super-block types share one set of kernels over a policy that decodes a
32-value sub-block to int8 (codebook lookups in `iq_grids.h`, generated from ggml by `tools/gen_iq_grids.py`; IQ1's
±1/8 delta folded in as 8·g ± 1) with an integer scale per 16 values, so the integer sums are ggml's. NVFP4 from
ModelOpt / compressed-tensors checkpoints carries a global scale per tensor (per expert), `<weight>.scale`: the
loader registers it with qmatvec (`qmatvec_set_out_scale`), and every qmatvec launch on that matrix passes it to the
kernel (`OScale` / `OScaleId`: per matrix, per expert, the shared expert's), which stores sum × scale, the same bits
as llama.cpp's `ggml_mul` after the matmul and no extra pass over the outputs. F32, F16 and BF16 have dedicated
16-byte-load float kernels (F16 / BF16 round the activations to their type first, as ggml). The CPU decoders are
bit-exact against the reference's on real tensors (`tests/dequant_verify`).

**ROCmFP4** (as the reference's `rocmfp4.h` defines it): `Q4_0_ROCMFP4` (type 100) blocks of 32 values in 18
bytes, `qs[16] e[2]`: values 0..15 are the low nibbles (scale `e[0]`), 16..31 the high nibbles (`e[1]`); 4.5
bits per weight. `Q4_0_ROCMFP4_FAST` (101): 17 bytes, `qs[16] e`, one scale; 4.25 bits per weight. A nibble is
a sign bit and an index into `{0, 1, 2, 3, 4, 6, 8, 10}`; a scale byte is UE4M3 at half scale (`ue4m3_half`;
0x7f and above decode to 0). The int8 kernels turn four nibbles into four int8 codes with two `v_perm` lookups
(a positive and a negative 8-entry table, the sign choosing; mask bytes kept ≤ 7, whose behaviour on gfx1151 was
measured) and multiply them with `v_dot4` against the Q8_0 activation, which is quantized exactly as
ggml's CPU does, so each block's integer sum equals the reference's. Large ROCmFP4 / FAST matvecs run at
185–230 GB/s (peak ~256).

gfx1151 has no FP8 / BF8 / FP6 / BF6 / FP4 instructions at all: AMD's RDNA 3.5 ISA (the machine-readable spec
from GPUOpen, 1,517 instructions) has none, and the ROCm assembler (`llvm-mc -mcpu=gfx1151`) rejects them
(checked 2026-10-19). FP8 / BF8 conversions exist on CDNA 3 (gfx942), RDNA 4 (gfx1200), CDNA 4 (gfx950) and
gfx1250; FP4 / FP6 scaled conversions only on CDNA 4 (gfx950) and gfx1250. So OCP FP4 / FP6 / FP8 weights would
need software decodes here; `v_perm` takes 3-bit indices, so the table lookup used for ROCmFP4 does not extend
to 6-bit codes. No model used here needs them.

**Quantizing** (`src/quantize.cpp`, `inference_quantize`): the engine writes its own weight files. Rows of any type
`quant_types.h` decodes are re-encoded on the CPU as F32, F16, BF16, Q8_0, ROCmFP4 or FAST, the same bytes as the
reference encoders without an importance matrix (ggml's `quantize_row_q8_0_ref` and fp16 / bf16 rounding,
ROCmFPX's `rocmfp4.c`: Codebook10 indices, each block's UE4M3 scale by an exhaustive least-squares search outward
from max|x| / 10). The file is compiled with `-ffp-contract=off`, because a fused multiply-add rounds the search's
sums of squares differently and picks another scale on a tie. `bin/rocm-convert` with a GGUF in (Perl:
`ROCm::Inference::GGUF` reads and writes the header, the C encoders do the rows, 64M values at a time, 233 MB
resident on a 32 GB model, all 16 cores) writes a GGUF tensor by tensor without loading a model or using the GPU,
dropping what it reads and writes from the page cache as it goes (`posix_fadvise`), so the served models keep it.
It quantizes the tensors llama-quantize does (matrices, without norms,
routers, convolutions and position embeddings), takes `-t REGEX=TYPE` rules, falls back to F16 for rows that are not
whole blocks, and copies tensors that are already 4-bit (MXFP4 experts) or K-quants unless a rule names them.
With `-r plain` its output is byte for byte llama-quantize's on Qwen3-0.6B and Qwen3.5-0.8B
(`tests/quantize_verify.sh`), at the same speed: CPU-bound at about 75M values a second on 16 cores.
The default recipe, `strix`, writes the token embeddings, the PLE table, the LM head, the DSA indexer and the mHC
mixers as Q8_0: a token reads one row of a lookup table, and the others are single or small matrices. Measured on
Qwen3-30B-A3B from its Q8_0 (wikitext-2 perplexity, 320 chunks of 512; 2026-11-09): Q8_0 8.743 (32.5 GB), every
matrix FAST 8.980 (16.27 GB), FAST with a Q8_0 LM head 8.838 (16.44 GB; decode 83-88 tok/s either way), every
matrix ROCmFP4 8.936 (17.22 GB). Attention K / V as ROCmFP4 (9.157) or kept at Q8_0 (9.013) did not beat FAST,
although ROCmFP4 has ~10% less weight error there (the matvecs are exact: `matvec_verify`), so they take the target.
Perplexity moves by +-2% on such choices without following the precision; the measure for a recipe is the KL
divergence of the quantized model's predictions from the reference's (`perplexity --save-logits` on the reference,
`--kl` on each candidate, the same text and chunks): Qwen3-0.6B from its Q8_0, 40 chunks, recipe `strix` mean KL
0.188 and the same top token at 78.5% of the positions, recipe `plain` 0.221 and 75.9%.

**Converting** (`bin/rocm-convert`, `ROCm::Inference::Convert`): a Hugging Face checkpoint directory (a git clone
with LFS) to one GGUF without llama.cpp and without an intermediate file. `ROCm::Inference::SafeTensors` reads the
shards' headers and rows; `json_decode` (XS) reads `config.json` / `tokenizer.json` in a fraction of a second.
The metadata, vocabulary (byte-level BPE; byte-fallback BPE as transformers' `LlamaHfVocab` reads it;
SentencePiece's `tokenizer.model` protobuf; special tokens, chat template) and tensor names are ports of
`convert_hf_to_gguf.py`'s, per architecture a package with its parameters and tensor map. Every architecture the
engine runs converts: `Qwen2`, `Qwen3`, `Qwen3Moe`, `Llama` (Q / K rows from rotate-half to interleaved, llama3
`rope_freqs`), `Qwen35` / `Qwen35Moe` (Gated DeltaNet: V heads reordered from grouped to tiled, norms as 1 + w,
the MTP block as one more layer), `Qwen4Exp` (Qwen3.8-Flash-Next: hyper-connections, the matmuls on one input
merged as upstream merges them, the QSA indexer, the PLE n-gram table from its shards), `NemotronH` (Mamba-2 /
attention / MoE by the hybrid pattern, latent MoE, the MTP head), `Gemma4` (26B-A4B's layout: K = V full
attention, MoE beside a dense MLP, proportional RoPE as `rope_freqs`), `GemmaEmbedding` (EmbeddingGemma, its
pooling); and two the engine does not run yet: `Glm5Next`, `DeepSeek4`. The decoder-family packages share one
name table (`map_prefix`, which stops on a tensor it has no row for); the transformations are row and column
selections of the source rows (`parts`, `col_blocks`, `hcat`: experts stacked, fused `gate_up_proj` split, V
heads reordered, matrices merged), so even those stream; small computed tensors (`ssm_a = -exp(A_log)`, norms as
1 + w, reshapes) are computed in F32 as torch computes them. MLA's `kv_b_proj` is split into a transposed
`attn_k_b` and `attn_v_b`; for DeepSeek-V4 its own layout, FP8 with E8M0 (power-of-two) block scales, routed
experts as packed FP4 moved bit for bit into MXFP4 (`repack_mxfp4`) and kept so, hash-routing tables as I32. A
checkpoint tensor neither converted nor skipped on purpose (DeepSeek's MTP layer) stops the conversion. A vision
tower (Qwen3.5's `model.visual.*`) is skipped by the text conversion and written by `--mmproj` as its own F32 GGUF
(`v.*` tensors, `qwen3_5_vision.*` keys); `tests/mmproj_verify.py CHECKPOINT MMPROJ` reads it back and compares
every tensor bit for bit with the checkpoint's BF16 widened to F32. A
clone with LFS whose working tree holds only pointer files (no checkout) is read in place: every file the
converter opens goes through `lfs_path`, which turns a pointer into its object under `.git/lfs/objects`. Rows
stream from the shards through the encoders; FP8 weights with block scales (`inference_quantize_fp8_blocks`) are
decoded and encoded in one step, so an FP8 release goes to ROCmFP4 rounded once, with the same policy as for a
GGUF in (one command, one writer). `tests/convert_verify.sh`: as BF16 the output is byte for byte
`convert_hf_to_gguf.py`'s (model-card keys aside) for every architecture, on releases (Qwen3-0.6B,
Qwen2.5-0.5B, Qwen3.5-0.8B, embeddinggemma-300m) and on tiny random checkpoints built from the releases' own
config and tokenizer (`tools/gen_tiny_ckpt.py`: transformers' model of the shrunk config, saved under the
release's tensor names; `tools/gen_glm5next_ckpt.py`, `tools/gen_dsv4_ckpt.py` by hand). One exception, 1 ulp on
a few elements of `ssm_a` and llama3's `rope_freqs`: torch's float `exp` / `pow` are MKL's vector math, not
correctly rounded; ours (`expf`) is. Each to FAST directly is byte for byte the reference's BF16 GGUF re-encoded
(an F32 or FP8 release: our F32 GGUF re-encoded). Dry runs on the real releases' headers convert every tensor:
GLM-5.3-Flash 327 GB -> 171 GB FAST (converted for real, 19 h from a USB disk), DeepSeek-V4-Flash 156 GB -> 152 GB
(MXFP4 experts kept).

## 5. Exactness and WMMA

The batched kernels (`matmul_q8_*`, `matvec_q8t_*`, attention below 16 tokens, the per-token MoE path below 8
tokens) reproduce the single-token sums bit for bit. The WMMA kernels (int8 matmuls from 32 tokens, F16 / BF16
matmuls from 32 tokens, the expert-grouped matmuls, FP16 flash attention from 16 tokens) sum in another order: prefill then differs from
token-by-token decoding in the last bits, which routing near-ties can amplify, but not in accuracy against the
reference (also the F32 router logits in prefill: `matmul_f32_tile`). Their integer dots are exact; ROCmFP4_FAST
(one scale per 32 values) adds a block's two 16-value WMMA dots in int32 and scales once, the same per-block term as
the dot4 kernels, so only the order of the float sum over blocks differs (within ~5e-6 relative of the dot4
kernels). `QMATVEC_NO_WMMA=1` (all), `QMATVEC_NO_WMMA_MM=1` (matmuls), `ATTN_NO_FLASH=1` (attention) switch them
off; the exactness tests against decoding run with `QMATVEC_NO_WMMA=1`.

Prefill is split-invariant with WMMA on (2026-11-08): however a prompt is cut into batches (a prefix reused from
the sequence or the store, `--parallel`'s chunks, the micro-batches), every token gets the bits it gets in the
whole prompt (`tests/split_verify`: every layer of every token and the logits, on Qwen3-0.6B, Qwen3.5-4B and
Qwen3.6-35B; `tests/attn_split_verify`: the attention kernel alone). Before, a cut changed greedy replies in 3 of
16 runs (Qwen3.5-4B, 200 tokens). What it takes:
- A prefill mode (qwen_model's `prefill()` sets it for its forward passes; decoding, verify passes and batched
  decoding keep theirs): every batch size, one token included, takes the large-batch kernels (the WMMA matmuls,
  the expert-grouped MoE path, the 16-bit activation copy; no one- or few-token paths), and flash attention takes
  batches of every size (`qmatvec_set_prefill`, `attention_set_prefill`).
- Flash attention's query tiles are aligned to absolute positions (rows before the batch or past its end are inert
  padding), and its position ranges are sized per tile from the tile's absolute end (max(256, end / 8)), not per
  batch: a token always has the same tile, blocks and ranges.
- In a tile's diagonal block the P V WMMA runs twice, on the even and on the odd positions: the WMMA adds positions
  in pairs, and a pair with one nonzero product rounds differently by the sign of the other, zero, product (p = 0
  times the V of a masked position: the next token's when the batch goes on, else zero). Measured with
  `ATTN_SPLIT_VMOD` in `tests/attn_split_verify`.
Cost (Qwen3.6-35B, 262k context): whole prompts unchanged; a short piece after 30k tokens 57 ms for 8 tokens (was
74), 77 for 20 (was 74), 142 for 100 (was 140). `QMATVEC_PREFILL_SPLIT_VARIANT=1` turns the prefill mode off (A/B;
the kernel changes stay). Accuracy unchanged: perplexity within 0.014% of the all-exact path (100 chunks).

## 6. Models

Layer kinds are classified from the tensors present (never from the index): full attention (`attn_q`) or Gated
DeltaNet (`ssm_alpha`); MoE (`ffn_gate_inp`) or dense FFN.

| Architecture | Models | Blocks |
|---|---|---|
| `qwen2` | Qwen2.5-0.5B / 1.5B / 7B | plain attention with q / k / v biases and no q / k norm (head_dim 64 or 128), dense SwiGLU |
| `llama` | Llama-3.2-1B | plain attention, no q / k norm, RoPE on adjacent pairs (`rope_norm`) with Llama 3's `rope_freqs` dividing each pair's frequency, dense SwiGLU, tied LM head |
| `qwen3` | Qwen3-0.6B | plain attention only (head_dim 128, no output gate), dense SwiGLU; no recurrent state |
| `qwen3moe` | Qwen3-30B-A3B | Qwen3's attention, a 128-expert top-8 MoE with no shared expert |
| `qwen35` | Qwen3.5-0.8B, 4B, 9B, 27B, Qwen3.8-27B | 3 DeltaNet : 1 gated attention (head_dim 256), dense SwiGLU, RMSNorm residual |
| `qwen35moe` | Qwen3.6-35B-A3B, Qwen3.5-122B-A10B | the same with a 256-expert top-8 MoE + gated shared expert |
| `qwen4exp` | Qwen3.8-Flash-Next (177B), Qwen4-35B-A3B | + hyper-connections, PLE, 512 experts top-10 (Flash), sigmoid DeltaNet gate, MTP draft head; Qwen4-35B-A3B's trunk attention is sparse (QSA, `src/qsa.hip`) |
| `gemma4` | Gemma 4 26B-A4B, MedGemma 2 26B-A4B | MoE beside a dense MLP, sliding-window and global attention, a vision tower (section 16) |
| `gemma3` | TranslateGemma 27B and 4B | dense, every 6th layer global, a SigLIP tower (section 16) |
| `gemma-embedding` | EmbeddingGemma 300M | embeddings |
| `nemotron_h_moe` | Nemotron-3 | Mamba-2, attention and MoE layers by a hybrid pattern |
| `glm5-next` | GLM-5.3-Flash | KDA / MLA + indexer, mHC, MoE; experts paged from disk (section 3) |

### Served here, and supported but not served (2026-12-31)

What the deployed server lists (`GET /v1/models`: the files in `MODELS_DIR`, and the options `run.sh` gives it), and what the engine runs
beside it. A chat GGUF of a supported architecture needs no option: put in `MODELS_DIR`, it is found.

**Served:**

| Kind | Models |
|---|---|
| Chat | Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-4B and 0.8B, Qwen3-0.6B, OpenSCAD-Code-Qwen3.5-9B, Gemma 4 26B-A4B, MedGemma 2 26B-A4B, TranslateGemma 27B and 4B |
| Embeddings | EmbeddingGemma 300M |
| Images | FLUX.2 dev, klein 9B (BF16 and NVFP4), klein 4B; Qwen-Image 2.1 and 1; Z-Image-Turbo; MiniMax-H3-Image |
| 3D | TRELLIS.2-4B and TRELLIS.2-Turbo (with DINOv3 and BiRefNet) |
| Speech and audio | Whisper tiny, Nemotron 3.5 streaming ASR 0.6B, Qwen3-TTS, AudioLDM 2 |
| OCR | Nanonets-OCR2-3B |

**Supported, not served:**

| Model | Architecture / option | Why not, and what it needs |
|---|---|---|
| GLM-5.3-Flash | `glm5-next` | the 171 GB GGUF was deleted (2026-12-05); a new conversion and the disk space. Larger than the memory: its experts are paged from disk; no batched sequences and no drafts |
| Nemotron-3 (chat) | `nemotron_h_moe` | no GGUF here; its reply format is not checked against its template |
| Qwen3.5-122B-A10B | `qwen35moe` | no GGUF here (77 GB); two registration failures are open (PLAN.md item 13) |
| Qwen3-30B-A3B | `qwen3moe` | a test file (Q8_0, 32 GB) in `/data/hf/qwen-gguf`, not in `MODELS_DIR` |
| Qwen2.5-0.5B, 7B | `qwen2` | test files (Q8_0) in `/data/hf/qwen-gguf` |
| Llama-3.2-1B | `llama` | a test file (Q8_0) in `/data/hf/llama-gguf`; other sizes are not tested |
| Nemotron streaming ASR 0.6B, English | `nemotron_asr`, `--nemotron` | the 40-locale successor is served in its place (`NEMOTRON_FILE` picks one) |
| sd-turbo | `--sd` | the first image model, superseded; its file is in `MODELS_DIR/combined-test`, and `run.sh` gives no `--sd` |

**In part, cannot be served:** Alpamayo 2 Super (driving): the action expert, the vision tower and the backbone's first layer run and are checked;
no pipeline (PLAN.md item 8). **Not supported:** gpt-oss, deepseek2, glm4, phi3, gemma2 and Mistral as chat models (tabled). Mistral Small 3.1 and Qwen3-8B
run only as the text encoders of FLUX.2.

Attention kernels are compiled for head_dim 64, 128, 256 and 512 (`attn_*_64` ...); `attn_gated` (from `attn_q`'s
shape) selects the [Q | gate] layout and the output gate. Flash attention (prefill) has variants for every query /
KV head ratio: 4 heads per workgroup (ratio a multiple of 4), 2 KV heads (ratio 2, head_dim 128), 2 heads (even
ratios), 1 head (any: Qwen2.5's 7). Prefix reuse and the KV block store resume an
attention-only model at any position / block (no recurrent state, no snapshots).

**Forward pass** (`QwenModel::forward`, T tokens at positions pos0..): the CPU decodes the embedding rows into
the residual, then each layer: norm → token mixer (attention with the KV cache, or DeltaNet with the recurrent
state) → residual add + norm → FFN / MoE → residual add fused with the next norm (`add_rmsnorm`); the LM head
on the last token and one sync. Prefill runs this in micro-batches of up to 1,024 tokens
(`inference_set_prefill_batch`: 16 to 8,192, up to ~10% faster long prompts on MoE models at 4,096, for ~1 MB of
scratch per token on Qwen3.8).

- **Attention**: gated Q (`[Q | gate]` per head), q/k RMSNorm, partial NeoX / IMRoPE, GQA, sigmoid output gate.
  Decode: split-K partial attention over 256-position chunks + combine (with several query heads per KV head: one
  workgroup per KV head over 64-position chunks, reading K / V once for its query heads, F16, Q8_0 or Q4_0 cache (`attention_opts.kv_quant`; each kernel that reads the
  cache has a `_q8` / `_q4` variant); loads never in branches, since
  a load in a branch is waited for before the branch ends); prefill: FP16 WMMA flash
  attention. Gemma-4's sliding-window layers keep at least a Q8_0 cache (their ring, or the whole cache at a
  context too short for one): at 4 bits they carry most of a Q4_0 cache's error (KL from F16 on a chat text, 4,096
  positions: 0.121 all Q4_0, 0.064 with the ring at Q8_0, 0.051 all Q8_0). The model turns any perturbation into
  ~0.07: near-ties in its expert routing (the 8th and 9th router logits 1e-4 apart) compound over 30 layers, and
  llama.cpp's own Q8_0 cache drifts as far from its F16 one (0.068).
- **Gated DeltaNet**: conv1d (state of the last 3 inputs) + SiLU, L2-normed q/k, decay `exp(softplus(alpha +
  dt) * A)` and `sigmoid(beta)`, the delta rule over a 128×128 state per value head (8 lanes per column, shuffle
  reductions), gated RMSNorm (`SiLU(z)`; `sigmoid(z)` for qwen4exp).
- **MoE**: F32 router → softmax, top-k by bitonic sort (ties to the lower index), renormalized weights and the
  sigmoid shared-expert gate (`moe_router`) → gate/up, SwiGLU, down per selected expert → weighted sum + gated
  shared expert (`moe_combine`).
- **Hyper-connections (qwen4exp)**: the residual is 4 streams of `n_embd`. Before each mixer and FFN a *mixer*
  replaces the norm: per-stream RMSNorm with a gamma over all streams (`hc_norm`, also combining the previous
  block's output into each stream with weights `2 sigmoid(inject / 4)`), a rank-320 gate `sigmoid(up(SiLU(down
  / 4)))`, and the mean of the gated streams (`hc_mix`). The final mixer replaces `output_norm`. The up
  projection (K = 320) runs from a zero-padded K = 384 copy so the int8 / WMMA kernels apply.
- **PLE (qwen4exp, layer 1)**: per token, 16 rows of a 320M-row table selected by hashing the 2- and 3-gram of
  token ids (CPU; EOS cuts the n-gram), projected to a key (gating each stream) and a value, plus a dilated
  causal depthwise conv with state (`ple_gate`, `ple_conv`).

## 7. Speculative decoding (MTP)

A nextn sidecar GGUF (`inference_set_draft_model`) holds one more full-attention MoE block with its own
embeddings, final mixer and LM head; a model converted with its MTP block carries the same block after its decoder
layers (`blk.N.nextn.*`, its final mixer `nextn.hc_head_*`), drafted with from the model's own mapping and with the
model's embeddings and LM head (the server's default). Its row at position p combines the token at p and the main model's residual
streams at p − 1 (`eh_proj` per stream); every main forward runs it on its rows, so its one-layer KV cache
follows the sequence. The head drafts k tokens (`inference_set_draft_tokens`: 1–3, or by default 2 or 3 per
pass, whichever gives the most tokens per second by the recent acceptance of each draft position and the
measured pass times): its argmax,
then the head again on that draft with its own output streams in place of the model's (`qwen_model_mtp_drafts`).
Generation decodes `[token, drafts]` in one pass of k + 1 tokens (`qwen_model_forward_verify`), exactly as
single-token passes, keeping the recurrent state after each of the first k tokens (DeltaNet conv / delta-rule
state, PLE conv state and history; `deltanet_mid_states`). Each next token is sampled from its row's logits as
always: while it equals the next draft, that draft is already decoded; at the first that differs
`qwen_model_rollback(keep)` restores the state after the kept tokens. A pass never spans a KV-store snapshot
boundary. Output equals plain decoding for any sampler. On chat replies (acceptance ~0.97): 2.0 / 2.9 / 3.8
tokens per pass with 1 / 2 / 3 drafts (51 / 60 / 65 tok/s vs 34 plain); on prose and Chinese the head guesses
less well and 2 is best; the adaptive default is within ~1% of the best fixed count on each.

## 8. The library layer

- **Sequence**: the model holds one sequence (`n_past`, the token history); `inference_generate_stream`
  continues it: the prompt is appended (or, with `reuse_prefix`, is the whole sequence and the longest common
  prefix is reused), then tokens are sampled, streamed (UTF-8- and stop-string-safe) and decoded until EOG, a
  stop string, the callback or `max_new_tokens`. Every emitted token is decoded, so calls chain.
- **Prefix reuse**: KV rows are just overwritten; the recurrent state cannot be rewound, so prompts leave GPU
  checkpoints of it (`checkpoint_tail` tokens before their end) to restart from.
- **Prompts with pictures** reuse their prefix and use the block store as text does. All rows of a picture hold the same pad token,
  so the sequence and the chain hashes keep a key (< 0) in its place, eight words of the SHA-256 of the picture's bytes and of the
  tower's identity (`inference_prompt_keys`; Perl: `image_prompt(..., reuse => 1)`, `Vision::image_key`). `inference_prompt_reuse`
  first says how far the prompt is held, so the tower runs only on pictures after it, and `inference_set_mm_rows` gives those rows and
  the M-RoPE positions from there on. Rows set without keys (`inference_set_mm` alone) are never reused or stored. A change to the
  tower's or the processor's arithmetic must raise `IMAGE_ROWS` in `Inference.pm`, or stored blocks of the old rows are taken. A Gemma
  picture's rows attend to each other both ways, so no prefill step ends inside one (`qwen_model_image_cut`; until 2026-12-25 a
  chunk's end could split it, which changed answers). Checked by `t/87-image-reuse.t` (Qwen3.5 0.8B and 4B, qwen4, TranslateGemma 4B).
- **KV block store** (`inference_store_open`): every full 256-token block of a sequence is published as a file
  named by the SHA-256 chain hash of its tokens (`<hash>.kvb`, the root hash covers the model and the layout),
  with recurrent-state snapshots (`.rst`) every N blocks (sparser with depth: 8 per doubling past 16 N) and at each
  prompt's last boundary: written there (eager), or held in a state slot per sequence and written when the sequence
  leaves that chain or the store closes (lazy, `inference_store_set_lazy`, the server's default). A new sequence maps
  the longest stored prefix in place (copy on write before writing into shared blocks) and resumes from its
  deepest snapshot; any process sharing the directory benefits. Eviction is deleting files (policy in
  `ROCm::Inference::Store`; a lookup touches the blocks a prompt uses, so LRU keeps a conversation's prefix).
  In the server: `--store DIR`, trimmed to `--store-max` GB after each request, LRU. The deployment runs it on disk
  (`serve.sh`'s `ROCM_STORE_DIR`, an NVMe directory mounted at `/kvstore`, `--store-max 32`); the blocks are mapped
  from their files, so the page cache holds the ones in use. Verified across processes with `tests/store_verify.sh`
  and `t/45-store-lru.t`. A 27B conversation switch: 0.79 s through the store against 36.8 s re-prefilled (12.6k
  tokens).
- **Events** (`inference_set_event_cb`, per model): prefill begin / progress / end, checkpoint, KV-store attach
  and publish, draft verify passes, context full. A struct per event (type, sequence, two counts, milliseconds),
  delivered synchronously on the caller's thread; the callback does no I/O. Without a callback, one null check per
  fire site. With one, the prefill steps are the engine's micro-batches (`qwen_model_max_batch` rows): splitting
  there changes no output, but splitting elsewhere does on the WMMA path (the GEMMs group rows differently; exact
  with `QMATVEC_NO_WMMA=1`), so the hook never splits on its own. The Perl side (`ROCm::Inference`'s
  `set_event_handler`, `ROCm::Inference::Log`) turns events into the server's log lines.
- **Shared library**: `libinference.so.1` contains the whole engine with the code objects embedded; it exports
  only `inference_*`, `tokenizer_*`, `sampler_*`. `make install PREFIX=…` installs it with headers and a
  `rocm-inference.pc`.

## 9. Verification

| Test | Checks |
|---|---|
| `forward_verify` | each engine piece fed the reference's inputs vs the reference outputs; the whole model per layer (4B, 35B) |
| `qwen4exp_verify` | per-layer streams, single layers by teacher forcing, logits; token-by-token / split / restored = prefill |
| `generate_verify` | streaming, stop strings, chat turns with prefix reuse, LM-head option |
| `mtp_verify` | draft acceptance, speculative = plain (greedy, sampled, library) |
| `mtp_own_verify.sh` | a model's own MTP block drafts what the same block as a sidecar drafts; generation with it = without (tiny models) |
| `store_verify.sh` | the KV block store across processes (optionally with a draft head) |
| `convert_verify.sh` | `rocm-convert` vs llama.cpp's `convert_hf_to_gguf.py` (BF16, byte for byte) for every architecture (qwen2, qwen3, qwen3moe, qwen35, qwen35moe, qwen4exp, llama, nemotron_h_moe incl. Super's latent MoE + MTP, gemma4, gemma-embedding, glm5-next, deepseek4) on small releases and tiny checkpoints of the releases' configs; each to FAST directly = from the GGUF; a git-lfs pointer clone (needs torch, transformers and an upstream checkout) |
| `glm5next_verify.sh` | GLM-5.3-Flash on a tiny random checkpoint as FAST (`tools/gen_glm5next_ckpt.py`, `rocm-convert`): the loader binds every block (KDA / MLA + indexer, mHC, dense / MoE FFN); with the oracle (`build/ref_dump_stock` on upstream llama.cpp) the CPU forward pass `src/glm5_ref.cpp` against upstream's glm5-next on that file decoded to F32, every layer teacher-forced (cos >= 0.999, indexer scores, tie positions counted) and end to end; the GPU forward pass (`forward_glm5`, `src/glm5_gpu.hip`): on the float path = the CPU one at every decode step, with `QMATVEC_NO_WMMA=1` prefill = token by token bit for bit |
| `quantize_verify.sh` | the encoders vs the reference's on synthetic rows and real tensors; `rocm-convert -r plain` (a GGUF in) vs ROCmFPX's `llama-quantize` on a whole model (FAST, ROCmFP4, Q8_0): the same bytes |
| `matvec_verify`, `dequant_verify`, `attn_decode_verify`, `kv_verify`, `tokenizer_*`, `sampler_verify`, `capi_smoke` | kernels, decoders, tokenizer, C API |
| `perl/ROCm-Inference/t/*.t` | the Perl binding (GPU tests with `ROCM_INFERENCE_TEST_*`) |
| `mmproj_verify.py` | the vision tower's mmproj GGUF (`rocm-convert --mmproj`) against its checkpoint: every tensor equal bit for bit, the metadata printed |
| `vision_verify` | the vision tower (`src/vision.cpp`, host float32) against transformers on Qwen3.5-0.8B's reference: patch embedding, block 0, the merged features, each row's cosine at least 0.999 |
| `mm_verify` | an image chat through the engine (`inference_set_mm`, the vision features at the pad tokens, Qwen3.5's M-RoPE) against transformers: the last logits' cosine, the argmax, 32 greedy tokens; `mrope_verify` checks the positions |
| `perplexity` | wikitext-2 perplexity as llama.cpp's `llama-perplexity` computes it (logits of every position: `inference_prefill_logits`); `--save-logits FILE` on a reference model and `--kl FILE` on a quantization of it: the KL divergence per position (mean, percentiles), the scored token's probability difference and the share of the same top token (the file is `llama-perplexity --kl-divergence-base`'s format) |
| `passkey` | long-context retrieval: a pass key hidden in wikitext-2 at several depths and context lengths, per KV cache type |
| `regress.sh` (`make regress`, `make regress-full`) | the regression suite in `tests/regress.tsv`: perplexity baselines per model, quant type, KV cache type and context; `forward_verify` with a per-model minimum cosine; `passkey` rows; `matvec_verify`; `attn_decode_verify`; `capi_smoke` |

The regression suite is deterministic (every perplexity reproduces to the last digit); its tolerance (0.2%) is
for intended numeric changes. A change meant to move the numbers re-records them with `regress.sh --update` and
says why in its commit. Models that are not present are skipped.

Models without room for their weights are verified on small random-weight replicas with the real tensor
layout (`tools/gen_qwen4exp_tiny.py`).

## 10. Performance (gfx1151, measured 2026-10-20)

`qwen_demo`, greedy, second run (weights in the page cache); prefill of a 2,427-token prompt; generation of 256
tokens after a short prompt. Runs vary by about ±5%.

| Model | Quantization (size) | Generation | Prefill |
|---|---|---|---|
| Qwen3-0.6B | Q8_0 (0.6 GB) | 184 tok/s | 7,200 tok/s |
| Qwen3.5-0.8B | UD-Q8_K_XL (1.2 GB): Q8_0 / F16 matrices | 120 tok/s | 9,470 tok/s (2026-11-02, F16 WMMA) |
| Qwen3.5-4B | ROCmFP4 (2.9 GB) | 59 tok/s | 1,850 tok/s |
| Qwen3.6-35B-A3B | ROCmFP4 (20 GB), BF16 head | 62 tok/s (more with the int8 head option) | 2,075 tok/s |
| Qwen3.8-27B (dense) | Q4_0_ROCMFP4_FAST (14.6 GB) | 13.8 tok/s (~200 GB/s of weights) | 296 tok/s |
| Qwen3.5-27B (dense) | BF16 (54 GB) | 4.1 tok/s (the bandwidth) | 510-529 tok/s (2026-11-02; stock llama.cpp ROCm pp2048 329) |
| Qwen3.5-122B-A10B | UD-Q4_K_XL (77 GB): Q4_K / Q5_K experts, Q8_0 dense | 22.6 tok/s | 620 tok/s |
| Qwen2.5-0.5B / 1.5B / 7B | Q8_0 (0.7 / 1.9 / 8.1 GB) | 244 / 104 / 27.5 tok/s at 2.4k (llama.cpp ROCm tg128 @ d2048 242 / 103 / 27.8) | 14,442 / 5,776 / 1,440 tok/s (llama.cpp 14,821 / 5,690 / 1,473; 2026-11-04) |
| Qwen3-30B-A3B (qwen3moe) | Q8_0 (32 GB) | 50 tok/s at 2.4k, 30 at 31k with a Q8_0 cache (llama.cpp 49.8 / 30.1) | 2,162 tok/s (llama.cpp 1,357; 2026-11-03) |
| Llama-3.2-1B | Q8_0 (1.3 GB) | 139 tok/s, 125 at 7.5k (llama.cpp 143 / 120 at 8k) | 7,622 tok/s (llama.cpp pp2048 7,888) |
| Qwen3.8-Flash-Next (177B) | Q4_0_ROCmFP4_FAST (94 GB) | 34–38 tok/s; 48–55 with the MTP head | 826 tok/s |

Profiling: `QWEN_PROFILE=1` (per-section times), `rocprofv3 --kernel-trace` + `tools/prof_summary.py` (per kernel).

## 11. The server's per-model settings

Each chat model's `parallel`, `ctx` and `kv_type` come from, in order: its sidecar `NAME.json` beside the model (read at each
load; an unknown key or a bad value fails the load and names the file), the host rules in `perl/ROCm-Inference/bin/rocm-inference-server`
(`@HOST_RULES`: defaults for this host, gfx1151 with 128 GB unified memory; a Qwen3.5 MoE of 60 GB or more gets `parallel` 1,
because a second 122B-sized load under `--parallel 2` fails its `hipHostRegister`), then the global flags. `GET /v1/models`
shows each chat model's `parallel`. A new rule or key is a line in `@HOST_RULES` or `%MODEL_KEY_OK`. `t/71-model-config.t`.

**Metadata.** `GET /v1/models` lists each model with its `kind`, `capabilities`, `endpoints`, `context_length`, `parallel` and
`limits`: a chat model's `logprobs_max` (5) and `prompts_max` (20), a speech model's `input_chars_max`. A transcription model's
`capabilities` are `transcription` and `long_form`, plus `translation` when its vocabulary has `<|translate|>` (read from the
GGUF header by `whisper_caps`; an English-only model has none, and the `translate` task is refused for it).
`t/66-whisper-list.t`. `GET /v1/version` says
what the server is: `api` (the API's version, 1), `build` (the image's `/version`: the project's commit, the rocm-hip commit and
date, the submodules), `kinds` (the kinds served), `features` (raw completions, logprobs, `jobs` with `--jobs DIR`) and `limits`
(the jobs' cache size). Both are under `/rocm/`, so they have the same gate. The limits are the constants at the top of
`perl/ROCm-Inference/bin/rocm-inference-server` that the requests are checked against. `t/60-server.t` checks both.

**Live numbers.** A completion's `timings` (in ms: `prompt_n`, `prompt_reused`, `prompt_prefilled`, `prompt_ms`,
`prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`, `ttft_ms`, `total_ms`) comes with the reply, and
in the usage chunk of a stream. `return_progress: true` in a stream asks for `prompt_progress` chunks (`processed`, `total`,
`time_ms`) while the prompt is prefilled; without it the stream gets the SSE comment `: prefill N%`, which clients ignore.
`GET /metrics` is Prometheus text: the completed requests, the requests running, the models loaded, the GPU's GTT and VRAM
and busy percent (sysfs, amdgpu), the process's resident memory. `GET /v1/status` is what runs now: each model, its request's
phase and prefill progress, the GPU and the process. Both are answered during a generation: with `--parallel 2` or more (the
default) the loop runs them with the other conversations; on the serial path (`--parallel 1`) the token and prefill callbacks
call `Web::Route::pump` (one pass over the sockets, at most every 20 ms), which answers the light routes (`light => 1` in
`route::get`: `/metrics`, `/v1/status`, `/health`) and holds any other request until the generation ends. A pass drives no
pull and no tick, so the other models' work is not interleaved with the generation. `t/36-pump.t` (Web-Route) checks it.

**Stop signals.** The ROCm runtime and the engine start threads of their own, and Perl's signal handler run on one of them
crashes the process (a threaded Perl has no interpreter there). So the server blocks SIGINT / SIGTERM in a `BEGIN` before the
engine loads, every thread inherits the block, and Web::Route's `run` takes them on the server's thread while it waits on the
sockets; the requests running are then cancelled and the server exits with 0. A program the server runs (ffmpeg) is started
with them unblocked (`unheld`). Any other Perl program that loads the engine and sets `%SIG` handlers needs the same.
`t/61-server-signals.t` checks each thread's blocked set; `t/50-signals.t` (Web-Route) the loop.

**Model loads: in steps.** A load runs on the server's thread, and a cold one is nearly all its disk read: Qwen3.8-27B (14.5
GB) loads in 3.3 s from the disk and in 0.36 s from the page cache, Gemma 4 26B in 5.0 s and 0.49 s. So a request for a
`--models-dir` model that is not loaded starts the engine's load in steps (`read_ahead`: `load_begin`, which opens and maps
the GGUF as `load_model` does, and `prefetch_begin` for its vision tower's file) and returns `defer()` (`ahead_wait`; a
client that leaves ends its request, the read goes on). The engine reads the mapping in 16 MB pieces with
`MADV_POPULATE_READ` (after `MADV_HUGEPAGE`, so the page cache keeps 2 MB folios), sent to io_uring as `IORING_OP_MADVISE`,
four in flight: io_uring runs them on its own kernel workers. Every 128 MB it counts the direct compactions that failed
meanwhile (`/proc/vmstat` `compact_fail`, `huge_watch`): more than one for every two 2 MB folios read, and the memory has no
2 MB blocks to give (the locked weights of other models are not moved), so the pieces not yet sent are read
in single pages (`go_small`: 2 MB at a time, `MADV_WILLNEED` then the populate, as the safetensors reader; `MADV_NOHUGEPAGE` alone
still had the faults ask for the file's larger folios), rather than wait at each 2 MB for a compaction that fails and a reclaim that evicts cached pages, the
file's own among them (Gemma 4 26B: 20.6 GB in 373 s, 0.1 GB/s, on 2026-12-22; a cold 14.6 GB GGUF 1.30 GB/s with 6948
failed compactions against 2.59 GB/s and 97). The server's read-ahead line then says how much was read in small pages
(`Load::small_pages`). With 2 MB pages free they are kept: the read is slower (qwen4-35b-a3b 4.6 s against 2.9), the
registration faster (0.3 s against 2.0), and chat 2 to 6% faster (2026-12-24). `INFERENCE_LOAD_SMALL=1` reads in single pages from
the start. It skips the tensors the CPU reads only a few rows of
(the PLE table, and the token embeddings when the LM head is its own tensor; `cpu_rows_only`, which staging skips too):
Qwen4-35B-A3B reads 19.4 GB of its 41.7 GB file. Each round the tick (`ahead_drive`) takes the pieces done and
sends the next (`Load::step`, microseconds), and the loop's wait ends when the ring has more done (Web::Route's `wake`: the
ring's descriptor, `Load::fd`), so the other requests' work goes on at its own pace while the disk reads. Without io_uring
(a seccomp filter, `kernel.io_uring_disabled`, a kernel before 5.18, `INFERENCE_LOAD_URING=0`) the tick reads the pieces
itself for `--load-step-ms` a round (10 ms; 50 ms in a round with nothing else to do). The model is listed `loading`, with
the part read in as `progress`. Once all is read, the request's next run finishes the load on the same mapping
(`Load::finish`: the binding, the registration of the pages read in, 0.05 s for the 27B, and the KV cache: 0.3 s in all).
A load in steps not used within a minute is dropped (its pages stay cached); a stop drops one in progress (after the
pieces in flight). With `--recache` the cached pages are dropped as the files are opened. Measured live (2026-12-14), a
Qwen3-0.6B chat stream (223 tok/s alone) while a cold Qwen3.8-27B is asked for: on io_uring the 27B answers in 3.2 s (read
2.2 s), the stream runs at 198 tok/s during the read and pauses 0.29 s at most (the finish); reading on the server's thread
it is 4.0 s, 58 tok/s and 0.28 s; `--no-readahead` 4.0 s and a 3.4 s pause. No thread of ours and no child:
`hipHostRegister` holds the process's memory map (`mmap_lock`) while it faults a cold file in, so a loader thread would
stall any `mmap` or `munmap` on the server's thread for the whole registration (3.2 s for the 27B in one range; 60 ms a
piece in 64 MB pieces), while a populate lets go of it as it waits for the disk. The other ways measured (`MAP_POPULATE`,
`MAP_LOCKED`, `readahead(2)`, `posix_fadvise`, a `dd` child) are in `PLAN.md`, Tried and rejected. The pattern is the image jobs'
(`f2_job_begin`, `step`, `finish`, driven by the tick). `t/13-load-steps.t` (the binding, both ways) and
`t/65-readahead.t` (the server, both ways, and that it does not spin while it waits; the engine's
`INFERENCE_LOAD_SLOW_MS` paces the pieces so the read can be watched).

**Several models at once: the device shared by time.** With `--parallel` 2 or more, every loaded chat model's jobs run in
the tick, and so does a staged image run's sampler steps (FLUX.2, Z-Image-Turbo, Qwen-Image 2.1, sd-turbo). Each round one of them takes a
step on the device: the one that has had the least device time (`ROCm::Inference::Share`: fair queuing by measured step
time; one that just got work starts at the others' time, so an idle while earns it nothing). Before, every model with
work stepped each round, so a small model's token waited for a large model's whole step (a 256-token prefill chunk of
Qwen3.8-27B is 0.69 s). Now two models each get about half the device, three a third, and a small model takes as many of
its short steps as fit in a large one's. While shared, a model's prompt is prefilled in chunks whose step takes about
`--share-step-ms` (200 ms: the base chunk halved, not below 32 tokens, from the model's measured time per prompt token,
64 before that is known), and for 2 s after the others' work ends (an agent's next request comes right after its last). A
finished stream's response ends in the round of its last piece (a SCALAR piece from the pull), not one round later,
which could be another model's whole step. Measured 2026-12-14, Qwen3-0.6B streaming (220 tok/s alone) beside a
3000-word prompt and its reply:

| beside | small model during the prefill | its longest pause | big prefill alone / with it | big decode alone / with it |
|---|---|---|---|---|
| Qwen3.8-27B, shared | 95 tok/s | 0.22 s | 12.2 / 28.1 s | 14.1 / 6.8 tok/s, small 100 tok/s |
| qwen4-35b-a3b, shared | 99 tok/s | 0.21 s | 3.7 / 7.4 s | 61.6 / 30.4 tok/s, small 95 tok/s |

A new request to the small model during the 27B's prefill has its first token in 0.1 s. A FLUX.2 run takes the device in
pieces of about `--share-step-ms` too (`Flux2::Job->part`, `f2_job_part`, `f2dev_job_part`): a sampler step is a transformer
pass, which `flux2::DitPass` runs a few blocks at a time (klein 4B: 5 double-stream and 20 single-stream blocks, about 210
ms each at 1024 x 1024), and the decode is `zimage::VaeDecode`'s 18 stages (a resnet, the mid attention, an upsampling).
A step at 1024 x 1024 is 5.5 s whole (the decode 2.8 s); before, the 0.6B beside it streamed in bursts with pauses of up
to 5.7 s. In pieces its longest pause is 0.33 s (94 of 219 tok/s on average; the image 24.9 → 48.3 s), a new request
beside an image has its first token in 45 ms, and the pieces give the same bytes as whole steps (the same kernels in the
same order; `t/78-flux2.t`). Z-Image-Turbo the same way (`ZImage::Job->part`, `zi_gen_part`): `zimage::DitPass` runs a
step's 34 blocks (two noise refiners, two context refiners, 30 layers; at most 96 ms each at 1024 x 1024, warm) and
`zimage::VaeDecode` the Flux VAE's 18 stages (at most 326 ms). A step is 2.35 s whole; the 0.6B beside it: longest pause
2.36 → 0.52 s (94 of 220 tok/s; the image 23.6 → 45.0 s), a new request's first token 0.77 → 0.21 s; the same bytes
(`t/68-zimage.t`). A fresh process's first image tunes the step's new shapes (hipBLASLt's plans, `blt::plan_for` and
`gemm_impl`, time the heuristic's candidates): in one call that made two blocks of about 2.5 s; the server spreads it over
the shapes' calls (`SD_BLT_TUNE=spread`, `blt::tune_round`: about 40 ms of candidates a call, the best one so far run
meanwhile, and a candidate whose bits differ from the first one's never chosen, so the bytes are the same), and the longest
block is 0.91 s (the first decode's stages 14 and 15 still 1.0 to 1.5 s, not tuning). Qwen-Image 2.1, generations
and edits (`QwenImage21::Job->part`, `qi21_job_part`): first the conditioning's pieces, the text encoder's 36 layers
(`qwenimage21::Text21Encode`) and, for an edit, before them the vision tower's 27 blocks (`VisionEncode`, Alpamayo 2's
tower too) and after them the VAE encoder's 17 stages (`Vae21Encode`); then the DiT's prefix (the text and condition rows'
keys and values, once: 32 blocks) and each step's 32 blocks (`Dit21`), and the decode's 22 stages (`Vae21Decode`). An
edit's conditioning at 1024 x 1024 was one 11.7 s call (the text encoder over 1064 tokens, 8.9 s of it); its pieces now
take at most 130 ms warm, 5.2 s in all (the text encoder's causal attention moved to `alp_attention`: 98.6 → 28.5 ms a
layer; its int8 ConvRot linears on the matrix units, `qi_linear_i8_wmma` after the fast Hadamard `qi_rotate256`: 130 → 38
ms a layer). The 0.6B beside a generation at 1024 (8 steps): longest pause 5.9 → 0.41 s (5 → 94 of 220 tok/s; the image 26.9
→ 50.3 s), a new request's first token 1.07 → 0.12 s; beside an edit, 10.9 s on its thread before, now 0.32 s in its
conditioning; a fresh process's first edit at a size tunes its new shapes in its first prefix and step blocks (3.1 and
2.9 s in one call; spread, 0.57 and 0.51 s, the edit 38.5 → 39.9 s). The same bytes as the thread's
(`t/73-qwenimage21-job.t`). A shorter target costs the large prefill more (the 27B's took 45 s at 100 ms: smaller chunks
prefill less efficiently, 650 tok/s at 64 against 1150 at 256 on the 35B).
Not in the share: the serial path (`--parallel 1` runs a chat inside its request), and the work on a model's own thread
(qwen-image-1, OCR, transcription, a MiniMax-H3-Image run), which the GPU interleaves as before.
`t/03-share.t` (the share, simulated), `t/65-share.t` (two models served: the small one's rate and pauses during the
large one's prefill; with `ROCM_INFERENCE_TEST_FLUX2`, beside a klein 4B image job).

**Two ways to get an image (qwen-image-2.1).** The synchronous answers (`POST /v1/images/generations`, `/v1/images/edits`)
hold the request until the image is made: a pull response, so its JSON or PNG goes out in 256 KB slices with
`Transfer-Encoding: chunked` (`Web::Route` closes a pull with more than 1 MB unsent). The asynchronous jobs
(`POST /v1/images/jobs`, then `GET /v1/images/jobs/ID`, `GET .../ID/content`, `DELETE .../ID`; `GET /v1/images/jobs` lists)
answer at once and take the image's answer from a file in `--files` when it is done: through nginx, `GET .../content` is
`X-Accel-Redirect` to `/rocm-files/` (the 3D files' route; nginx sends the file with its length), else the bytes with
their length. The jobs run one at a time, driven by `tick` (`img_drive`), and wait for the device like the synchronous answers.
With `--jobs` they are kept over a restart (section 13). The routes are checked by `t/73-qwenimage21.t`, `t/75-qwenimage21-cancel.t` and
`t/77-qwenimage1.t`; section 13 has the device rules that all the jobs share.

## 12. Image to 3D (TRELLIS.2)

`src/trellis_image_to_3d.{h,cpp}` runs the whole pipeline on the device; `src/trellis2_api.h` is its C interface (one job at
a time on a background thread), served as `POST /v1/3d/generations` (a job id at once; `GET .../{id}` polls it, `.../content`
is the model). The stages, each checked against its python oracle (`tests/*_verify.cpp`, `/data/trellis2/oracle_*`):

- **Input:** the image's EXIF orientation applied (`src/image.cpp`); the object cut out by the alpha channel or by BiRefNet
  (`src/birefnet.cpp`: Swin-L, deformable ASPP); cropped to the mask as the ComfyUI workflow does (1.1 margin, 1024 x 1024).
- **Conditioning:** DINOv3 ViT-L/16 (`src/dinov3.cpp`) at 512, and at 1024 for the cascade (`src/trellis_image.cpp`).
- **Shape:** the sparse-structure flow and its decoder (`trellis_ss*.cpp`), the shape-SLAT flow (512; the 1024 cascade adds
  a second flow), the shape decoder's sparse UNet (`trellis_sdec.cpp`), the flexible dual grid mesher (`trellis_mesh.cpp`)
  and `fill_holes` (`trellis_fill.cpp`). All flows use the fused attention kernels (`attn_flash_d128`, `attn_flash_d64`).
- **Textured GLB:** the texture flow and decoder (`trellis_tex.cpp`), CuMesh's simplification (`trellis_simplify.cpp`) and
  chart clustering (`trellis_charts.cpp`) on the device, xatlas per chart, the bake and the GLB (`trellis_bake.cpp`).
- **For printing** (no texture: the mesh-only GLB and the STL): the mesher's surface has holes, faces turned both ways and
  thousands of pieces, so it is rebuilt as a closed solid (`trellis_solid.{h,cpp}`, the `solid_*` kernels): the distance to
  the mesh on a grid of 512 cells across the object, a fill from the border that keeps `close` cells from the mesh (so it
  cannot go through narrow holes), a field whose zero set is the surface `iso` out from the mesh plus plugs over the sealed
  holes, and marching tetrahedra on the Kuhn split (a closed 2-manifold, wound outward, by construction). `close` doubles
  from 4 to 16 when the result is a thin shell (a leak through a wider hole). The mesh says nothing of its inside, so a
  sealed region the fill did not reach is decided by counting walls: rays from it to the grid's border mostly cross an
  even number of walls (the model's own hollow, kept as air) or an odd number (the inside of a solid, filled). Hollow prints
  (walls of at least 2 mm) empty the inside beyond the wall thickness and drill a drain hole per hollow. The simplifier's manifold mode keeps the surface closed (the link
  condition in its cost kernel). `tests/solid_verify.cpp` checks the device against a host reference and the topology.
- **Files:** the finished models are files in a scratch tmpfs (`--files`), sent by nginx (`X-Accel-Redirect`); a job
  belongs to its user (`X-Remote-User`) and has a random 128-bit id.
- **Two models:** `trellis-2` is the 4B model (`DIR/TRELLIS.2-4B`); `trellis-2-turbo` is the distilled one (`DIR/TRELLIS.2-Turbo`,
  the same layout with 4 shape steps and no guidance, about five times faster in them). Turbo also paints in 4 steps at 1024, with
  the texture LoRA of zjwfufu/SMD-TRELLIS.2 (MIT) merged into the 1024 texture flow by `tools/trellis_merge_lora.cpp`; pipeline.json's
  `tex_slat_sampler_1024` holds those steps. 512 keeps the original flow and 12 steps. Measured at 1024, the texture flow of three
  test objects took 157 to 432 s before and 60 to 155 s now. Turbo is served when its directory is complete and is the default
  (a request without `model`); a job keeps its model, and the two load one at a time (each locks its own pages, about 16 GB).

## 12b. FLUX.2 klein 4B: text to image and edit

The sampler runs the noise tokens (the latent grid h/16 x w/16) and the text tokens (Qwen3, layers 9, 18 and 27). An edit
adds the reference picture's tokens after the noise's (`flux2::Options::refs`): their RoPE time is 10 (k + 1), and the
velocity is the noise rows' alone. The reference latent is `zimage::VaeEncode` (FLUX.2's encoder in 15 stages, then the
2 x 2 patchify and the batch-norm). The picture is prepared as diffusers' `Flux2KleinPipeline` does
(`flux2::edit_reference_pixels`: over 1024 x 1024 pixels it is resized to that area, its sides are floored to 16 and it is
centre-cropped). An edit job (`f2_job_begin_edit`, `Flux2->edit_job`) encodes the reference in pieces before the sampler's
steps, so the server shares the device with other models as it does for text to image. The output keeps the picture's
shape at the `size`'s pixel count (`f2_edit_size_within`), or is the picture's own edit size without one. The klein 9B NVFP4
model edits the same way (its DiT is the NVFP4 file, its text stack Qwen3-8B's), and so does the klein 9B BF16 model (since
2026-12-17, with the two-part products of section 12c). Dev edits too (section 12c).
Checks: `tests/flux2_edit_verify.cpp` (the encoder's stages, the pass with the reference, the
sampler and the image, against `tools/flux2_edit_oracle.py`; `--variant` picks the klein 4B, the 9B BF16 or the 9B NVFP4),
`tests/flux2_edit_api_verify.cpp` (the C API and its pieces), `t/78-flux2.t` (`edit_job`), `t/79-flux2-edit-server.t` (the
routes, the 4B), `t/80-flux2-9b-edit-server.t` (the routes, the 9B NVFP4) and `t/83-flux2-9b-bf16-edit-server.t` (the 9B BF16).

## 12c. FLUX.2 klein 9B and dev: precision, LoRA, residency

**The models.** Klein 9B comes as NVFP4 (`FLUX.2-klein-9b-nvfp4/`) and BF16 (`FLUX.2-klein-9b/`, registered whole since 2026-12-25: its blocks' windows cost 3.1 s of a 16.7 s step at 2025 tokens, the
same bits, `build/flux2_step_time`; they stay the fallback when the whole registration is refused); both take
Qwen3-8B's text stack (`Qwen3-8B/`) and ComfyUI's FLUX.2 VAE. Dev is the FP8 transformer (`flux2_dev_fp8mixed.safetensors`, 35.5 GB),
the Mistral-Small-3.1 text encoder (35.6 GB, BF16) on the engine (`flux2::dev_mistral_stack`), guidance 4 and 28 steps by default (50, the reference pipeline's
default, looked no better on the one scene compared and took 21.8 minutes against 12.5: the user's choice, 2026-12-24).
Each is an aux record found in `--models-dir` and loaded by its first request. The C API is `f2_*` (klein, `src/flux2_api.h`) and
`f2dev_*` (dev, `src/flux2_dev_api.h`).

**NVFP4 weights** (the klein 9B file and the unserved dev conversion `tools/flux2_nvfp4_convert.cpp`): E2M1 values with the high nibble
first, E4M3 block scales in blocked 128 x 4 tiles, and a per-tensor `weight_scale_2` (diffusers' own dequantize is wrong for this
layout). `qi_linear_fp4_wmma` decodes each block scale once per tile and the E2M1 magnitude from a nibble table, and splits the
activations into two BF16 parts (hi and lo) for two products.

**Two-part BF16 products.** The all-BF16 models (klein 4B, klein 9B BF16) run each BF16 linear's input as two BF16 parts and two
products (`sddev::linear_bf16_split`), and the attention as `sddev::attention_split` (`sd_flash_attn_split`: K, V and P in two parts;
S = Qh Kh + Qh Kl, O = Ph Vh + Ph Vl + Pl Vh; Q one part). It is the default since 2026-12-17, chosen for the edit's accuracy against f32: the BF16 input roundings were the whole error. The flag is set
per model at load (`src/flux2_dit.cpp`): a model with any FP8 or NVFP4 linear keeps the one-part products, so dev and the NVFP4 file
keep their results. `FLUX2_BF16_SPLIT=0` gives the one-part products for comparison.
The large products (T >= 1024) take one hipBLASLt algorithm by name (`blt::kSplitAlgo` in `src/sd_device.cpp`, 2026-12-25), not the tuner's
same-bits choice, whose first candidate runs at about 5.5 TFLOPS with FP32 outputs: a whole klein 9B pass at 1024 px is 12.1 s against 26.9 s,
a klein 4B one 5.6 s against 13.6 s (`build/flux2_step_time 64 64 2 whole [4b]`).
The choice does not depend on a timing, so a seed gives one picture on every start. When the library does not offer the algorithm, a log
line says so and the tuner chooses. `SD_BLT_NOCALIB=1` gives the old choice; `SD_BLT_CALIBRATE=1` times every candidate and prints its
algorithm bytes (look again after a ROCm update). The edit gates (458 tokens) do not reach these products; the check at this size is
`tests/flux2_dit_verify /data/flux2-klein9b-ref/dit-1024 WEIGHTS`, a full pass at 1024 px against float32 (velocity 0.31% RMS, 0.28% with the
old choice). Its reference: `tools/flux2_bfl_transformer_oracle.py --variant klein9b --h 64 --w 64 --t 0.7 --text .../text-a/stack.f32 --stream`
(a few minutes on the CPU; the weights stay mapped). The klein 4B's: `/data/flux2-klein-ref/dit-1024`, `--variant klein4b` with its own `text-b/stack.f32`
(velocity 0.31% RMS with either choice, 2026-12-27).

**Dev's text conditioning.** The text rows stack the encoder's hidden states after layers 10, 20 and 30, all raw: the encoder has
40 layers, so hidden_states[30] is not the last entry and no final norm is applied (diffusers; ComfyUI's llama.py takes explicit taps
raw). The prompt is FLUX.2's chat template and system message, right padded to 512 tokens; guidance is scaled by 1000; the scheduler
is klein's (dynamic shifting, exponential, the empirical mu). Checked against the public `diffusers/FLUX.2-dev-bnb-4bit` configs and
by `tests/flux2_mistral_verify` (`tools/flux2_dev_text_oracle.py`).

**Dev's results are the original's.** FP8 is the served default and speed work on dev must be bit-identical (the user's decision,
2026-12-16). The NVFP4 conversion runs (28 s a step at 1024 px against FP8's 21.65) but changes the picture's composition.

**The LoRA** (`--flux2-dev-lora`, default the `--zimage` tree's `loras/`; a request's `"lora": NAME`; `GET /v1/models?kind=image` lists each model's LoRAs with their recipes).
`src/flux2_lora.{h,cpp}` maps each module to a dev tensor (whole weights, and q/k/v row slices into the fused qkv tensors);
`flux2::lora_delta` adds the low-rank product after each linear (`apply`). A LoRA's recipe is `turbo` (8 steps, guidance 2.5, fal's
sigma list; the Turbo LoRA) or `plain` (the model's defaults). Its tensors are windowed per block. Checks: `tests/flux2_lora_plan_verify`,
`tests/flux2_lora_delta_verify` (against float64), and `tests/flux2_dit_verify` with the LoRA merged into a float32 reference
(`tools/flux2_bfl_transformer_oracle.py --lora`).

**Dev's residency.** The transformer is registered whole for the model's life. The text encoder is registered for the text stage and
released after it (`SafeTensors::release_device`: unregister, munlock, then a `MAP_FIXED` remap of the file, since an unregistered
range stays resident in the driver), so it is not locked while the sampler runs. A dev job starts on a thread (`f2dev_job_start`,
`f2dev_start_poll`, `f2dev_start_take`: the LoRA's load and the text stage, holding `sddev::run_mutex()`); the job's stage is
`preparing` meanwhile and the server answers. The memory check counts dev as its files plus the largest LoRA (74 GB), and when a busy
model is in the way, dev's load waits up to 300 s for it to be idle rather than load short of memory (`flux2_dev_load`).

**Dev's edit** (`f2dev_job_start_edit`, `Flux2::Dev::edit_job`; `%FLUX2_EDIT`) is served as klein's is, 28 steps and guidance 4 by
default, without a LoRA (not checked with one: 400). It is checked at full depth against float32: `tools/flux2_edit_oracle.py --variant
dev --float-linears` streams the transformer's blocks (each read, dequantised, run and dropped: about 10 GB instead of 128, two minutes
a step on the CPU), so the reference that "does not fit" does. FP8 (`/data/flux2-dev-edit-ref/fp8`): velocity 0.23%, latents 0.63%,
image 0.40%; NVFP4 (`nvfp4`, not served): 0.23%, 1.6%, 1.7% (2026-12-24). `tests/flux2_dev_edit_api_verify` checks its plumbing, `t/86-flux2-dev-edit-server.t` the server's.

**The edit gates** (`tests/flux2_edit_verify`, four steps, against pure float32 references; the user's choice of f32 over the
attention-matched references, 2026-12-16): the first step's velocity 1%, the latents 10%, the image 10%. Four-step latents and images
cannot be gated tighter: a 1e-6 change of the start noise moves them by several percent in the BF16 paths; the per-step velocity is the
stable check. The references: the klein 4B `/data/flux2-edit-ref/a`, the 9B NVFP4 `klein9b-nvfp4`, the 9B BF16 `klein9b-f32`
(0.40% / 7.34% / 5.96% with both two-part splits, 2026-12-17 and again 2026-12-23, bit for bit). `klein9b` is the oracle's default run,
which rounds the linear inputs to BF16: it is not a gate reference (the 9B BF16 file measures 0.80% / 11% / 7.8% against it, the
"failure" of 2026-12-21).

## 13. Jobs and the device

One GPU serves every model in one process, so one model's device work runs at a time, and the server's loop moves it along,
one round at a time (`tick`). A long piece of work is a job: its request answers at once with an id, and the work runs in the
rounds, between the sockets' turns, so no job holds the server for its whole length.

**Image and audio jobs** (`%IMG_JOB`, `@IMG_ORDER`; `img_drive` in `tick`). `POST /v1/images/jobs` and `POST /v1/audio/jobs` queue
a job and answer 202. At most 8 are queued or running (`$IMG_OPEN_MAX`; 429 beyond), and 32 finished jobs are kept with their
answers (`$IMG_KEEP`). Each round `img_drive` polls the running job and starts the next queued one when the device is free.
There are two kinds of run:

- **Staged runs** (`stage_start`, `stage_drive`, `stage_end`): FLUX.2 (klein 4B, klein 9B, dev), Z-Image-Turbo,
  qwen-image-2.1 (generations and edits), sd-turbo, MiniMax-H3-Image and AudioLDM 2. The model's job object gives the run.
  `stage_start` does the text stage (qwen-image-2.1: only the host's part; its encoders run as pieces); then each round
  `stage_drive` runs one sampler step, and after the last one the decode (FLUX.2, Z-Image-Turbo, qwen-image-2.1: a piece of
  about `--share-step-ms` of them, section 11). `stage_end` stores the answer (the PNG, or the WAV of
  an audio job) with `img_store`. A cancel ends the run at its next round. MiniMax's run is on its own thread (`mm_gen_*`):
  its step polls that thread, and the lines the thread logged reach the server's log each round.
- **Model jobs** of qwen-image-1 (`%QI21`): the model's background thread makes the image, and `img_drive` polls it.

The device is marked busy by `%QI21` (running, the job, its aux record). A staged run sets it, and sets the aux record's `busy`
flag when the record exists (Z-Image has none, so its run creates no aux entry). `make_room` evicts only idle records (no queue,
nothing running, not busy), so a model with a job is never unloaded under it. A synchronous image request answers 429 while
another image holds the device, and 503 while a 3D generation, a transcription or an OCR run holds it.

Chat generations are not held by another model's image. A staged run's pieces take turns with the chat models' steps by
device time (section 11, "Several models at once"); a model job's thread (qwen-image-1) shares the GPU with them, and they
are slower while it runs. Only a MiniMax-H3-Image run holds them (`mm_defer`).

**OCR jobs** (`%OCRJOB`, `ocr_job_queue`, `ocr_job_drive` in `tick`, before the image jobs). `POST /v1/ocr/jobs` queues a job
and answers 202. At most 8 are open and 32 finished are kept (429 beyond the open limit). The model's own thread does the
transcription (the C job `ocr_start`, `ocr_poll`, `ocr_take`, `ocr_cancel`), one at a time, as the synchronous `POST /v1/ocr`
does. A queued job is cancelled at once; a running one ends after its current token. A job starts only when no image, 3D
generation or transcription holds the device.

**Transcription** (`$WHISPER_RUN`). `POST /v1/audio/transcriptions` gives the clip to the speech model's thread (`whisper_start`
decodes the WAV and transcribes it there). The request's answer is deferred: its route runs again once a round until
`whisper_poll` reports the thread done, and then `whisper_take` gives the text. One transcription runs at a time; a second one
waits its turn. `whisper_cancel` stops a running transcription at its next decoded token or window (the first window's encoder,
about 0.3 s, has no check), and `whisper_close` cancels a running one before it joins the thread. A client that leaves
(`req_gone`: Web::Route's `client_gone`, at most twice a second) takes its transcription with it: a waiting one leaves the queue,
a running one is cancelled. A failure is kept per thread (`g_error` is `thread_local`), so the caller gets its own error.
`POST /v1/audio/generations` waits on an audio job the same way, and a client that leaves cancels its job (`img_cancel`).

**Deferred answers** (`Web::Route::defer`). A route that cannot answer yet returns `defer()`. The loop keeps the connection,
runs the route again in order once a round, and serves the other requests meanwhile. When nothing is open, a round waits at
most one second for a socket, so the rounds go on while the server is idle. A staged run's step counts as work for the loop,
so the next round does not wait its idle second; MiniMax's step only polls its thread, so it does not count.

**Checks.** `t/66-whisper-job.t` (the transcription job), `t/64-audio.t` (a version request answered during a transcription),
`t/74-audioldm2-job.t` (AudioLDM 2, env-gated), `t/73-qwenimage21.t` and `t/75-qwenimage21-cancel.t` (qwen-image-2.1),
`t/77-qwenimage1.t` (qwen-image-1), `t/78-flux2.t` (klein 4B), `t/68-zimage.t` (Z-Image, env-gated), `t/68-minimax-image.t`
(MiniMax, env-gated), `t/76-ocr-jobs.t` (the OCR job routes, ungated) and `t/76-ocr.t` (OCR, env-gated; its job checks need the checkpoint).

**Queue limit.** A job still queued after `--image-queue-wait` seconds (1800 by default) ends failed; a running job is not limited
(`t/85-image-queue-wait.t`). A job that a restart queued again waits this long from the restart.

**Over a restart** (`--jobs DIR`; `serve.sh`: `ROCM_JOBS_DIR`, by default `/mnt/data3/rocm-jobs`, made by `run.sh`; without it the jobs are in memory only). The image and
audio jobs are kept in `DIR/images`: a record per job (`img_save`: when it is queued, begins, is expanded, and ends), an edit's picture
until its end, and the answers of the 32 finished jobs. `img_load` reads them at the start: finished jobs answer as before, the queue goes on
in its order, and the job that had begun (its model's load counts) starts again from step 1, first, with the same seed: the same picture
byte for byte. It does so once (`$IMG_RERUNS`): a job that ran at two stops ends failed, so that a job that crashes the server does not
do it at every start. Synchronous requests and the OCR jobs are not kept. aicli goes on asking for its job while the server is away
(502, no connection). The 3D jobs are in `DIR/3d` (their stage files up to 1 GB) and resume from their stages. Check: `t/88-image-jobs-restart.t`.

## 14. Live speech recognition (Nemotron streaming)

Words appear as they are spoken, and a revision tier corrects the words already shown. Served with `--nemotron FILE.gguf`
(`run.sh`: `NEMOTRON_FILE`) at `POST /v1/audio/streams`: the client pushes PCM pieces and reads SSE events (`word`,
`word_removed`, tentative and final). The aicli web mic streams into its message box. The transport is our own HTTP stream with SSE,
not LiveKit (the user's choice).

- **Models.** `nvidia/nemotron-speech-streaming-en-0.6b` (English) and the 40-locale successor
  `nvidia/nemotron-3.5-asr-streaming-0.6b`, both the converter arch `nemotron_asr`. The successor's language prompt is in its GGUF
  (`prompt_projector.*`, `prompt_locales`, `default_prompt`); the host reads the vocabulary, the left context and the prompt table from
  the GGUF. A stream's `language` is a locale the model takes (`auto` by default; refused with 400 and the list otherwise);
  `nemotron_session_set_prompt` sets it. The NVIDIA Open Model License is accepted.
- **Layers.** L1 the converter and the host model; L2 the session in the C API, the Perl stream class and the route; L3 the device
  encoder (the default with a GPU; no launch over 50 ms), on its own non-blocking stream at the highest priority
  (`sddev::StreamScope`, `priority_stream_create`), so it does not wait behind a chat's prefill; L4 the revision tier (every 2 s of
  audio, the device's offline pass over the trailing window; `revise` 0 or 2 to 60 s, the web mic uses 8 s); L5 the word events.
- **Settings.** The right context is R=1 (160 ms look-ahead) for English and R=3 for the successor (its checkpoint's). While a live
  stream is open a chat's prompt is prefilled in chunks of 128 tokens (`--prefill-chunk-live`; 256 otherwise), so the loop takes the
  stream's pushes between short rounds; aicli pushes all pending audio in one request (up to 10 s).
- **Checks.** `tests/nemotron_stream_verify` (each streamed chunk's mel and encoder against the oracle at R=0, 3, 6, 13), the ten
  LibriSpeech clips of the reference (`tools/`; WER 5.3% offline and at R=3, 152 words), `t/78-nemotron-stream.t` and
  `t/79-nemotron-server.t`.

## 15. OCR (Nanonets-OCR2-3B, Surya 2.5)

Nanonets-OCR2-3B (Qwen2.5-VL, 3B) runs whole on the engine: the processor, the vision tower, the language model with M-RoPE (temporal
positions as transformers 5.5.1), the C job (`ocr_start`, `ocr_poll`, `ocr_take`, `ocr_cut`, `ocr_cancel`), the Perl binding and the routes
`POST /v1/ocr` and `/v1/ocr/jobs` (`--ocr DIR`; section 13). Pictures are rotated by their EXIF orientation; one of more than 8192 patches
(1.6 megapixels, 2048 merged tokens), such as a scan at 300 dpi, is made smaller to fit (transformers' own `smart_resize` with that
limit). The cache holds 5120 rows (3 GB), prompt and answer together (an answer has 2048 tokens at most). Logits
that are not numbers end the job with an error, not with a text of `!`. JPEG decodes with libjpeg-turbo, as PIL does. The
checkpoint's tensors are 8-byte aligned, so most decoder rows miss the 16-byte GEMV: `qi21_gemv1_bf16u` reads them 16 bytes a lane with
2-byte head and tail reads (`tests/ocr_gemv_skew_verify`). Decode is 55 ms a token. Checked against transformers 5.5.1
(`tools/ocr_qwen25vl_oracle.py`) on six pictures and a 382-token answer through the server (`t/76-ocr.t`).

**Several OCR models** (`--models-dir`). Surya 2.5 is served beside Nanonets: a GGUF of architecture `qwen35` with the character
vocabulary (`tokenizer.ggml.model` = `char`) and `NAME.mmproj.gguf` beside it is an OCR model (`scan`, `ocr_scan`; its record is
`%AUX{"ocr:ID"}`, `surya => 1`), never a chat model. Nanonets is `%AUX{ocr}` (`--ocr`, key `ocr`). `ocr_models` lists them, Nanonets
first; `ocr_record` takes a request's `model` (unknown: 400 naming the choices). An answer's `finish_reason` is `stop`, `length` (cut at
max_tokens) or `repeat` (Surya's loop guard): each model's `finish`; aicli ends such a text with a line that says so. The aux dispatch loads Surya with
`ROCm::Inference::OCRChat` (`aux_load`), the rest as before. A record's `ocr_max` is its max_tokens at most
(Nanonets 2048; Surya 8192) and the value when a request has none; `to_text` says the answer is Surya's HTML as plain text. The memory policy is the aux one: the
record's `info.bytes` (both files) and `cache_bytes` (`OCRChat->cache_bytes`) in `footprint`, `make_room`, `held_back`, `room_for`
and the LRU unload. One OCR job or synchronous transcription runs at a time across the models (`%OCR` keeps the record's key). Checked
with stand-in GGUFs (`t/76-ocr-models.t`), and Surya on the GPU (2026-12-31) on three pictures: 0 of 301 words wrong on a photographed
cookbook page (5.8 s), 0 of 700 on an A4 page at 300 dpi (18.8 s), 13 of 13 lines of a scanned list (1.8 s).

## 16. Gemma 4 vision

`gemma-4-26B-A4B-it-Q4_0_ROCMFP4` takes pictures through `NAME.mmproj.gguf` (`rocm-convert --mmproj` from the official checkpoint,
arch `gemma4_vision`, all 356 tensors bit for bit: `build/gemma4_mmproj_check`). The tower runs on the device (about 0.8 s a picture)
and passes the 30 stages of the host reference against transformers (`build/gemma4_vision_verify`, `GEMMA4_VERIFY_DEVICE=1`); the
preprocessing matches the processor to one level of 255. The image block is attended whole (`attention_opts.img_span`), and
`build/gemma4_image_verify` matches the transformers text reference (16 of 16 greedy tokens). The Perl route `image_prompt_gemma`
expands `<|image|>` into the image block and calls `set_mm_rows` (no M-RoPE). Gemma's processor scales every picture to its soft-token
budget, so the upload path does not shrink pictures (`upload_pictures`, 20 MB cap).

The budget is the model's: 280 soft tokens for Gemma 4 26B-A4B, 1120 for MedGemma 2 26B-A4B (up to 10,080 patches, a 33 x 33 grid of
1089 tokens for a square picture). `rocm-convert --mmproj` writes it as `gemma4_vision.max_soft_tokens` (from the config's
`vision_soft_tokens_per_image`); `g4v_open` reads it from the mmproj or the checkpoint's `config.json`, 280 when neither has it
(`g4v_max_soft`, passed to the preprocessing by `gemma_pixels`).

**MedGemma 2 26B-A4B** (`google/medgemma-2-26B-A4B-it`, the Health AI Developer Foundations terms) is a fine-tune of Gemma 4 26B-A4B:
the same 1013 tensors and shapes, the same tokenizer, Google's later Gemma 4 chat template (the tool-call and turn fixes), and the
1120 budget. It runs on the gemma4 path unchanged. Converted with `rocm-convert ... q4_0_rocmfp4` (14.6 GB; Q8_0 token embeddings,
the strix recipe) and `rocm-convert --mmproj` (2.3 GB, F32). Checked (2026-12-22): its tower on the device against transformers at
the 1120 budget, all 30 stages (`build/gemma4_vision_verify`, `GEMMA4_VERIFY_DEVICE=1`, the soft tokens 3.4e-5 relative L2, the vase
picture, `/data/medgemma/ref-vase`); its template rendered by our Minijinja path equals transformers' `apply_chat_template` on five
cases (plain, system, thinking, multi-turn, tools) except a `null` tool argument (below); text and picture answers through the server. The model list gives it the capability `medical` (`capabilities`, by the model's name), and aicli's `ask_medical` tool
asks the first model with it, so the chat model keeps the conversation and MedGemma answers the medical question.

**Gemma 3 as a chat model (arch `gemma3`): TranslateGemma 27B** (`google/translategemma-27b-it`, a Gemma 3 27B fine-tune for
translation across 55 languages; Gemma3ForConditionalGeneration). `rocm-convert` (`Convert::Gemma3`, after `GemmaEmbedding`) writes
the text model: 62 layers 5376 wide, 32 query and 16 KV heads of 128, every 6th layer global (RoPE base 1e6, positions scaled
down by the linear factor 8: `rope.scaling.*`), the rest sliding over 1024 (base 1e4), norms as 1 + w, the LM head tied to the
token embeddings, and `attention.query_pre_attn_scalar` 168 (the scores scaled by 1 / sqrt(168), not by the head size). The
engine runs it on the gemma path (`load_gemma3`: no V norm, `attn_scale`, the global layers' RoPE through `freq_factors` of the
factor, causal); `add_normed` has a 32-values-a-thread variant (`add_normed_wide`) for its 5376-wide rows, so Gemma 4's kernel keeps
its registers. Converted with `... q4_0_rocmfp4` (15.9 GB, 301 s); checked against llama.cpp's gemma3 on a 21-token prompt
(`build/gemma4_verify`: each layer on the reference's input 0.999999, the logits 0.9995 with the same top token). Its chat template
takes one user item `{type: text, source_lang_code, target_lang_code, text}` per turn (the server's `messages` keeps such items, and the
model list gives the capability `translation`); a conversation in plain messages renders as Gemma's own turns instead (`plain_turns`,
`chat_render`'s `template`), so a chat client that picks the model works too.

TranslateGemma 4B (`google/translategemma-4b-it`) is the same architecture and goes the same way (34 layers 2560 wide, 8 query and 4
KV heads of 256, `query_pre_attn_scalar` 256; 2.5 GB, its tower 1.7 GB): against llama.cpp each layer 0.999996, the logits 0.99989 on
46 tokens and 0.9989 on 2492 (the same top token); its tower against transformers 1e-5. It decodes at 68 tok/s, the 27B at 13 (the
27B reads its 15.9 GB a token, near the memory's bandwidth).

Its pictures (the template's `{type: image, source_lang_code, target_lang_code}` item: "translate the text in the provided image")
go through the SigLIP tower and Gemma 3's projector, `NAME.mmproj.gguf` beside the model (`rocm-convert --mmproj`, arch
`gemma3_vision`, F32: the soft-token norm written as 1 + w, the projection as a linear's [out][in]). The processor
(`g3p_preprocess`, `src/gemma4_preprocess.cpp`) resizes to 896 x 896 with Pillow's antialiased bilinear filter (the aspect ratio
is not kept) and normalizes to [-1, 1]; the tower (`src/gemma3_vision.cpp`, device only) is 4096 patches of 14 x 14 through 27
LayerNorm blocks (the attention is `g4v_attn72` with the queries scaled by 1 / sqrt(72) first), then the 4 x 4 average
(`g3v_avg_pool`), the RMS norm and the projection: 256 soft tokens 5376 wide, about 1 s a picture. `image_prompt_gemma3`
expands each `<start_of_image>` as the processor does (a blank line, the begin token, 256 `<image_soft_token>`, the end token, a
blank line: the text is retokenized with that, so the newlines join as the processor's); the rows go in through `set_mm` and
attend to each other both ways (the gemma path's image blocks). Checked against transformers (`tools/gemma3_vision_ref.py`,
`build/gemma3_vision_verify`: every stage below 2e-5 relative, the soft tokens 1e-5; the processor's pixels at most one level
apart, in 0.06 % of them). The server takes the picture as that item (its data: URL in `url`, `image` or `image_url`) or as a
plain `image_url` part with an instruction (rendered as Gemma turns, the picture as `<start_of_image>`).

## 17. Chat request details and tools

- **Seeds.** A chat request with no `seed` (or -1) samples with a new random seed, logged on its start line; the library's default is 0
  (an internal chat such as the prompt expansion passes its own seed).
- **Model sampling.** A GGUF may carry its own sampling defaults (`general.sampling.temp`, `top_k`, `top_p`, `min_p`); `model_info`
  reads them (a value of another type is logged and left out) and GET /v1/models lists them as a chat model's `sampling`. Per key,
  the request's value wins, else the model's, else the library's default (`merge_sampling`). `sampling_fallback` (an array of
  names) makes the request's value a fallback that the model's own value overrides. Raw completions get the same merge.
- **Loop guard.** A chat reply that repeats one stretch of text for ever is caught by `ROCm::Inference::LoopGuard` (text based, fed the
  pieces as the splitter gives them; a prose period needs 24 repeats over 400 characters, or 8 repeats of a 200-character period; code
  and tool calls need 12000 characters). A loop in the reasoning is closed as an exhausted budget is, once; a loop in the content or a
  tool call ends the reply with `STOP_REPEAT` (finish_reason `length`, `finish_detail` with the repetition, no tool call). On by default
  for chat requests: `loop_guard` in the request, `--no-loop-guard` for the server. `t/17-loop-guard.t`.
- **Thinking levels.** `reasoning_effort` reaches the template as one of the template's own levels (`thinking_levels` in
  ROCm::Inference, cached per template; the start line's `template_effort`): qwen4 takes low, high and xhigh (medium goes to high, max
  to xhigh), Qwen3.8 low, medium and xhigh, DeepSeek V4 high and max; Qwen3, Qwen3.5, Qwen3.6 and Gemma 4 read only `enable_thinking`.
- **`tools/models/rebuild-models.pl`** rebuilds what the server serves under `MODELS_DIR` from a manifest, under `--stage` (never
  `/models`): `list`, `fetch` (resumable curl, sizes and the hub's SHA-256 checked, gated repositories reported), `build`
  (`rocm-convert`, `--mmproj` for a tower; the tower source reads the visual tensors by byte range) and `compare` (size, `--sha`,
  `tests/mmproj_verify.py`). The Qwen towers rebuild byte-identical to `/models`.

## 18. Health records (the machine's sampler)

**What it is.** A thread in `libinference` (`src/health.cpp`, no HIP in it) reads the machine's sensors five times a second:
the CPU and GPU temperature (`k10temp`, the amdgpu hwmon), the SoC, the socket and core power, the GPU's busy percent and
clock, the memory clock, the CPU busy percent (from `/proc/stat` deltas), `MemAvailable`, the GTT in use, the throttle counters
(a bit per counter that grew since the last sample) and, every 10 s, the hottest NVMe. The fields, in this order, are the
contract's (`t, cpu_c, gpu_c, soc_c, power_w, gpu_w, cores_w, gpu_busy, gpu_mhz, mem_mhz, cpu_busy, mem_avail, mem_total,
gtt_used, throttle, ssd_c, read_ms, activity`). A value that cannot be read is `null` (JSON) or `-` (file), never 0.
`throttle` is a sum of bits: 1 prochot, 16, 32 and 64 heat (cores, GPU, SoC); 2, 4 and 8 the power limits, common under load.
`read_ms` is how long the round's reads took. The GPU is read on a thread of its own: when its driver hangs, the GPU fields turn to `null`
after a second and the CPU's go on.

**The activity.** `activity` says what the server runs: one entry per thing that runs (a chat model's step and its phase,
`gemma-4-26B decode`; a load; an embedding; a speech piece; an image, audio, 3D or OCR job and its step, `flux2-dev job step 7/28`),
joined with ` + ` (at most 120 bytes), `""` when idle. The server sets it before the blocking call it describes and clears it
when that ends (the server's side: `act()` in `bin/rocm-inference-server`); the library is told only when the text changes, so
it costs nothing per token. A crash is therefore tied to what ran when the machine died.

**Memory and files.** The last ten minutes are kept in a ring in memory. With a directory (`rocm-inference-server --health DIR`,
which run.sh gives the docker volume `rocm-health` at `/health`; `HEALTH_DIR` on the host instead, `HEALTH_DIR=off` for none)
each sample is a text line in that field order, synced each time while the GPU works and once a second when idle. The
volume's files are kept whole for seven days, then minimum, mean and maximum per 10 s for 90 days (the estimate is about 50 MB a
day, about 120 MB for the old part). A start after a crash logs the last ten seconds before it. A disk that is full is said in the
log, and the sampler goes on in memory. A clean stop writes its stop line: a start that finds a different boot ID and no stop line
(`kind: machine`) or the same boot and no stop line (`kind: server`) records a crash, listed by `GET /v1/health/crashes`.

**The API.** `GET /v1/health/now` is the last sample and the sampler's state. `GET /v1/health/history?since=&until=&step=&max=`
gives the raw samples (`step` 0, from the memory ring or the files) or the means per `step` seconds with `min` and `max`; empty
buckets are left out, so a gap is a gap, and the answer says the step it used when the rows would be more than `max` (3000 at most).
`GET /v1/health/crashes` lists the crashes, newest first. All three are `light`: an answer can wait for a picture's step, the
samples do not, so `since` fills in what was missed. `/metrics` has the gauges `inference_health_*`; `/v1/status` `device` has the
temperatures and the power.

**What a gap means.** Samples come at five a second, so a gap of a second or more in the files is a stall of the sampler or the
machine. Before a crash the records end where the machine stopped: a `server` crash is a server that died with the machine up,
and its last rows show whether the GPU was busy and hot. A gap with no crash after it is a clean stop, or a sampler that was not
running (the server's log says when it did not start).
