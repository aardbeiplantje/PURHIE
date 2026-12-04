# Project Plan: rocm-hip (Strix Halo, gfx1151)

State as of 2026-12-03. This file holds open work only: the next steps, the open items with what is known about them, the leads, the
decisions that still matter, and the measured dead ends. Finished work is in git: the PLAN before this pruning is at `bf8f737`, and the
commits name what was checked. Design: ARCHITECTURE.md.

How the work runs: each open item is a package with its check. The main session briefs it, reviews the commit, reruns the check on `main`,
commits, pushes, and (AGENTS.md) touches `.build-trigger` when the image needs a build. Timing packages run alone on the machine.

## ▶ Next

Refreshed 2026-12-03. Each item names its open part only; finished work is in git (the commits named here) and in Status in brief.

1. **Decisions for the user:**
   - **MiniMax-H3-Image default: decided 2026-12-03, the exact path.** The fast linears stay an option (`--minimax-fast`, a
     request's `"fast"`): 1024 x 1024, seed 42, the sampler 159 s to 82 s, the synchronous image 218 s to 143 s. The fast image
     differs from the exact one (PSNR 26.8 dB on raw PNGs, 2026-12-02): the artifact the user saw (the lower-left rock's shape) is
     that difference. Not run: the exact and fast PNGs at one seed, to see where the difference starts (about 5 minutes of GPU).
   - **Vision (see Audio, vision and image below).** Which chat model answers picture chats (the 27B and 35B towers cost about 5x
     the 4B's: 84 s against 443 s on a 12.6 MP photo), and whether the picture size cap moves from the processor's 16 MP default.
2. **aicli suite, not run on this host.** `aicli.git`: `prove -I. t` in the user's environment for `5f348aa` (the fast argument,
   JSON booleans in native calls) and `c6510a3` (the tool text, t/142's checks). This host has no curl binding for the suite. The
   real-model check of the tool text is done by the user (2026-12-03). Item 18's aicli tests are part of this.
3. **FLUX.2 klein 4B and 9B (item 18):** the 4B's open part is the aicli tests in item 2. The 9B NVFP4's decode was wrong in the
   oracle and the engine (high-first codes, blocked scales: fixed and committed). The server finds the three klein models in
   `--models-dir` and loads each on its first request (measured: the 4B and the NVFP4 9B); run.sh passes no FLUX.2 flags. Open: the
   BF16 9B on the server, all three wanted at once against the memory budget. The image rebuild for `e9429e0` is done
   (`build-watch.log`: exit 0, 2026-12-03 21:53). Open: the serve check of the three klein models in `/v1/models` with no flags,
   after the user's `./serve.sh`.
4. **GLM-5.3 on the GPU pass (item 2):** the divergence fix is not verified (no GPU test here).
5. **Deployment, waiting on the user:** the deployed service check (item 1); the GLM-5.3 CPU measurement in the deployment (item 3).
   Both carried from 2026-11-30; not touched since.
6. **Image jobs and the disconnect fix (item 16):** the builds triggered since 2026-12-01 finished with exit 0 (`build-watch.log`). Open:
   the user's serve check of the image, and the vision decision in item 1.
7. **Open, not scheduled:** `regress-full` (item 5); OCR decode speed at 77 ms a token (item 20: the user's decision, 2026-11-30).

## Status in brief

- **Engine:** runs qwen2, qwen3, qwen3moe, qwen35 / qwen35moe, qwen4exp (Qwen3.8-Flash-Next), gemma4, gemma-embedding, nemotron_h_moe,
  llama and glm5-next (GLM-5.3-Flash, experts paged from disk; on the CPU pass with a block store) from zero-copy GGUF mappings on the UMA.
- **Images, audio, 3D on the engine:** sd-turbo; Z-Image-Turbo (1024 x 1024, nine steps in about 24 s of DiT and VAE; item 17);
  Qwen-Image 2.1 (RGBA, 1024 x 1024 at 40 steps in about 127 s; item 16); FLUX.2 klein 4B (1024 x 1024, four steps, about 37 s; item 18);
  MiniMax-H3-Image; AudioLDM 2; Qwen3-TTS (speech) and Whisper tiny (transcription); vision towers for chat models; TRELLIS.2 image to 3D
  (item 15) with BiRefNet for background removal. On the engine but not served: Qwen-Image 1 (item 16).
- **OCR on the engine:** Nanonets-OCR2-3B (Qwen2.5-VL, 3B) at `POST /v1/ocr` (`--ocr DIR`); 77 ms a token (item 20).
- **Surfaces:** the C API (`libinference.so`), the Perl XS module ROCm::Inference (Minijinja templates), `rocm-inference-server`
  (OpenAI-compatible: chat, raw completions, embeddings, audio, images, 3D jobs, `--models-dir`, `--parallel`, `--flux2`), and
  `bin/rocm-convert`. The AI harness (`./aicli.git`, its own repository) has tools for each generator: `generate_image` takes a `model`
  argument, and klein is listed in its description by hand.
  `run.sh` passes the host's time zone to the container (`TZ`).
- **Deployment:** the image is built from this repository (`docker-bake.hcl`) from GitHub `main`; the user's watcher restarts the container
  from each new image; a build starts when `.build-trigger` is touched. Last completed build: 2026-11-30 16:31 (exit 0) from `7240ba4` (the FLUX.2
  route; the header fix). Before it: 2026-11-29 23:26 (exit 0) from `61cd0fe` (JPEG decoding with libjpeg-turbo, item 20), and
  `1d7d0ff` (the OCR route, `POST /v1/ocr`, 21:17).
- **Tests:** `make regress` (quick tier) passed 47 of 47 on 2026-11-16 (not rerun since); `make regress-full` has not been run. The 3D server
  test `t/72-trellis2.t`: 53 of 53 (2026-11-26). The OCR server test `t/76-ocr.t` (`ROCM_INFERENCE_TEST_OCR`): 20 of 20 (2026-11-29). The FLUX.2 server test
  `t/78-flux2.t`: 8 checks (2026-11-30). GLM's store on the CPU pass: `tests/store_verify` phases 1 to 3 (2026-11-30) and the server.

## Open items

1. **Deployed service check (on the user's host).** `GET /rocm/v1/models`, one short chat through `/rocm/` (the fixup:
   `conv_id` and `id_slot` added), one short speech request. The 3D route works through nginx and the harness (the user,
   2026-11-26). This session cannot reach the service.

2. **KV snapshots during prompt processing, for the large CPU-only models (GLM first, then DeepSeek).** Done 2026-11-30 for GLM-5.3 on
   the CPU pass (`INFERENCE_CPU_ONLY=1`; `5071860`, `e227e8a`, `bf8f737`); DeepSeek not started. The store's blocks are 256 tokens, so
   `--store-snapshot-every 2` gives a snapshot every 512 tokens (the server default 4: every 1024; 0 refuses the store for GLM). The
   store keeps the KDA state (`.rst`, 152.6 MB per snapshot, written at each grid point and the prompt's end) and each block's MLA rows
   (`.glr`, 9.0 MB per 256-token block). A resume restores every block's rows and the deepest snapshot's KDA state. The GPU pass refuses
   a store (`inference_store_open`).
   - Measured through the server (1321-token prompt, greedy): cold 15 min 11 s (prefill 1.5 tok/s, decode 1.0 tok/s). Restarted on the
     store: 1280 tokens reused (5 blocks), 41 prefilled, 50 s, the same reply (reasoning and content). A divergent prompt sharing 512
     tokens: 809 prefilled (11 min 45 s), the same reply as a full run with no store (15 min 42 s). At module level
     (`tests/store_verify`, phases 1 to 3, 1306-token prompt): the same replies; with block 1 deleted, 0 tokens are reused.
   - Open, memory: the memory check counts the 171 GB file as held and the KV for the context (21 GB at the 1M default, so `--ctx`
     matters). A warning only (the model loads and serves), but the CPU pass pages the file, so the count is wrong for this mode.
   - Open, GPU pass: a divergent prompt restarts from position 0 (its KDA state is not rewound); not run on the GPU (next steps, item 4).
   - Open: DeepSeek (not started). Disk: a 10k-token prompt at every 512 tokens is about 2.9 GB of snapshots plus 0.35 GB of rows. Set
     `--store-max` or move the store to a larger disk before a long run.
3. **GLM-5.3 on the CPU in the deployment (user).** Measure tokens per second and `VmLck`, `RssAnon`, `RssFile`, `RssShmem` during a real
   conversation (with the store, item 2, a container restart no longer resets the prefill). Measured here on 2026-11-30 at 1.3k tokens:
   prefill 1.5 tok/s, decode 1.0 to 1.2 tok/s. Earlier, 2.9 tok/s CPU-only (not reconciled with this).

4. **`tests/convert_verify.sh` in full.** Passed 2026-12-03: 27 comparisons, no differences, exit 0 (`/data` had 137 GB free). The
   run's 44 compile warnings about a shadowed `$tc` in `Convert.pm` are fixed (the tokenizer config's variable is `$tkc`).

5. **The full regression tier (`make regress-full`).** It has perplexity rows for models not run here (Flash, the 122B and
   120B files) that need `tests/regress.sh --update` on those rows.

6. **ComfyUI backend: the component API and the node package** (on hold until the engine supports the models; see
   "ComfyUI").

7. **MiniMax-H3-Image:**
   - Check the images against the released pipeline (the timestep convention, t = 1 - sigma; the PDD heads' role). The
     engine's arithmetic is checked (the reference chain matches), but whether the released model is reproduced is not.
   - FP8 as a weight type: not measured (the engine has no FP8 weight type to write; needs an encoder and its operand path).
   - DiT drift from block 30 (the engine's error grows against the fp32 chain). Not chased.
   - The text encoder from the original checkpoint (the Qwen3 LLM through the qwen loader needs the same tensor source
     as the DiT). The user chose the VL encoder.
   - Prompt expansion (the card's step, found 2026-12-02): the released flow expands a short prompt before generating, with
     H3-Image-Context-IR (MiniMax's remote API: not used, it sends the prompt out) or MiniMax-H3-Image-PE (local: a Qwen3.5 fine-tune
     of Qwen3.8-27B, NVFP4, four shards of 17.9 GB). The engine has the NVFP4 type, but `rocm-convert` does not read those
     safetensors. The expander's prompts are in the PE repo's `prompt/t2i/`: a system prompt, a 15.8 KB task template, and sampling
     (thinking on, temperature 1.0, a JSON schema with `expanded_caption` and `aspect_ratio`). A thinking pass per image is long, so
     it cannot run inside the image request (the server's loop is busy meanwhile). The first test, which needs nothing new: send the
     card's own expanded prompt (`examples/request.t2i.json`, about 1,700 characters) at 1024 x 1024, seed 42. A photograph means the
     cartoon came from the short prompt; a cartoon means the engine (open above).
   - Tested 2026-12-02: the card's example prompt at 1024 x 1024, seed 42, through the server: photorealistic, with every object
     of the prompt (the farm-to-table feast, the candle, the wine). So the engine renders realism from a detailed prompt, and the
     cartoon from the short prompt comes from the prompt. One image, one seed; not compared with the card's own output.
   - Speed, measured 2026-12-02 (a 1024 request, seed 42, 218 s sync): the text encoder's load 18 s and the DiT's open 20 s (disk
     reads of 65 and 66 GB, once per image or per new prompt); the six steps 159 s (about 26 s each); the VAE 20 s. Per step the
     linears are about 19 s and the attention about 4 s (the profiler counted the linears twice; fixed). The linears are about
     147 TFLOP a step, so about 8 TFLOPS: below the 19 to 20 TFLOPS the Z-Image notes give the wmma256b kernel on QKV and MLP-up.
     Tried: the hipBLASLt BF16-output path (`linear_bf16_via16`) for the DiT's linears: the output bytes were identical and the
     time unchanged, so it was not taken here (probably hipBLASLt is inactive in this container; not verified), and it is reverted.
     (Superseded below: hipBLASLt does run here; the fast path is the default.)
     Done 2026-12-02: the DiT stays open between images (`mm_release` closes it; the server releases it after 300 s without an
     image, and a new prompt's encoder closes it: the two are not resident together). The default path is bit-identical to before
     (checked: the same PNG bytes for seed 42). In the test the saving was about 1 s, because the file was in the page cache; from
     storage the open is about 20 s, so the saving is that much per image of the same prompt. Memory: 66 GB pinned while it is open,
     which the chat models' memory check does not count (the 300 s release limits it).
     The GEMMs: the DiT's linears ran in 256-row launches (`MMDIT_UBATCH`), which keeps the large-token GEMM paths (T >= 1024) off,
     so they run at 5.5 TFLOPS. The fast linears (hipBLASLt, `linear_bf16_via16`, output in BF16) are an option from 2026-12-02 (the
     server's `--minimax-fast` makes them the default; a request's `"fast": true|false` chooses per image; aicli's generate_image
     has the argument, `5f348aa`). The exact path is the default again from 2026-12-03 (the user's decision: the checked numbers).
     Their launches are capped at 2^38 multiply-adds (about 2300 rows on
     the QKV, 3000 on the FF): one launch over all 9216 rows took 64 ms on the QKV, over AGENTS.md's 50 ms. Measured on 1024 x 1024,
     seed 42: the sampler 159 s (exact) to 82 s, the sync image 218 s to 143 s, the job 102 s with the prompt cached; the job's PNG
     equals the sync one on both paths; a cancelled job ends at -2. (A first cut with 1152-row launches gave a 110 s sampler.)
     The fast image differs from the exact one: PSNR 26.8 dB, max difference 248 levels. Its fidelity against the release is
     still open (item 7).
     The canvas stays as the release has it.
   - Speed: a 1024 request is generated on a 2048 x 2048 canvas (the released pipeline's canvas, `canvas_size`), four times the
     image tokens. The card test took about four minutes; the first request also loads the text encoder (about 18 s) and opens
     the DiT (about 19 s), both per prompt.
   - Next, in order: (1) the build with the logging (triggered 2026-12-02 11:01): read the per-phase times from the log; (2) a
     hand-written photographic description of a cat at the same settings, to confirm the prompt sets the style; (3) the
     expander: a local chat model with the card's system prompt and task template (no download, a different model from the
     PE), or the PE model (18 GB NVFP4, needs the converter); (4) MiniMax as an image job, as qwen-image-2.1 has (the
     synchronous request holds the server for minutes), and cancelling when the client leaves; (5) the released edit mode
     (`edit.py`: reference images), not started.
   - 2026-12-02, later: sizes up to 2048 x 2048 are accepted and checked (server and aicli); the answer names the size used.
     aicli no longer forces 1024 for minimax-h3-image, so the expansion's ratio sizes the picture; `expand` false is for a
     strict prompt. `tests/mm_job_verify.cpp` (`make build/mm_job_verify`) checks the job's pixels against the synchronous
     pipeline and a cancel. Run on the GPU here (2026-12-02, after installing libjpeg-turbo8-dev): at 1024 x 1024 and at
     2048 x 2048 the job's PNG pixels EQUAL the synchronous pipeline's for seed 42 (sync 224 s and 217 s; job 192 s and 182 s;
     the second run reuses the cached prompt), and a cancelled job ends at -2 after its first step is refused. A 1024 request is
     rendered on the same 2048 canvas as a 2048 one, so the two cost about the same. The expansion runs without thinking now
     (`--expander-thinking` defaults to 0): on the 4B, a probe of three short prompts (2026-12-02) gave usable JSON in 8 to 10 s,
     captions of 690 to 950 characters and the ratios 3:4, 3:2 and 4:3. With thinking (2048 tokens) it took 60 to 66 s and the
     captions were no better, and its ratios differed (4:5, 3:4, 4:5). The expansion still runs in the loop, but for seconds, not
     minutes. Open: the 27B expander, which the probe did not run; the probe script was in the scratchpad.
   - The expander is on by default (2026-12-02): `serve.sh` passes `--expander Qwen3.5-4B-ROCMFP4` (the served 4B: a quicker thinking
     pass; the PE is a Qwen3.8-27B fine-tune, the closer match) with `--expander-prompts /models/expander-prompts` when the release's `task_prompt.txt` is in
     `MODELS_DIR/expander-prompts`; `EXPANDER=` turns it off. aicli's `generate_image` has the `expand` argument (true, false or
     empty) and names the caption in its result. Not tested with a model yet, and the 504s of 2026-12-02 (chat requests while an image runs): nginx's `proxy_send_timeout 10s` fired, since the single
     server takes no connection during a synchronous MiniMax image (195 s at 2048 x 2048: six steps of about 20 s; the
     partial requests after it are the 400s). Quick fix: 300 s in `nginx.conf` (done 2026-12-02). Proper fix, written 2026-12-02 and
     not yet run on the GPU: the image on its own thread (`mm_gen_*` in `minimax_pipe.cpp`, as qwen's `qi21_*`), the request
     held as qwen's (`mm_image_pull`: the status at once, the body when made, cancelled when the client leaves), and the text
     generations wait (`Web::Route::defer`) until it is done: option (a). To check on the GPU: the thread's PNG equals the
     synchronous one for the same seed (`mm_generate` runs the same body), chat and the image's log lines flow meanwhile, and a
     client that leaves stops the image before its next step. The first 504 of 2026-12-02 (10:13Z, an image request)
     is still unexplained: `nginx.conf`'s `/rocm/` has `proxy_read_timeout 900s` (since 2026-11-16), and the `sum=` suffix is
     aicli's (ai.pm).

8. **Alpamayo 2 (Edge and Super).** Licence: OpenMDW-1.1 weights (gated on Hugging Face), Apache-2.0 code. The modeling code is
   at `NVlabs/alpamayo2` (Super: `src/alpamayo2_super`) and `NVlabs/alpamayo2-edge` (Edge). Attached (2026-12-01, read only; pushes
   refused: the Claude GitHub App is not installed for the aardbeiplantje copies): `aardbeiplantje/alpamayo2` (Super, HEAD `5977692`,
   cloned to `/work/rocm-hip/alpamayo2`) and `aardbeiplantje/alpamayo2-edge` (Edge, HEAD `02f55a7`, `/work/rocm-hip/alpamayo2-edge`).
   Both clones are untracked in this working tree. The upstream `NVlabs/alpamayo2` itself was refused by `add_repo` (it needs push
   access). Edge: the weight headers are read
   (the language model: 28 layers, hidden 2048, 16 query / 8 KV heads of 128, `relu2` MLP, M-RoPE `[24, 20, 20]`, vocab 135168; the
   vision tower: 27 layers, hidden 1152, 16 heads, learned absolute positions; the action expert: 28 layers, hidden 512, non-causal
   attention over the VLM's keys and values).
   Super (`nvidia/Alpamayo2-Super`, card and `config.json`, read 2026-12-01): a Qwen3-VL-style backbone (the card says it is developed
   from Cosmos 3 Super Reasoner): the text model 64 layers, hidden 5120, intermediate 25600, 64 query / 8 KV heads of 128, SiLU,
   vocab 155776, M-RoPE `[24, 20, 20]`, rope_theta 5e6; the vision tower 27 layers, hidden 1152, intermediate 4304, 16 heads, patch
   16, merge 2, deepstack indices [8, 16, 24], output 5120; the action expert: hidden 1536, 16 heads, head_dim 128, non-causal over
   the backbone's keys and values; `PerWaypointActionInProjV2` (hidden 512, 2 layers, 20 Fourier features); the action space
   `UnicycleAccelCurvatureActionSpace` (64 waypoints, 0.1 s apart, 6.4 s); discrete trajectory tokens (future 3000, history 1000).
   The sampler is flow matching, Euler, 10 steps by default; classifier-free guidance off by default (weight 3.0). BF16 safetensors,
   15 shards, 71.6 GB (the card says 34B parameters, the metadata 36B). The card's test: one H100 80GB, about 70 GiB peak (seven
   cameras, four frames each, one sample, 10 steps, no guidance); six cameras not profiled. Needs PyTorch >= 2.8, transformers >=
   4.57.1, CUDA 12 with nvcc, flash-attn, Python 3.12; no TensorRT or NeMo. Inputs: multi-camera frames and ego-motion history with
   timestamps, plus text. Outputs: text (reasoning, VQA, meta-actions, grounding) and a trajectory of 64 waypoints. Read 2026-12-01
   from the weight index (1775 tensors) and the shard headers (range requests; no weight read): the names are the HF Qwen3-VL
   layout: `vlm.model.language_model.layers.N.*` (64 layers: q_proj [8192, 5120], k_proj [1024, 5120], QK norms [128], gate_proj
   [25600, 5120]), `vlm.model.visual.*` (27 blocks: qkv [3456, 1152], fc1 [4304, 1152], pos_embed [2304, 1152], merger fc2
   [5120, 4608], deepstack_merger_list 0 to 2), `vlm.lm_head`, and `expert.expert.layers.N.*` (64 layers: q_proj [2048, 1536],
   k_proj [1024, 1536], gate_proj [6144, 1536]), `expert.action_in_proj.encoder.trunk.0` [512, 60], `expert.action_out_proj`
   [2, 1536]. The engine's Qwen-Image 2.1 code already has the vision tower (`src/qwenimage21_vision.cpp`: the same 27 blocks, 16
   heads, deepstack 8/16/24, 4096 out where Super has 5120) and the Qwen3-VL text model with M-RoPE and deepstack
   (`src/qwenimage21_text.cpp`: 36 layers, width 4096, 32/8 heads, FFN 12288); its names are ComfyUI's `model.visual.*`. So the
   vision and text parts reuse, with the dimensions read from the headers and a name prefix; the expert and the action heads
   are new. Shards: 15 files, 71.6 GB; the free space on `/data` (42 GB at the 2026-11-30 check) cannot hold them. Estimates, not
   measured here, about 4 tok/s at 256 GB/s for the 64 GB of BF16 weights; prefill of the cameras is
   compute-bound and not measured; the 64 GB fit the 128 GB of unified memory without quantization. Stage 1 done (2026-12-01): `tools/alpamayo2/expert_ref.py`, the expert as a reference on the GPU (fp32, torch ROCm): the
   expert's text model (64 layers, width 1536, 16/8 heads, Qwen3-VL text with interleaved M-RoPE) from shards 14 and 15 (717
   tensors, 8.2 GB in `/data/alpamayo2-super`, not in the repo); the action input and output projections; the Euler loop of
   `FlowMatching._euler` (10 steps over linspace(0, 1, 11), x ~ N(0, 1) of 64 x 2). A hand-written layer loop matches the
   transformers path exactly on the first step (max abs diff 0). The prefix cache is synthetic (seeded): the real one needs the
   backbone. The expert attends to the backbone's cache, which holds the prompt AND the reasoning generated up to its EOS
   (`_generate_with_shared_prefill`, `build_expert_pos_ids_and_attn_mask`), so a trajectory needs that reasoning decoded first
   (about 4 tok/s at the bandwidth estimate). Stage 2 done (2026-12-01): `src/alpamayo_expert.{h,cpp}` (the expert on the device: the action input projection, the
   64 layers over the cache, the output head; the attention is `alp_attn_full` in `src/sd_gpu.hip`, non-causal, grouped KV
   heads), checked by `tests/alpamayo_expert_verify.cpp` (`make build/alpamayo_expert_verify`; run from `build/co`) against the
   reference's raw dumps (`tools/alpamayo2/ref_raw.py`): PASS on the 256-row prefix (embeddings 4.8e-4 relative; each step on the
   reference's action at most 4.6e-3) and on the 1024-row prefix with seed 2 (8.3e-4). The gate is the per-step check: the free-
   running sampler is not, because the sampled action is very sensitive to x (a 1e-4 change of the starting noise moves the
   reference's own final action by 5%; the device's bf16 steps at 5e-3 give about 2e-2). Measured 2026-12-01 (`alpamayo_expert_verify`, 256-row prefix):
   a step takes 174 ms of which 66 ms is the 64 attention calls (one block per row and head, the scores in shared memory; a version
   with the query in shared memory and float4 key loads gave nothing, so it was reverted); the rest is the other device calls, each
   synchronised. The expert is still verified on synthetic caches: a real one needs all 64 backbone layers. Stage 3 (2026-12-01), partly done. 3a, the vision tower: `qwenimage21_vision.cpp` now takes the prefix and the merged width
   (`dev_vision_encode_as`; Qwen-Image's entry point is unchanged, and its edit check passes on the rebuilt code: `ALL PASS`);
   `tests/alpamayo_vision_verify.cpp` on the checkpoint's 351 `vlm.model.visual.*` tensors (in `/data/alpamayo2-super/vision-only.
   safetensors`, fetched by byte range: the shard is 4.9 GB and its full download ran at about 1 MB/s): relative 9e-6 on the merged
   tokens and 3e-6 to 6e-6 on the deepstack features (`tools/alpamayo2/vision_ref.py`, transformers' Qwen3-VL vision model in fp32).
   3b, layer 0 with the final norm: `src/alpamayo_lm.{h,cpp}` (the expert's loop at the backbone's widths: 5120, 64 query and 8 KV
   heads, MLP 25600), with a causal attention over the prompt up to 8192 tokens (the same kernel, `alp_attention`, causal). Checked
   by `tests/alpamayo_lm_verify.cpp` on layer 0's eleven tensors (`/data/alpamayo2-super/layer0.safetensors`, 975 MB by byte range)
   and shard 14's final norm, against `tools/alpamayo2/lm_layer_ref.py`: 24 tokens with an image block (relative 2.7e-4 on the
   output, 2e-3 on the keys, 2e-3 on the values), and 300 tokens (2.5e-4, 1.7e-3, 1.5e-3). The M-RoPE positions (`mrope_positions`,
   the image's grid at the current position, the next position after the larger side) are equal to transformers' get_rope_index on
   all 72 values; the rotary tables use the interleaved sections (`mrope_tables`). The layer returns its keys (after the RoPE and
   the norm) and values, per layer, as the expert's cache layout (`[layer][T][8][128]`). The expert takes the prompt's M-RoPE delta
   (its rows at P + delta + t, as build_expert_pos_ids_and_attn_mask): `tests/alpamayo_expert_verify.cpp` on a reference with an
   image prompt (delta -12) passes, per step 3.9e-3.
   Open, and not doable with the storage here: the other 63 layers (about 60 GB of weights; `/data` has about 27 GB free and the full
   checkpoint is 71.6 GB), so the expert's real cache, the reasoning's rows in the cache, and the decode of the reasoning before a
   trajectory (about 4 tok/s at the bandwidth estimate). Open, needs a decision: the multi-camera input API (what the request carries:
   per camera the frames with timestamps, the ego history with its timestamps, the prompt; and what it answers); the card's numbers
   (LingoQA, AlpaSim, minADE) need the dataset `nvidia/PhysicalAI-Autonomous-Vehicles`, which is gated too.

9. **Concurrency (`--parallel`).**
   - The default is `--parallel 2` (2026-12-01; `--draft` and a sidecar `parallel: 1` keep one conversation). So a model's
     MTP draft (its own block or a draft head) is off unless it runs one conversation: the cost of that default until the
     first stage below lands. The serial path (one conversation) answers `/metrics`, `/v1/status` and `/health` between its
     tokens (Web::Route's `pump`); the other requests wait for it.
   - Speculative decoding under `--parallel` (not started; three stages): per-sequence draft-head state and batched
     forward with single-token rows (a bit-for-bit check against the sequential path); verify rows (k+1 per sequence,
     tested against `forward_verify`); per-sequence rollback, and the server's loop with drafts per job. Blocked in the
     engine: `forward_seqs` refuses a model with a draft head, and the head's state is one per model. Measured on
     Qwen3.5-4B (2026-11-18): one sequence 15.8 ms a step, two 23.7 ms (1.33x together); a batched forward of 1 to 4 rows
     has about 15 ms of fixed cost, then 1.1 to 2.2 ms a row. The verify pass's cost is not measured (no MTP head for the 4B
     here), so the break-even is open. The sequential sidecar gave about 38 -> 50 tok/s.
   - Watch on the deployment: the store's resume (the `kv` line's mapped blocks), and `--parallel` on the 27B and 35B.
     `--store-max` 32 or more (one 130k-token 27B conversation is about 14 GB).
   - The 10 identical resends in opencode's log (5 each before two compactions, at about 210k tokens) look like failed
     requests whose replies the log lacks.
   - Shutdown crash (found 2026-12-01, not fixed): with the server under `timeout`, a SIGTERM during a `--parallel 2` stream
     segfaults it in some runs (3 of 18 on `7100e4a`, before the image work; no crash in 6 runs without the wrapper). The cause is not
     found; the path is the parallel job's cancel against the engine at exit.
   - Not done: a disk tier for the store; the store on by default in `run.sh`. Later: several models generating at once; loads off the request path (a request during a cold load waits minutes); fairness and
     queue limits per user; llama-server on the same GPU.

10. **Server identity and logging.** With `--parallel`, the done line's store counters (the `kv` line) are the model's over
    the request, so another job's blocks can show in them. Identity: the user (nginx `X-Remote-User`; the harness's login
    token later, item 15 i), the client address (`X-Real-IP`), the conversation id (`X-LLamaCPP-Id-slot`).

11. **Flash (Qwen3.8-Flash-Next) measurements, in a deployment window** (the model file is 122.8 GB and shares the host's
    124 GB with the deployment):
    - The model's own MTP block as draft head: acceptance and tok/s (`build/mtp_verify F F 128`). If the own block's
      acceptance is worse than the sidecar's, check the base file's `nextn.hc_head_norm` (the sidecar's `output_hc_norm` +
      1.0; the base file is likely right).
    - PLE rows in parallel, in the deployment (`PLE_THREADS`, `MADV_RANDOM`): 30k-token prompts were 400-480 tok/s with
      cold rows read one at a time.
    - `events_test MODEL DRAFT` with the Flash draft (not run).
    - YaRN beyond 262,144 positions (the card reaches 1M by a `factor` 4.0 override): not started (frequencies, attention
      scale, a `--rope-factor` option, a quality check). The 16 GB KV budget caps it at about 600k positions at F16.
    - The fork's qwen4exp is behind upstream's (`recurrent_layers` as indices, not bool flags): the user's to port.

12. **Watch or table:** Qwen4 (not on Hugging Face yet); Qwen3.8-2.4T-A95B (tabled); the memory measurement of the
    deployment's GPU pins (tabled: GLM runs on the CPU).

13. **The Perl suite on the 122B.** `t/10` and `t/15` fail with `hipHostRegister failed (-3)` on an in-process load of the
    122B (the server's load of the same file works); `t/65-models-dir` hung once on a server (killed); `t/70-stage` ran for
    hours (killed). Cause (2026-11-27, this container): a process can hold about 29 GiB registered for the device, and
    `hipHostRegister` answers "invalid argument (-3)" past it. The 122B file is 67 GB; with `--stage` the registered stage is
    66 GB (`/models/combined-test/Qwen3.5-122B-A10B-FAST.gguf`: the GPU reads nearly all of it), so the load fails there too.
    Without staging, `t/10` and `t/15` register the whole map at once. The server works on the user's host, so its limit is
    higher than this container's: the source of the limit was not found here (not the TTM page limit, which is 128 GiB; not
    the cgroup, which has no limit; not `ulimit -l`). To check on a host: `reg_limit`-style, one 1 GB chunk at a time until
    the first `invalid argument`. Tests now take `ROCM_INFERENCE_TEST_STAGE` (a tmpfs directory) for the stage option.
    2026-12-02: the 122B file was deleted to free 63 GB: `/models/combined-test/Qwen3.5-122B-A10B-FAST.gguf` and its second name
    `/data/rocm-work/q35-122b/Qwen3.5-122B-A10B-FAST.gguf` were one file (the mmproj stays). `t/10` and `t/15` read the path from
    `ROCM_INFERENCE_TEST_MODEL`. To run them again: convert the Qwen3.5-122B-A10B checkpoint with `rocm-convert` as
    `q4_0_rocmfp4_fast` (the settings are at the top of `/data/rocm-work/q35-122b/convert.log`) and point the variable at it.
14. **`--parallel 2` and a second big model (122B).** A server under `--parallel 2` that loads one 122B-sized file and then
    another (alpha, beta, alpha under `--models-max 1`) fails at beta's load: `hipHostRegister of 66353926592 bytes (a GGUF
    map) failed: invalid argument (-3)`. `--parallel 1` passes, in one process and across two; so do a single 122B load and
    Flash's two loads. Ruled out: the KV size, the second sequence's logits registration and its recurrent-state
    registration. Not found: what `--parallel 2` changes at load time. The host rule (ARCHITECTURE.md section 11) keeps
    such models at `parallel` 1 until then.

15. **TRELLIS.2 (image to 3D): served; what is open.** The pipeline and its checks are in ARCHITECTURE.md section 12. Last
    numbers: the vase at 512, about 131 s for an STL and 200 s textured; the 1024 cascade about 814 s of stages; the
    solid rebuild 0.7 to 2 s and its simplification 2 to 6 s; the hollow vase at 2 mm walls 31% of the solid's material.
    The user found the engine's 1024 vase about the same as ComfyUI's, if anything sharper.
    - (b) the 1536 cascade the ComfyUI workflow runs (memory is no longer the limit; its time is).
    - (c) the normal-map and AO bakes and their GLB inputs.
    - (d) UnwrapMesh's "pec" segmenter (ours is CuMesh's charts).
    - (e) printing, as the user decided (2026-11-26): a solid request stays solid (the model's own thin sheets are not
      thickened: about 1.2 grid cells, 0.2 mm at 100 mm); a hollow request has walls of at least 2 mm; the model's own
      hollows are kept (open ones through openings wider than about 1.6% of the size, sealed ones by the even wall count;
      tiny ones under min_piece are filled). Crevices narrower than about 1.6% of the size are filled. Not checked on a
      real model with a designed cavity (a whistle): the example's 12 sealed hollows were all tiny.
    - (f) the simplification stops below its target (667k for 700k; python's stops at it).
    - (g) the unwrap (74 s on the vase: xatlas per chart, single-threaded) and the host sorts, to move to the device or
      threads.
    - (h) RemeshMesh (udf, 768) only if wanted: the user prefers the sharper result without it.
    - (i) access by the harness's login (waits on the user: when this project joins the AI harness, `./aicli.git`, or its
      token is accepted by purhie.aardbeiplantje.link). The harness's auth service (`aicli.git/auth.pl`) signs an RS256 JWT
      (cookie `aicli_jwt` or a Bearer token; claims `sub`, `roles`, `acct`: the account's uuid, `sid`, `exp`, `aud` for API
      tokens) and its nginx checks it with `auth_request` to `/auth/verify` (200 with `X-User`, `X-Roles`, `X-Account`).
      Then: this nginx checks the token the same way (or with the harness's public key), sets `X-Remote-User` from
      `X-User` and drops the client's; the models go to `/scratch/<acct>/<job>/model.glb`; `/rocm-files/<acct>/...` is served
      only to a token whose `acct` is that directory. Until then: random job ids, jobs per `X-Remote-User`, the internal
      files location (the identity is only as good as the proxy that sets the header).
    - The solid rebuild's grid stays at 512 for both resolutions: at 1024 the fill's `close` (in cells) let the vase leak,
      and the 26M-face simplification was slow.
    - Lost in the 2026-11-26 `git clean`: `comfy/example.png` (the TRELLIS example input of `tests/image_cond_verify.cpp`
      and `tools/dinov3_oracle.py`) and `comfy/zimage_mve_0000*_.png` (the ComfyUI reference images); the user may have
      them in ComfyUI's input and output folders. The oracle dumps in `/data` are intact.

16. **Qwen-Image 2.1 (served) and its image edit; Qwen-Image 1 (not served).** 2.1 is served: `qwen-image-2.1` on
    `/v1/images/generations` and `/v1/images/edits` (`--qwen-image DIR`), about 127 s for 40 steps at 1024 x 1024 on the BF16 file (the int8
    file is about eight times slower); its checks are `tests/qwenimage21_pipe_verify` (47.28 dB), `tests/qwenimage21_edit_verify` (BF16
    54.55 dB, int8 54.75 dB) and `t/73-qwenimage21.t`, `t/75-qwenimage21-cancel.t`. Open: the decoder's convolutions (1.36 s at 1024: the BF16
    patches 0.38 s, the products 0.6 s; an implicit-GEMM convolution would save most of the patches); the flash attention's registers (open
    leads); the ComfyUI workflow's 25 steps with `simple` and CFG 1 (its own sigmas: not checked). Qwen-Image 1: its server path, and true
    CFG 4 (it needs a negative prompt).
    2026-12-01: the synchronous answers (`/v1/images/generations`, `/edits`) go out in 256 KB slices, chunked (a pull with
    `chunked => 1`: `Web::Route` closes a pull with more than 1 MB unsent, so a 2.5 MB PNG was cut at about 200 KB). The asynchronous
    jobs answer at once: `POST /v1/images/jobs` (the same body; `image` makes an edit), `GET /v1/images/jobs` (the user's list), `GET`
    and `DELETE /v1/images/jobs/ID` (state; cancel: a queued job at once, a running one at its next step), `GET .../ID/content`. A
    completed answer is a file in `--files`, which nginx sends by `X-Accel-Redirect` (checked through a local nginx, JSON and PNG), or
    the bytes with their length. A closed synchronous connection cancels its image at the next step; a job posted after that stayed
    queued until a synchronous request cleared the state (fixed in `47da7bc`). A stop of the server cancels a running image (3.2 s, not
    about two minutes). Measured: a chat completion during a 40-step image took 54 s (decode 0.3 tok/s, the GPU shared) against 0.1 s
    without one: the image takes the device, not a queue. Open: a Perl test for the job endpoints (the live checks are in `/tmp`, not
    the repo); the jobs are in memory (a restart drops them); a limit on the wait of a queued job.
17. **Z-Image-Turbo: what is open.** Served (`--zimage DIR`, `z-image-turbo` on `/v1/images/generations`, steps 9 by default, sizes in
    multiples of 16 from 64 to 1024, 1024 x 1024 by default). The 1024 run: 24.25 s of DiT and VAE for nine steps, about 41 s end to end
    through the Perl module with the load; PSNR 27.45 dB against ComfyUI's output (seed 42). The numbers are in git.
    - The chain's remaining cost: flash attention 0.43 s a step, the attention's FP32 output converted to BF16, the modulation; the
      linear plans are not calibrated (the rule's first candidate is already the fastest class there); the table covers 1024 x 1024
      only (other sizes take the same-bits rule).
    - The warm end-to-end time in the server is not measured against the 30 s target (the model's load dominates the 41 s).
    - Not checked: the 1024 output against diffusers at nine steps (the reference's VAE decode stalled the desktop's graphics ring at
      1024: run it only when the desktop is idle).
    - Unexplained: the BF16 chain and the `SD_ROUND_OUT=1` experiment should match and differ by 1.1 dB (likely the algorithm the tuner
      picked, not proved).
    - `sd_gemm_wmma128` faults on the VAE's conv shape (K 1152, cs_m 1, cs_n = HW): not used, not investigated.
    - Not yet: the memory policy for the pipeline (it stays loaded for the server's life).

18. **FLUX.2 klein 4B (done; open below) and FLUX.2 dev (not started).** Klein: text to image, Apache-2.0, four steps, no guidance, 1024 x
    1024 by default (`flux2-klein-4b`, `--flux2 DIR`). Its files are in `/data/flux2-klein-4b`: the transformer (verified by SHA-256), and
    the VAE and the Qwen3-4B text encoder as links to `/comfyui/vae/flux2-vae.safetensors` and
    `/comfyui/text_encoders/qwen_3_4b.safetensors`. The checks and their commits: the text conditioning (`783a8a9`), the VAE decoder
    (`901fe9e`, relative 6e-6), the transformer (`007ab8e`: the output at the bf16 noise floor, RMS 5.7e-3 at 8 x 8), the sampler
    (`85930e1`; the attention's query rows in launches of 1024 in `8ce6aaf`; the 1024 x 1024 run checked), the server and the C API
    (`91279ab`: `tests/flux2_api_verify`, `t/78-flux2.t`; a live run at 1024 x 1024: 37.4 s, the same picture as the engine's), and the
    aicli listing (`aicli.git` `8eed588`: the model is listed by hand; the default stays z-image-turbo). Open: the aicli tool's own tests
    (they need the Debian packages `JSON::XS` and `Net::Curl`) and a live run through the tool. The float path for bit-level parity is
    tabled (see Tabled).
    Dev: the DiT is on the engine (2026-12-03): the same `dev_dit` as klein, its dims and names read from the file, with the FP8 E4M3
    feed-forwards and single linears (`sddev::linear_f8`), the guidance embedding, and the output AdaLN in (shift, scale) order.
    `tools/flux2_bfl_transformer_oracle.py --variant dev` at 1 + 1 and 2 + 2 blocks: `tests/flux2_dit_verify` ALL PASS (RMS 1e-3 to 3e-3). The
    35 GB file is above the process's registration limit, so the full 8 + 48 run registers each block's tensors as it runs
    (`Options::window`); it completes (15.9 s a call at 64 tokens; the registration is most of it, not yet optimised). Its FP8 mixed
    DiT is `diffusion_models/flux2_dev_fp8mixed.safetensors`; its VAE is ComfyUI's `vae/flux2-vae`, the file klein's VAE links to.
    The text encoder is on the engine (2026-12-03): `flux2::dev_mistral_stack` (`src/flux2_text.cpp`), Mistral-Small-3.1's 30 text
    layers from `text_encoders/mistral_3_small_flux2_bf16` (35.6 GB: each layer registered as it runs), the taps after layers 10 and
    20 and after layer 30 through the final norm (HF's hidden_states[k] in transformers 5.5.1: the last one is normed), right padding
    to 512 as the pipeline pads, the real keys only for the pad rows. `tools/flux2_dev_text_oracle.py` (the public Mistral-Small-3.1
    tokenizer and chat template in `/data/mistral-small-3.1-tokenizer`, BFL's system message and format) and `tests/flux2_mistral_verify`:
    ALL PASS. The tolerance is the oracle's own noise: the same oracle in float64 (`--float64`) differs from the float32 one by RMS
    1.4e-3, 6.4e-3 and 2.9e-2 at the three taps, and the engine is within 2x of that at each (1.75e-3, 6.8e-3, 3.0e-2; the pad rows are
    the noisier, their norms being about 3 against 8 for the real rows). Open: the tokenizer on the engine (the tekken vocabulary is
    the one embedded in the file; the stage check takes the oracle's ids), and FLUX.2's own tokenizer folder (gated, not read: the
    chat template and the right padding are the public Mistral-Small-3.1 files' — to confirm against that folder).
    Needs: the tokenizer on the engine, the sampler with guidance, a server route, and the registration kept across steps.
    Open: the sampler's steps and the LoRA's role (`Flux_2-Turbo-LoRA`).
    FLUX.2 klein 9B NVFP4 (`/models/FLUX.2-klein-9b-nvfp4`, the user's download, 2026-12-03): `flux-2-klein-9b-nvfp4.safetensors` (5.76
    GB, materialized from the repo's local LFS object, sha256 checked) holds 8 double and 24 single blocks of width 4096, txt_in
    [4096, 12288] (a three-layer stack of a 4096-wide text encoder: Qwen3-8B, to confirm), the linears as NVFP4 (U8 packed, F8_E4M3
    scale per 16-element block, F32 per-tensor `weight_scale_2`, F32 `input_scale`; some layers BF16). Done: the NVFP4 linear
    (`sddev::linear_fp4`, sd_gpu.hip `qi_linear_fp4`; `tests/flux2_nvfp4_verify` against diffusers' BFL dequantisation,
    `tools/flux2_nvfp4_linear_oracle.py`: RMS relative 1.1e-6 on `single_blocks.0.linear1` and 2.2e-6 on `linear2`; 510 ms for
    `linear1` at 4608 tokens in 18 launches of 256 rows). Done: the 9B text encoder, Qwen3-8B (`/models/Qwen3-8B`, the five BF16
    shards, 16.38 GB, all 399 tensors in the index's files): `zimage::SafeTensors` maps a sharded set from its
    `model.safetensors.index.json`; `dev_text_encode(_stack)` reads the width, heads, MLP and layer count from the tensors (the 4B
    and 8B both run). `tests/flux2_text_verify` against `tools/flux2_klein_text_oracle.py --hf /models/Qwen3-8B
    --bf16-linear-inputs` (`/data/flux2-klein9b-ref/text-a`): RMS relative 4.7e-5, 8.4e-5, 2.8e-4 after layers 9, 18, 27; the
    4B regression is unchanged. Done: the 9B DiT at full depth (8 double, 24 single; NVFP4 linears, no guidance):
    `tests/flux2_dit_verify /data/flux2-klein9b-ref/dit-full` against `tools/flux2_bfl_transformer_oracle.py --variant klein9b
    --bf16-linear-inputs`; every tap RMS relative at most 1.1e-3 at 64 image tokens (1.1 s on the device) and 1.6e-3 at 1024 (9.4 s), after the decode fix
    (`882aca1`). The BF16 file (`/models/FLUX.2-klein-9b`,
    18.16 GB, complete) at full depth: the taps to the last double block pass (at most 4e-3), the last single block is 3.1e-2
    and the output 2.1e-2 against the float64 reference (`--float64`). The engine's `linear_bf16` at these shapes (K up to
    16384) matches a float64 product of the same BF16 values to RMS 3e-5 (`tests/flux2_bf16_linear_verify`). The bar is below
    this model's rounding floor: the float32 oracle is 3.5e-2 from the float64 one at the last single block, and rounding the
    linears' inputs to BF16 alone moves the float64 output 4.2e-2 (6.4e-2 at the last single block). Open: the engine's image
    attention at the first double block is 6.3e-4 from float64 (the float32 oracle 4.6e-5); a stage bar for the BF16 file has
    to be the measured floor, not 1e-2. The server (2026-12-03): the three klein models are aux records found in `--models-dir`
    (`flux2-klein-4b/`, `FLUX.2-klein-9b-nvfp4/`, `FLUX.2-klein-9b/`; the 9B pair also needs `Qwen3-8B/` and the ComfyUI VAE under
    `--zimage`). Each is listed as usable, loaded by its first request, and unloaded (LRU, `make_room`) when another model needs the
    room; the scan runs at each listing and image request, so a model that appears is served without a restart. The flags
    (`--flux2 DIR`, `--flux2-9b-nvfp4 FILE`, `--flux2-9b FILE`, `--flux2-9b-text DIR`, `--flux2-vae FILE`) give the same models at
    other paths. Measured with `perl` (512 px, seed 0, `--models-dir /models`): the 4B and the NVFP4 9B each load on their first
    request, the images are right (the 4B's sign reads "HELCO", the NVFP4's "HELLO"), and with `--models-max 1` the 9B's load unloads
    the 4B. Not measured: the BF16 9B on the server, and the budget when all three are wanted at once. run.sh passes no FLUX.2
    flags any more (the server finds the models in /models); it warns when the klein dirs are there without ZIMAGE_DIR. The 4B and the 9B pair open with Z-Image and MiniMax in one process (measured 2026-12-03, about 58 GB of
    files; the 9B images are byte-identical to the one-model runs). Both open together and generate (`perl` smoke, 512 px, seed 0): the
    BF16 image is right (a red minifigure with a sign reading "HELLLO"); the NVFP4 image was a dark texture. The cause was the
    NVFP4 decode, in the oracle and the engine alike (so the stage checks passed): the checkpoint stores each code pair high nibble
    first and the block scales in cuBLAS's blocked 128 x 4 tile order, and both read them low-first and row-major. Found by the
    per-layer error (the old decode 1.45 relative to the BF16 weights, uncorrelated; the fixed one about 0.095 on every layer), and
    confirmed by a per-block least-squares scale fit and the to_blocked permutation (99.9% within 10%). Fixed in
    `tools/flux2_nvfp4_decode.py` (the oracle) and `sd_gpu.hip` (`qi_linear_fp4`, `flux2_dit.cpp` `rows()`). Checked after the fix:
    the engine's linear against the fixed oracle at RMS 1e-6 (`flux2_nvfp4_verify`, 1054 rows, ALL PASS); the 2 + 2 block DiT at 256
    px (`dit-blocked2`, every tap PASS); a 512 px sampler with the DiT and VAE only (a correct picture). The 8 + 24 block DiT
    passes every tap at 8 x 8 and at 512 px (1024 tokens). Open: the server's end-to-end NVFP4 image with the text encoder, which
    the container's pinned-memory budget blocked earlier (leftover allocations; a restart may clear it). The tokenizer folder of klein 9B is not local (the oracle used Qwen3-8B's own).
19. **CAD and PCB design (investigated 2026-11-26, not started; the user's question after the whistle case).** A working
    object (a whistle: a windway, a chamber, an edge) is CAD, not a generated mesh. The field's 2026 answer: a model writes
    CAD code (CadQuery or build123d Python, OpenSCAD) that a CAD kernel (OpenCascade) runs into an exact, editable B-rep, then
    STEP or STL; for boards, circuit code (SKiDL, atopile, tscircuit) into KiCad, with placement and routing by tools.
    - Open-weight CAD models: cadrille (ICLR 2026, Apache-2.0; Qwen2-VL-2B; a point cloud, views or text to CadQuery;
      `maksimko123/cadrille`, `-rl`), CAD-Recode (ICCV 2025; Qwen2-1.5B + a point projector; points to CadQuery; CC BY-NC),
      CAD-Coder (MIT; LLaVA-1.5 type; an image to CadQuery; GenCAD-Code, 163k pairs). Text to CadQuery fine-tunes up to 7B;
      CADFusion (Microsoft, research); STEP-LLM (text to STEP; code public, weights unclear). They know the datasets'
      mechanical parts (sketch and extrude, holes, fillets), not organic shapes (TRELLIS's).
    - Blender Python (`bpy`, meshes rather than CAD: free-form and organic shapes, materials, scenes): BlenderLLM
      (FreedomIntelligence; Qwen2.5-Coder-7B fine-tuned on BlendNet; weights' licence to check), MeshCoder (NeurIPS 2025;
      a point cloud through a triplane tokenizer to a Llama-3.2-1B LoRA writing part-based Blender code; release not
      confirmed), LL3M (no trained model: planner, Blender-doc retrieval, coder and a critic that renders and fixes, over
      stock LLMs), and blender-mcp (MIT: an LLM drives Blender over MCP; it runs the generated code unguarded, so a sandbox
      is needed). Fits the same harness tool shape as (a): Blender headless (`blender -b --python`) in the sandbox, the
      render back to the vision model.
    - PCB: no open model designs a board. PCBSchemaGen (a frozen LLM writes SKiDL, benchmarks on GitHub), SchGen (fine-tuned,
      82% valid circuits; weights not confirmed), PCBRouteAgent (routing by agents; large boards still fail). Placement and
      routing: KiCad, Freerouting (open), Quilter and DeepPCB (commercial). Konnect: KiCad tools for an LLM over MCP.
    - The user agrees with this analysis (2026-11-26).
    - Options: (a) tools in the harness (aicli, the user's to approve): a `cad` tool running OpenSCAD or CadQuery code in the
      sandbox to STL/STEP plus a rendered view for the vision model to check, a `blender` tool the same way for meshes, and
      SKiDL / kicad-cli / Freerouting for boards;
      the local chat models write the code (no new model on the engine). (b) cadrille on the engine (Qwen2-VL-2B and a point
      encoder): an image, or TRELLIS's mesh as points, to editable CadQuery. (c) CAD-Recode (non-commercial licence).

20. **OCR: Nanonets-OCR2-3B (Qwen2.5-VL, 3B) on the engine: served at `POST /v1/ocr` (`--ocr DIR`); the checks are in git.** The whole
    path is on the engine (the processor, the vision tower, the language model with M-RoPE, the C API with a background job, the Perl
    binding and the route). Verified against transformers 5.5.1 (`tools/ocr_qwen25vl_oracle.py`): a test page, a portrait page, a banner,
    a small card, a question prompt, and a 382-token answer through the server (`t/76-ocr.t`). Open:
    - Decode: 77 ms a token (a 294-token page takes about 23 s). The user decided to leave it (2026-11-30). 40 ms needs the weight bytes
      halved, which needs a quantised weight path (a numerics decision). The chunked one-row attention and the one-row products are dead
      ends (see below).
    - Pictures are capped at 8192 patches (about 2048 merged tokens; the cache holds 2560 rows, prompt and answer together).
    - JPEG decodes with libjpeg-turbo (as PIL does). The describe answers on two showcase photos are close to transformers' but not
      identical; the JPEG pixel rows differ from the oracle's in 0.24% of values (up to 2 levels, the resize's arithmetic). Every JPEG
      consumer uses libjpeg now; not re-checked there.
    - EXIF orientation is applied to every picture (decision 2026-11-29); the oracle (PIL's convert('RGB')) does not rotate, so a rotated
      photo's check must hand the oracle the rotated picture.

21. **A download script to recreate `/models` (TODO, not started).** `tools/mmproj/fetch_vision.py` (committed with this item) fetches a
    checkpoint's vision tensors into a checkpoint directory; the rest is open. Goal: a script that rebuilds what the server serves under
    `MODELS_DIR`, from the Hugging Face repositories and the ComfyUI tree, with `rocm-convert` and each file's quantization (the file
    name gives it). Inventory of `/mnt/data3/models` (= `/models`) on 2026-12-02:
    - Chat GGUFs: `GLM-5.3-Flash-FAST`, `Qwen3.8-Flash-Next-Q4_0_ROCMFP4_FAST-PLE_Q8_0`, `Qwen3.8-27B-Q4_0_ROCMFP4_FAST`,
      `Qwen3.6-35B-A3B-ROCMFP4`, `Qwen3.5-4B-ROCMFP4`, `Qwen3.5-0.8B-UD-Q8_K_XL`, `Qwen3-0.6B-Q8_0`, `gemma-4-26B-A4B-it-Q4_0_ROCMFP4`,
      `embeddinggemma-300M-Q8_0`. Their source checkpoints and conversion options are not recorded in the repository: writing them down
      is the first step.
    - Vision towers (`NAME.mmproj.gguf` beside the chat GGUF): Qwen3.5-0.8B, Qwen3.5-4B-ROCMFP4, Qwen3.6-35B-A3B-ROCMFP4,
      Qwen3.8-27B-Q4_0_ROCMFP4_FAST, Qwen3.8-Flash-Next-Q4_0_ROCMFP4_FAST-PLE_Q8_0. Four come from `fetch_vision.py` on Qwen/Qwen3.5-4B-Base,
      Qwen/Qwen3.6-35B-A3B, Qwen/Qwen3.8-27B and Qwen/Qwen3.8-Flash-Next, then `rocm-convert --mmproj`. The 0.8B's is a copy of
      `/data/vision-ref/q35-0.8b-mmproj.gguf`. Gemma has none (the engine has no gemma vision).
    - Speech: `qwen3tts-talker.gguf` (BF16) and `qwen3tts-codec.gguf` (rocm-convert of the 0.6B Base checkpoint and of its speech
      tokenizer's decoder), `whisper-tiny.gguf`, `voices/`.
    - Image and 3D: `trellis2/` (TRELLIS.2-4B, TRELLIS-image-large/ckpts; DINOv3 and BiRefNet are links into the ComfyUI tree),
      `audioldm2/`, `flux2-klein-4b/` (the transformer; its VAE and text encoder are links into the ComfyUI tree), `minimax-h3/` (the four
      GGUFs that serving uses; its alternates `dit-fp4.gguf` and `te-quant/text-encoder-q4_k.gguf` and `q5_1.gguf` were removed on
      2026-12-02, `te-quant/text-encoder-q8_0.gguf` is kept; `/hf/MiniMax-H3-Image` is the source for remaking them with `rocm-convert --type`).
    - ComfyUI tree (`/mnt/data1/comfyui-data/models`, mounted at `/comfyui` in the agent container; not under `/models`): Z-Image,
      Qwen-Image 2.1, BiRefNet, DINOv3, the FLUX.2 VAE and the Qwen3-4B text encoder. The script checks these are present; it does not fetch them.
    - Not to recreate: `combined-test/` (hard links and duplicates, including `sd-turbo-f16`; its 122B file was deleted 2026-12-02, see item 13), `qwen3tts-talker-f32.gguf`.
      These are cleanup candidates; the user decides.
    Requirements: in Perl (decision 2026-12-02; `tools/mmproj/fetch_vision.py` is Python with no PyTorch, so it is to be ported),
    resumable downloads with a size or SHA-256 check (the links ran at 1 to 11 MB/s); each rebuilt file compared with the
    current one (size, and `tests/mmproj_verify.py` for the towers); gated repositories (the Alpamayo 2 and PhysicalAI ones) left out.

## Audio, vision and image: what is open per feature

| Feature | Open |
|---|---|
| **Speech output** (`/v1/audio/speech`, Qwen3-TTS 0.6B) | Pieces do not share prosody (decided: kept); a streamed WAV's header is not a finished file; the sampled frames are not torch's (its generator); one request at a time per talker |
| **Speech input** (`/v1/audio/transcriptions`, Whisper tiny) | The cut between windows is a pause, not a timestamp; languages other than English are checked only on the token table (plus one French clip); the GPU path (the host runs it: about 0.4 s for the encoder per window) |
| **Text to audio, AudioLDM 2** | One clip at a time (about 48 s for 5 s at 100 steps); only that setting is checked against diffusers; the T5 tokenizer is the engine's own unigram Viterbi, not SentencePiece |
| **Vision** (`image_url` in chat) | The tower runs on the GPU (`vision_encode_device`, `src/vision_gpu.cpp`, since 2026-12-02): F32 weights read in place, the same stages as the host reference (`build/vision_gpu_verify` checks each stage). The full attention is the tensor-core kernel `attn_wmma_d64` (`attention_wmma_f32`, 2026-12-02): Q and K split into FP16 parts (the scores take three products), V split the same way, the weights FP16 at a scale of 4096, FP32 accumulation; relative error on the output 1e-3 (32 x 48) and 6e-4 (64 x 64), against 5e-5 and 2e-4 with the FP32 attention (`SD_ATTN_WMMA=0`), threshold 2e-3. Launches are bounded by work (attention rows x keys x heads, linears rows x in x out; the 50 ms rule, AGENTS.md). Warm, one image: 4096 patches about 1.2 s (host 40 s); 16384 patches 8.5 s (FP32 attention: 14.4 s); 47524 patches (a 12 MP photo at native size) 81 s, of which the attention is 70 s and the FP32 linears 10 s. The attention is the lever now (about 3 TFLOPS effective: no pipelining, one 16-query tile per wave, LDS round trip for the weights); the linears are FP32 (128 x 128 tiles, about 1.3 TFLOPS). The 4B is not checked against transformers, only against the host reference; the store does not share image sequences. On the deployed service (2026-12-01) no served model has a tower: no chat model lists `vision`, so the aicli's picture input has no model to go to. An image part to a text-only model gets HTTP 400 ("has no vision tower"); the data-URL form and a vision answer are not checked on the service |
| **sd-turbo** | One image at a time; the seeded noise is not torch's; only the one-step sampler |
| **MiniMax-H3-Image** | Item 7 |
| **Z-Image-Turbo, Qwen-Image, TRELLIS.2** | Items 17, 16, 15 |
| **OCR** (`POST /v1/ocr`, Nanonets-OCR2-3B) | Decode 77 ms a token (item 20); the pixels within one 8-bit level of torch's; a cap of 8192 patches |
| **FLUX.2 klein 4B** (`/v1/images/generations`, `flux2-klein-4b`) | The float path is tabled; the aicli tool's tests and a live run through it are open (item 18) |

Not on this host, or not checked: the 4B vision tower; the Whisper GPU path (only whisper-tiny is here); ffmpeg's encoders
on any host other than the image.

## Per-model gaps

Not re-tested for this summary. A blank means no open item is recorded.

- **GLM-5.3-Flash (glm5-next):** the CPU pass has a block store, measured through the server (item 2: cold 15 min, a resume of 50 s
  with 1280 tokens reused, the same replies); the memory check's warning is open. Prefill 1.5 tok/s and decode 1.0 to 1.2 tok/s at 1.3k
  tokens on 2026-11-30; the deployment is unmeasured (item 3). The GPU pass has no store, and its divergence fix is unverified (item 2).
  The MTP block (blk.45) is not bound as a draft head (the index is shared, so a verify's rollback must roll it back too). Sparse MLA
  prefill is about 40% of a long prefill and is not on WMMA. Batched sequences are not supported. Its vision track
  (`glm5_next_vision`) is not started. Speed work tabled (user, 2026-11-12: 4.3-7.6 tok/s is fine; the 2026-11-30 measurement is item 3).
- **Qwen3.8-Flash-Next (qwen4exp):** item 11. Its `--parallel` and store checks are on the deployment (item 9).
- **Qwen3.5 (0.8B, 4B, 122B):** vision on the GPU (`vision_encode_device`, 2026-12-02; the host reference `vision_encode` is kept for checks; its attention is FP16 on the tensor cores, see the Vision row); the 4B vision is not yet checked against transformers. The image size is not capped here: the processor's default maximum is 16 MP (65k patches; the attention alone is estimated at about 2 minutes, from the 12 MP measurement); a lower cap is a product decision (not made).
- **Qwen3.6-35B:** the full regression's perplexity baselines are not recorded (item 5). The MoE decode streams its experts at
  about 125 GB/s against about 200 for dense layers (latency-bound launches). Its Q4_0 forward_verify drifts to cos 0.989 at
  layer 21 (smooth; the next token equals llama.cpp's); the suite's row uses min cos 0.985.
- **Qwen3.8-27B (dense, ROCmFP4_FAST):** compute-bound on `matmul_wmma_q4_0_rocmfp4_fast` (about 26 of 59 TOPS, 70% of a 32k
  prefill). The epilogue fix (FP16 WMMA on pre-scaled weights, twice the LDS) is tabled.
- **Qwen3 (0.6B and the rest of the family):** prefill against token-by-token decoding is a bound, not exact (up to 0.4
  logits on Qwen3-0.6B; the top token the same). Exact only with `QMATVEC_NO_WMMA=1`.
- **Gemma-4 26B (gemma4):** prefill is fp32 for Gemma (about 3x slower than the WMMA prefill; the user's decision).
- **Nemotron-3 (Nano, Super):** the reply format is not checked against its template.
- **Llama 3.x:** no Llama 3.1 files here; its built-in tools (`<|python_tag|> brave_search.call(...)`) are not parsed.
- **Mistral:** llama architecture with a SentencePiece tokenizer; untested (an older architecture, tabled).
- **EmbeddingGemma (gemma-embedding):** none open.
- **Qwen2.5-0.5B:** no quantized KV cache (2 x 64 cannot satisfy `n_kv * D % 256 == 0`).
- **DeepSeek-V4 (deepseek4):** not implemented: the engine has no KV compressors, hash routing or grouped output projection.
  Like GLM it does not fit 128 GB resident and would use the expert pager. Its MTP layer is a separate draft file (later).
- **FLUX.2 klein 4B (`flux2-klein-4b`):** item 18.
- **Nanonets-OCR2-3B (ocr):** item 20.

## Open leads (speed and quality; not scheduled)

Speed:
- Long-context prefill attention runs at about 25% of the FP16 WMMA peak. The attention kernel alone (`build/attn_bench`,
  1024 tokens at position 31,744): D 256 at 17 TFLOPS, D 128 at 12, D 64 at 13. The lever left is registers (D 256 runs 4
  waves per SIMD at 256 VGPRs). Share of a 32k prefill in attention: Qwen3-0.6B 84%, Gemma-4-26B 67%, Llama-3.2-1B 63%,
  Qwen3.6-35B 35%, Qwen3.5-4B 28%, Nemotron-Nano 25%, Qwen3.8-27B 20%.
- MTP verify: read the experts shared by the verified tokens once (about 19% of a 2-token pass's expert bytes). Draft
  cost 2.7 ms, mostly the head's LM head (a vocabulary cut hurts other scripts; a shortlist from the main model's top
  logits, or an int8 copy).
- Decode leftovers on Flash (each under 5%): `moe_router`, `hc_norm`, `deltanet_rule`, `hc_mix`, about 930 launches of
  about 1.7 us of gaps.
- Prefill: `deltanet_conv` at about 100 GB/s; the quantizing producers compute both Q8_0 and Q8_K though each consumer reads
  one; attn_k and attn_v as two launches (about 1%).
- Small F16 matrices (1024 to 2048 rows) are latency-bound at 55 to 76 GB/s; BF16 FFN down (K 17408) is the slowest shape
  (23 TFLOPS). MoE experts in F16 or BF16 run `matmul_f_id` (no model here has them).
- hipBLASLt's FP32-output plans (2026-11-26): the first candidate (the tuner's numerics) is a slow algorithm, about 5.5 TFLOPS on
  the DiT shapes, where the faster ones have other numerics; `sd_gemm_bench` measures this path (5.5 TFLOPS now, 25 when the
  timing chose). Z-Image's DiT and Qwen-Image 2.1's BF16 file use BF16 outputs; any other FP32-output large product (the VAEs'
  convolutions are calibrated, `blt_calib.h`) is worth checking.
- Qwen-Image 2.1's decoder (1.36 s at 1024): the products about 0.6 s (about 25 TFLOPS), the BF16 patches 0.38 s (about 49 GB
  written and read again at 1024), the norms 0.16, the widening 0.13. An implicit-GEMM convolution (the taps read from the
  activations, no patch matrix) would save most of the patches' share. Qwen-Image 1's VAE (`src/qwenimage_vae.cpp`) still
  takes the FP32 route (`qi21_linear_bf16`, about 3 TFLOPS); the same BF16 route applies when it is served.
- Z-Image's MLP-down shape: its weights have a 20 KB row stride (read in place, fixed); the activation copy is ours to lay
  out. The engine's own `sd_gemm_wmma256b` reached 19-20 TFLOPS on QKV and MLP-up and 9-13 on MLP-down (58-63% of the wave
  cycles waiting on vector memory, L2 hit rate 3%); hipBLASLt runs these now.
- Qwen-Image 2.1's flash attention (`sd_flash_attn`, head width 128, BF16): Q lives in 64 registers and 46 of 256 VGPRs spill
  (`-Rpass-analysis=kernel-resource-usage`); about 12 TFLOPS. A kernel under the limit is the lever, worth about 0.5 s a step at
  1024. The next-tile prefetch is in (bit-identical).

Speech:
- Matvec kernels at 175 to 206 GB/s (the predictor stack: about 905 us against a floor of about 760 at 256 GB/s; fewer
  launches and the samplers' sort are the leads, a few percent each).
- Codec host stages: 36 ms of a 142 ms piece run on the host before the device; overlap them with the device's work or move
  the pre-convolution and the upsamplers to the kernels. The kernel-7 inner loop of the residual units is 63% of the codec.
- Whisper's encoder: the attention allocates a score vector per query and head (about 9000 allocations a call); the
  decoder's cross-attention runs on six threads. Low value: only whisper-tiny is here.

Quality and correctness:
- K-quants dot Q8_K activations (one scale per 256, as ggml's CPU backend); ggml's GPU backend uses Q8_1 (per 32): about
  1% better perplexity at Q2_K. An option for the K-quant kernels.
- The Q8_0 predictor's activations are read as `float4` from dynamic shared memory, which assumes 16-byte alignment (true
  here, not guaranteed by the language). A toolchain change would show in the predictor's timing and codes first.
- The predictor's Q8_0 draws differ from BF16's in about 1 case of 43 (total variation mean 2.3%). The BF16 default stays.
- One forward_verify run on the 35B hit a GPU memory fault in `matvec_q8_id_q5_K`, never reproduced; likely the test buffer
  overrun fixed on 2026-11-04. Close after a few clean runs.
- The XS module lacks `inference_prefill_logits`, `model_name` and `set_seed` (add when a Perl user needs them).
- Raw completions (done 2026-11-30): `prompt` as an array (texts, one choice each; token ids; arrays of token ids; at most
  20) and `logprobs` (0 to 5: each token's log-probability and its most probable alternatives, OpenAI's legacy shape), in
  the serial and the `--parallel` paths. The engine keeps the record per token (`inference_last_logprobs`,
  `inference_stream_last_logprobs`; `logprobs` and `logprob_top` options), checked by `tests/logprobs_verify` against the
  logits of each position. Open: several prompts with `--parallel 2` are refused (one raw job is one prompt); chat's
  `logprobs` are not implemented.
- GLM's chat template key order: Perl's hash order differs from Python's (`tool.items()` and `|tojson` sort keys), so GLM's
  tool definitions may render differently. Not measured. Fix: keep each object's key order from the JSON parser.

## ComfyUI

`/comfyui` holds the user's model library (safetensors). What the engine has of it, and where the references are:

- **Z-Image-Turbo** (`diffusion_models/z_image_turbo_bf16`, `text_encoders/qwen_3_4b`, `vae/ae`): served (item 17).
  References: diffusers 0.43.0 in `/data/zimage-lib2` (`PYTHONPATH=/data/zimage-lib2` with the system python; torch 2.9.1
  ROCm, transformers 5.5.1); `/data/zimage-ref` (`ref_gen.py`, the stage dumps, `z1024/`, the Qwen3-4B config and tokenizer).
  The ComfyUI reference image for 1024 / seed 42 is `comfy/zimage_mve_00001_.png` (lost in the git clean, item 15); its noise
  is `torch.Generator('cpu').manual_seed(42)`, `torch.randn(1, 16, 128, 128)[0]` (`ZI_NOISE=<file>` for
  `zimage_1024_verify`).
- **Qwen-Image 1** (`diffusion_models/qwen_image_fp8_e4m3fn`, MMDiT, 60 blocks, dim 3072, plain E4M3 without scales; the
  edit variant `qwen_image_edit_2509_fp8`; text `text_encoders/qwen_2.5_vl_7b_fp8_scaled`; VAE `vae/qwen_image_vae`;
  Lightning LoRAs): every stage on the device passes `tests/qwenimage_verify` (the oracle `/data/zimage-ref/qwenimage/`).
  Facts for the server path: true CFG 4 by default (two DiT passes); the sigmas linspace(1, 1/n, n) with the exponential
  dynamic shift (base 256 -> 0.5, max 8192 -> 0.9, shift_terminal 0.02); RoPE axes (16, 56, 56), theta 10000, scale_rope on
  (the text positions start at max(h/2, w/2)); the timestep is t/1000 with a 1000x sinusoid. `ref_pipeline.py` differs
  from the stage checks by 6 to 15% over 8 steps: it is not the reference for the engine.
- **Qwen-Image 2.1** (ComfyUI int8 ConvRot files): the DiT (32 blocks), the Qwen3-VL 8B text encoder and the residual VAE
  (64 latent channels) on the device match their FP32 oracles (`/data/zimage-ref/qwenimage2`, `/data/zimage-ref/qwen3vl`).
  Open: item 16.
- **FLUX.2 dev** (`diffusion_models/flux2_dev_fp8mixed`: BF16 and FP8 layers with scales and a quantization table; double and single
  blocks, dim 6144; text `text_encoders/mistral_3_small_flux2_bf16`; VAE `vae/flux2-vae`, 32 channels; LoRA `Flux_2-Turbo-LoRA`):
  item 18. FLUX.2 klein 4B's files are in `/data/flux2-klein-4b` (item 18); its VAE and text encoder link to `vae/flux2-vae` and
  `text_encoders/qwen_3_4b` here.
- **SD1.5 family:** `checkpoints/DreamShaper_8_pruned` (LDM key names, 768-wide CLIP-L), `vae/vae-ft-mse-840000-ema-pruned`,
  `diffusion_models/lotus-depth-d-v1-1` (depth output), `loras/nlc_pink`. The engine's sd is SD2.x: a config-driven UNet and
  an LDM key converter are needed. Not planned.
- **Utility models:** BiRefNet and DINOv3 are on the engine (item 15). MoGe-2 (`geometry_estimation/moge_2_vitl_normal`)
  and Pixal3D (`diffusion_models`) are not planned.

Decisions (2026-11-20): the component API and the node package are on hold until the engine supports the models. The node
API is ComfyUI's (a node is a Python class: `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, `CATEGORY`, registered through
`NODE_CLASS_MAPPINGS` or `comfy_entrypoint()` in V3; nodes pass MODEL, CLIP, VAE, CONDITIONING, LATENT, IMAGE). Ours would be
the step set those nodes call (encode text, sample, decode). Memory policy: load per request; a request that needs room
evicts the least recently used idle model (`make_room`). The image models stay BF16 (or F32); GGUF quants only as an explicit
choice; FP8 sources stay FP8 in the engine's FP8 operand path.

## Decisions by the user

- 2026-12-02: new download, conversion and check scripts are Perl, to limit the dependencies: the server and `rocm-convert` are Perl
  already, so a Perl script adds no interpreter. Python stays for the reference oracles that run PyTorch (the original implementations:
  `tools/alpamayo2/`, `tools/ocr_qwen25vl_oracle.py`, the diffusers and transformers oracles). The project is Perl, C++, HIP and Python
  already, so this limits new Python rather than banning it. A Python script with no PyTorch in it is ported to Perl when it is next touched.
- 2026-11-30: the FLUX.2 klein float path is tabled ("table the float patch for now"); the bf16 noise floor is the current state.
- 2026-11-30: the aicli `generate_image` default stays z-image-turbo; klein is listed by hand in the tool's description, not from the
  service's model list (the user's choice, for reliability).
- 2026-11-30: the OCR decode stays at 77 ms a token.
- 2026-11-30: the container's time zone comes from the host through `run.sh` (`TZ`: the host's zone, by lookup).
- 2026-11-29: the OCR's temporal positions follow transformers 5.5.1, the version of the oracle (an older version differs: item 20).
- 2026-11-29: the OCR's decode is the user's to take further: a quantised weight path changes the numbers (item 20).
- 2026-11-29: pictures are rotated by their EXIF orientation before the vision and OCR paths (a phone photo is shown the right way up). The
  oracle does not rotate, so its checks on such photos use the rotated picture (item 20).
- 2026-11-26: 3D printing: hollow prints are wanted (cheaper, and some objects only work hollow), with walls of at least
  2 mm; a solid request stays solid; a model's own hollows (a whistle's) are kept. The STL is a closed solid by default.
  Access to the 3D files by the harness's login waits for the projects to join (item 15 i).
- 2026-11-25: TRELLIS.2 without RemeshMesh (the sharper result).
- 2026-11-22: hipBLASLt as a dependency; BF16 outputs for the DiT's large linears.
- 2026-11-16: the speech pieces keep their own prosody. ffmpeg is in the image. The Q8_0 predictor is an option (BF16 default).
- 2026-11-16: Gemma-4's prefill keeps fp32 (the 3x prefill cost accepted).
- 2026-11-16: request logs roll over each hour; the user deletes old files.
- 2026-11-16: requested: KV snapshots during prefill, every 500 tokens, opt-in for the large CPU-only models (item 2). Done for GLM
  on the CPU pass (2026-11-30): the grid is per 256-token block, so `--store-snapshot-every 2` is 512 tokens (the default 4: 1024).
- 2026-11-15: audio closed as functionally complete; the talker's and codec's device paths are the default.
- 2026-11-14: the image models load from the original checkpoints, not GGUF conversions; LLM safetensors loading is left as is.
- 2026-11-14: the DiT's BF16 stays the default; the mixed Q8_0 recipe stays supported as an option.
- 2026-11-12: GLM-5.3's speed work is tabled (4.3-7.6 tok/s is fine).
- 2026-11-07: a conversation's KV persists; one conversation's cache is not cleared by another's.
- 2026-11-04: the older architectures (gpt-oss, deepseek2, glm4, phi3, gemma2 / gemma3, Mistral) are tabled.

## Tabled

- GLM-5.3-Flash speed work (see above).
- Older architectures: gpt-oss, deepseek2, glm4, phi3, gemma2 / gemma3, Mistral.
- The ROCmFP4_FAST WMMA kernel work ("move on, table this for now", 2026-11-04).
- A CPAN release of ROCm::Inference, Minijinja and Web::Route (the Docker image builds them from source).
- A disk tier for the KV store.
- The FLUX.2 klein float path for bit-level parity with diffusers (2026-11-30, "table the float patch for now"): the transformer's
  linear layers in FP32 instead of the bf16 input rounding. The noise floor measured is the current state (RMS 5.7e-3 at 8 x 8,
  9.1e-3 at 16 x 16, the 1024 image 5.6e-3); the cost (speed, memory) is not measured.

## Tried and rejected (measured; do not repeat without a new idea)

- Prefill attention with 32-position blocks (2026-11-12): slower on every shape (D 256 41.7 / 42.7 ms against 31.7 / 32.6, D 128
  28.3 against 22.8, D 64 22.7 against 21.0). The same code with 16-position blocks already loses 8 to 19% on D 256 from the
  aliasing; the Q row padding is neutral.
- GPU reads of an unregistered mapping (2026-11-11, with `amdgpu.noretry=0`): a kernel reading unregistered pages that are in
  memory hangs the GPU (a full reset after about 20 s, no page fault logged). Registration is not optional.
- HIP graphs for decode launch gaps: about 0.3% (1.96 vs 1.88 us per dependent kernel).
- Small-kernel merges (moe_combine into add_rmsnorm: slower, each workgroup recomputes the expert sum).
- WMMA operand pipelining in the FAST kernel: 10% slower (173 VGPRs); bigger dense WMMA tiles, 2 tiles per wave, 32 weight
  rows per wave: no gain.
- Decode attention on a Q8_0 cache: 16-byte K pieces, 4 V dims per thread, 128-position chunks: no gain.
- Flash prefill prefetch of the next K/V block at D 256: spills (13 VGPRs), -5%; kept for D <= 128 only.
- MTP vocabulary shortlist: +2 to 5% on English, -18% on Chinese (tokens spread over the vocabulary).
- moe_router: per-wave argmax top-k instead of the bitonic sort (15.3 vs 14.3 us); 8 waves per router row.
- Unrolling the FAST matvec quad loop by 2; fewer lanes per row for the Q8_0 matvec (32 is best).
- IQ WMMA staging prefetch; a K rotation per workgroup in the expert kernels.
- Loads inside branches or `c ? load : 0` in kernels: they serialize (keep loads unconditional, select after).
- Speech: 32 input channels per chunk for the codec's kernel 7 (302 ms against 282: 52 KB of shared memory a block);
  decoding only the last 25 reference frames as codec context (waveform changes, cosine 0.973).
- Vision: a 4x4 register block (the OpenMP reduction over array elements gave wrong results); a 4x2 blocked linear and a
  per-pair attention buffer on Whisper (no measurable gain; reverted).
- Z-Image DiT linears in the engine's own kernel (2026-11-22): one LDS tile with two blocks per CU (15.8 / 14.9 / 8.8 TFLOPS);
  three register sets two tiles ahead (spills, 8 TFLOPS); the 256 x 256 tile with 16 waves (no gain); 64-byte row pieces
  (no gain); device-only scratch for the BF16 input (+15-20% in the bench, not the engine's step). Pinned host memory against
  device memory for the operands: +30% in the bench, not taken (the zero-copy rule).
- hipBLASLt's algorithm chosen by timing (2026-11-22): the candidates' numerics differ (42% of the bytes between processes);
  the tuner now takes only candidates bit-identical to the first, or the calibrated table.
- The solid rebuild on a 1024 grid (2026-11-26): the vase leaked to a thin shell (close is in cells) and the 26M-face
  simplification took over 10 minutes.
- One-row products for the OCR decode (2026-11-29): a block per output row for the down projection (55 to 76 GB/s: too little work per
  block); the input staged in shared memory with eight rows a block (131 GB/s on the gate shape, against 160 for a wave per row
  reading the input from global memory: no net gain); the split-K workspace in pinned host memory (0.32 ms against 0.20 ms in device
  memory: device-only now).
- Qwen-Image's T = 1 modulation products through the one-row kernel (2026-11-29): the BF16 edit fell from 54.55 to 54.25 dB. The
  one-row path is separate (`linear_bf16_rows`); `linear_bf16_f32` keeps the other models' numbers.
- The one-row attention split over four key chunks with a join kernel (2026-11-29, the OCR decode): 3 ms faster a token (74 against 77),
  but the greedy transcription changed at character 17 (a near tie in the logits: the rounding order of the softmax's sums moves it).
  The single-block kernel stays. Its arithmetic matches a double-precision reference to about 1e-7 on random data.
- Torch's uint8 bicubic reproduced in float (2026-11-29): one 8-bit level off in 1746 values (float) and 789 (double); the Pillow-exact
  resize is 1578 values off after normalisation. Not chased further.
