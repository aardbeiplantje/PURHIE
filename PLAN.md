# Project Plan: rocm-hip (Strix Halo, gfx1151)

State as of 2026-12-04. This file holds open work only: the next steps, the open items with what is known about them, the leads, the
decisions that still matter, and the measured dead ends. Finished work is in git: the commits name what was checked, and this file
before the 2026-12-04 pruning is PLAN.md at `a2ff341`. Item numbers are kept from that file, because code comments cite them. Design:
ARCHITECTURE.md.

How the work runs: each open item is a package with its check. The main session briefs it, reviews the commit, reruns the check on
`main`, commits, pushes, and (AGENTS.md) touches `.build-trigger` when the image needs a build. Timing packages run alone on the machine.

## ▶ Next

Refreshed 2026-12-04. Each item names its open part only.

1. **Decisions for the user:**
   - **Vision (see Audio, vision and image below).** A picture attached to a chat goes to the chat model when the server lists it with
     the `vision` capability (its tower is loaded). Otherwise aicli sends the picture to the vision model `AI_VISION_MODEL` names, or
     else the first one in sorted order (`ai.pm`, `vision_label`), and the chat keeps its own model. The user's decision (2026-12-04):
     Qwen3.5-4B for that fallback (the 27B and 35B towers cost about 5x the 4B's: 84 s against 443 s on a 12.6 MP photo). Open: aicli's
     default is still the sorted-first, not 4B; changing it is an edit in `./aicli.git`, which needs the user's go-ahead. The picture cap
     is lifted (2026-12-04, the user's decision; Status in brief).
   - **Qwen-Image 1's default size and steps: decided (the user's, 2026-12-04): 1024 x 1024, 20 steps, cfg 4, as they are.** The
     diffusers references default to 1024 x 1024 and 50 steps; 1328 x 1328 (the model card's 1:1, unconfirmed in full) costs about
     1.7 times the pixels and stays a request. A step at 1024 x 1024 takes about 51 s (two DiT passes), so the default is about 17
     minutes an image. Not scheduled (the user, 2026-12-04: leave qwen-image-1 as it is): why v1's DiT pass takes about 25 s at 1024 while 2.1's takes about 3 s, with similar
     per-token compute (not profiled; item 4).
2. **GLM-5.3 on the GPU pass (item 2):** the divergence fix is not verified (no GPU test here).
3. **Deployment, waiting on the user:** the deployed service check (item 1); the GLM-5.3 CPU measurement in the deployment (item 3).
   Both carried from 2026-11-30.
4. **Open, not scheduled:** `regress-full` (item 5); OCR decode speed at 77 ms a token (item 20: the user's decision, 2026-11-30);
   qwen-image-1's DiT pass (item 1 and item 16: the user's decision of 2026-12-04, leave it as it is). The chat stalls while an image
   runs: 0.1 to 0.2 tok/s during a qwen-image-1 job on 2026-12-04, with `linear_f8`'s pieces (`d0ac1d5`) built. That breaks the rule
   that the chat stays responsive (AGENTS.md), so it stays open until someone schedules it.
5. **Qwen4-35B-A3B: scheduled 2026-12-04 (the user's go-ahead; details under Open items 12).** The user downloads the weights to
   `/workspace1/Qwen4-35B-A3B` (in progress at 19:42 on 2026-12-04: shard 1 of 33, about 3.6 MB/s over 20 s, so roughly nine hours for the BF16 set). The BF16 files are about 114 GB, and `/workspace1` had 195 GB free
   on 2026-12-04, which holds that set. Steps, each checked: the converter class for
   `Qwen4MoeForConditionalGeneration` (against the tensor names and shapes of `config.json` and the safetensors headers); the
   full-attention layers' sparse indexer; the DeltaNet and MoE layers on the `qwen4exp` path; the layer-2 n-gram table and the MTP head;
   the vision encoder against `src/vision.cpp`; and a PyTorch reference from transformers, if the installed version has the model (not
   checked).
6. **FLUX.2 dev (item 18): the FP8 linears and the attention are on the matrix units (2026-12-05), and the matrix FP8 kernel no longer
   spills (2026-12-05); the FP8 launch cap is 1.5e11 and the narrow linears take the 256-token tile (2026-12-05).** A 1024 px generation
   is 26.7 s a step with the text stage and the decode (two steps in 53.4 s, measured; the DiT step alone is about 19.5 s, `dev_time`;
   the VAE decode is 2.6 s, was 3.8 s, see item 18; was 47.7 s for one step before the attention
   and the kernel changes). At 256 px a step is about 4.4 s
   (estimate). The linears run at 15 to 28 TFLOPS at 4608 tokens (the BF16 hipBLASLt path reaches 11 to 21 on the same shapes). Qwen-Image's
   FP8 linears still take the scalar kernel and its attention stays FP32 (item 1 and item 4): switching them changes their numbers and
   needs their own check.
   **Image jobs (2026-12-05):** `flux2-klein-4b`, `flux2-klein-9b*` and `flux2-dev` run as image jobs by stage: the text stage (5% of a
   run), one sampler step a round (90%), the decode (5%). The server answers between the rounds, with no callback
   (`f2_job_*` in `flux2_api.h`, `f2dev_job_*` in `flux2_dev_api.h`, `ROCm::Inference::Flux2::Job`). A synchronous request for a FLUX.2
   model is a job of its own (503 while the device is busy). Checked on the GPU at 256 px with klein 4B: the job's PNG and the
   synchronous one are identical, the progress runs 5, 27.5, 50, 72.5, 95, 100, and a cancel ends the job at its next round. Not yet
   done: z-image-turbo, minimax-h3-image and sd as jobs; the aicli progress bar (the job's `progress`: `stage`, `percent`, `step`,
   `steps`); the klein 9B slowdown (442 s for 5 steps at 1024 px, not diagnosed).

## Status in brief

- **Engine:** runs qwen2, qwen3, qwen3moe, qwen35 / qwen35moe, qwen4exp (Qwen3.8-Flash-Next), gemma4, gemma-embedding, nemotron_h_moe,
  llama and glm5-next (GLM-5.3-Flash, experts paged from disk; on the CPU pass with a block store) from zero-copy GGUF mappings on the UMA.
- **Images, audio, 3D on the engine:** sd-turbo; Z-Image-Turbo (1024 x 1024, nine steps in about 24 s of DiT and VAE; item 17);
  Qwen-Image 2.1 (RGBA, 1024 x 1024 at 40 steps in about 127 s; item 16); FLUX.2 klein 4B (1024 x 1024, four steps, about 37 s) and
  klein 9B (NVFP4 and BF16; item 18); MiniMax-H3-Image (item 7); AudioLDM 2; Qwen3-TTS (speech) and Whisper tiny (transcription); vision
  towers for chat models; TRELLIS.2 image to 3D (item 15) with BiRefNet for background removal. Qwen-Image 1 (`qwen-image-1`, RGB, item 16).
  FLUX.2 dev is served as `flux2-dev` (item 18; about 4.4 s a step at 256 x 256 (estimate); 26.7 s a step at 1024 with the text stage and the decode (measured, two steps in 53.4 s; the DiT step alone about 19.5 s)).
- **OCR on the engine:** Nanonets-OCR2-3B (Qwen2.5-VL, 3B) at `POST /v1/ocr` (`--ocr DIR`); 77 ms a token (item 20).
- **Surfaces:** the C API (`libinference.so`), the Perl XS module ROCm::Inference (Minijinja templates), `rocm-inference-server`
  (OpenAI-compatible: chat, raw completions, embeddings, audio, images, 3D jobs; `--models-dir`, `--parallel`), and `bin/rocm-convert`.
  The AI harness (`./aicli.git`, its own repository) has a tool for each generator: `generate_image` takes a `model` argument, and the
  FLUX.2 klein 4B and 9B names are listed in its description by hand (`3b86155`). `run.sh` passes the host's time zone to the container (`TZ`).
- **Deployment:** the image is built from this repository (`docker-bake.hcl`) from GitHub `main`; the user's watcher restarts the
  container from each new image; a build starts when `.build-trigger` is touched. Last completed build: 2026-12-04 17:37 (exit 0), from
  the commits `af31e32` (the nginx hour) and `d0ac1d5` (the `linear_f8` pieces). Older builds: `build-watch.log`.
- **Tests:** `make regress` (quick tier) passed 47 of 47 on 2026-11-16 (not rerun since); `make regress-full` has not been run.
  `tests/convert_verify.sh` passed 2026-12-03 (27 comparisons, exit 0). The 3D server test `t/72-trellis2.t`: 53 of 53 (2026-11-26). The
  OCR server test `t/76-ocr.t` (`ROCM_INFERENCE_TEST_OCR`): 20 of 20 (2026-11-29). The FLUX.2 server test `t/78-flux2.t`: 8 checks
  (2026-11-30). GLM's store on the CPU pass: `tests/store_verify` phases 1 to 3 (2026-11-30) and the server.

## Open items

1. **Deployed service check (on the user's host).** `GET /rocm/v1/models`, one short chat through `/rocm/` (the fixup: `conv_id` and
   `id_slot` added), one short speech request. The 3D route works through nginx and the harness (the user, 2026-11-26). This session
   cannot reach the service.

2. **KV snapshots during prompt processing, for the large CPU-only models (GLM first, then DeepSeek).** Done for GLM-5.3 on the CPU pass
   (`INFERENCE_CPU_ONLY=1`; `5071860`, `e227e8a`, `bf8f737`). The store's blocks are 256 tokens: `--store-snapshot-every 2` gives a
   snapshot every 512 tokens (the server default 4: every 1024; 0 refuses the store for GLM). The store keeps the KDA state (`.rst`,
   152.6 MB per snapshot) and each block's MLA rows (`.glr`, 9.0 MB per 256-token block); a resume restores the rows and the deepest
   snapshot's KDA state. Measured 2026-11-30 through the server (1321-token prompt, greedy): cold 15 min 11 s; restarted on the store,
   1280 tokens reused, 50 s, the same reply. The GPU pass refuses a store (`inference_store_open`).
   - Open, memory: the memory check counts the 171 GB file as held and the KV for the context (21 GB at the 1M default, so `--ctx`
     matters). A warning only, but the CPU pass pages the file, so the count is wrong for this mode.
   - Open, GPU pass: a divergent prompt restarts from position 0 (its KDA state is not rewound); not run on the GPU.
   - Open: DeepSeek (not started). Disk: a 10k-token prompt at every 512 tokens is about 2.9 GB of snapshots plus 0.35 GB of rows. Set
     `--store-max` or move the store to a larger disk before a long run.

3. **GLM-5.3 on the CPU in the deployment (user).** Measure tokens per second and `VmLck`, `RssAnon`, `RssFile`, `RssShmem` during a real
   conversation (with the store, a container restart no longer resets the prefill). Measured here on 2026-11-30 at 1.3k tokens: prefill
   1.5 tok/s, decode 1.0 to 1.2 tok/s. Earlier, 2.9 tok/s CPU-only (not reconciled with this).

4. **Retired 2026-12-04:** `tests/convert_verify.sh` passes in full (`4779d8a`). Nothing open.

5. **The full regression tier (`make regress-full`).** It has perplexity rows for models not run here (Flash, the 122B and 120B files)
   that need `tests/regress.sh --update` on those rows.

6. **ComfyUI backend: the component API and the node package.** On hold until the engine supports the models; see "ComfyUI".

7. **MiniMax-H3-Image.** Served as `minimax-h3-image`. The exact path is the default (the user's decision, 2026-12-03). The fast
   linears (`--minimax-fast`, a request's `"fast": true`) differ from the exact image. The 2026-12-04 pair (1024 x 1024, seed 42, the
   default prompt): PSNR 26.09 dB, largest difference 248 levels; the fox matches and the background differs (the user: "pretty good").
   The earlier pair, in which the user saw the artifact (the lower-left rock's shape), gave PSNR 26.8 dB; its prompt and build are not
   recorded. Speed, earlier and warm at 1024 x 1024: sampler 159 s exact, 82 s fast; the synchronous image 218 s and 143 s. Open:
   - Fidelity against the released pipeline: the timestep convention (t = 1 - sigma) and the PDD heads' role. The engine's arithmetic is
     checked (the reference chain matches); whether the released model is reproduced is not. In the 2026-12-04 pair, 95.8% of pixels
     differ, and the mean difference is largest in the upper-left and left-middle tiles (20 to 56 levels). Its render times (exact 1393 s,
     fast 148 s) include the load and are not a ratio. Not measured: the denoising step where the two start to differ (it needs per-step
     latents). `build/mm_pipe_verify` with `MM_FAST` 0 or 1 renders one.
   - FP8 as a weight type: not measured (the engine has no FP8 weight type to write; it needs an encoder and its operand path).
   - DiT drift from block 30 (the engine's error grows against the fp32 chain). Not chased.
   - Prompt expansion (the card's step): `serve.sh` passes `--expander Qwen3.5-4B-ROCMFP4` (thinking off by default:
     `--expander-thinking` 0), with `--expander-prompts /models/expander-prompts` when the release's `task_prompt.txt` is in
     `MODELS_DIR/expander-prompts`; `EXPANDER=` turns it off. aicli's `expand` argument (true, false or empty) names the caption in its
     result. Not tested with a model yet. Open: the 27B expander (the closer match: a Qwen3.8-27B fine-tune), which the 4B probe did not
     run. The PE model itself is NVFP4 safetensors (18 GB) that `rocm-convert` does not read; only needed if the PE is wanted.
   - The 504s of 2026-12-02 (chat requests while an image runs): nginx's `proxy_send_timeout` fired, because the single server takes no
     connection during a synchronous MiniMax image (195 s at 2048 x 2048). The quick fix is done: 300 s in `nginx.conf` (`ba378eb`).
     The proper fix is written and not run on the GPU: the image on its own thread (`mm_gen_*` in `minimax_pipe.cpp`, as qwen's
     `qi21_*`), the request held as qwen's (`mm_image_pull`: the status at once, the body when made, cancelled when the client leaves),
     and the text generations wait (`Web::Route::defer`) until it is done. To check on the GPU: the thread's PNG equals the synchronous one
     for the same seed, chat and the image's log lines flow meanwhile, and a client that leaves stops the image before its next step.
     The first 504 (2026-12-02, 10:13Z) is still unexplained: `nginx.conf`'s `/rocm/` had `proxy_read_timeout 900s` (3600 s since `af31e32`, 2026-12-04); the `sum=` suffix is
     aicli's (ai.pm).
   - Cost: a 1024 request is rendered on the 2048 x 2048 canvas (the released pipeline's `canvas_size`), so it costs about what a 2048
     request does; the canvas stays as the release has it. A new prompt loads the text encoder (about 18 s) and opens the DiT (about 20 s;
     66 GB pinned while it is open, released after 300 s without an image: `mm_release`).
   - Next steps, in order: (1) read the per-phase times from the logging build (triggered 2026-12-02); (2) a hand-written photographic
     description of a cat at the same settings, to confirm the prompt sets the style; (3) the expander with a local chat model under the
     card's system prompt and task template; (4) MiniMax as an image job, as qwen-image-2.1 has: `tests/mm_job_verify.cpp` checks the
     job's PNGs against the synchronous pipeline (equal at 1024 and at 2048) and a cancel (ends at -2); what runs on the server, and the
     cancel when the client leaves, are open with the thread fix above; (5) the released edit mode (`edit.py`: reference images), not
     started.

8. **Alpamayo 2 (Edge and Super).** Licence: OpenMDW-1.1 weights (gated on Hugging Face), Apache-2.0 code. Code: `NVlabs/alpamayo2`
   (Super, `src/alpamayo2_super`) and `NVlabs/alpamayo2-edge` (Edge). Two clones are attached read only and untracked here:
   `aardbeiplantje/alpamayo2` (Super, `5977692`, `/work/rocm-hip/alpamayo2`) and `aardbeiplantje/alpamayo2-edge` (Edge, `02f55a7`,
   `/work/rocm-hip/alpamayo2-edge`). Pushes are refused (the Claude GitHub App is not installed for them). The upstream
   `NVlabs/alpamayo2` was refused by `add_repo`.
   - Super (`nvidia/Alpamayo2-Super`, read 2026-12-01 from the card, `config.json`, the weight index and the shard headers, no weight
     read): a Qwen3-VL-style backbone (text 64 layers, hidden 5120, 64 query and 8 KV heads of 128, M-RoPE `[24, 20, 20]`; vision 27
     blocks, hidden 1152, deepstack 8/16/24), an action expert (64 layers, width 1536, non-causal over the backbone's keys and values),
     and `PerWaypointActionInProjV2`. Flow matching, Euler, 10 steps; no guidance by default. BF16, 15 shards, 71.6 GB. The card's test:
     one H100 80GB, about 70 GiB peak (seven cameras, four frames each). The names are the HF Qwen3-VL layout; the engine's Qwen-Image 2.1
     vision and text code is reused with the dimensions read from the headers.
   - Edge: the weight headers are read (language model 28 layers, hidden 2048; vision 27 layers, hidden 1152; action expert 28 layers,
     hidden 512). Nothing further.
   - Done (2026-12-01; the checks are in `tests/alpamayo_*_verify.cpp`): the expert as an fp32 reference and on the device (per step at
     most 4.6e-3 on the 256-row prefix; a step takes 174 ms, 66 ms of it the 64 attention calls); the vision tower (9e-6 relative on the
     merged tokens); layer 0 with the final norm (2.5e-4); the M-RoPE positions equal transformers' on all 72 values.
   - Open:
     - The other 63 backbone layers: about 60 GB of weights, and `/data` has about 27 GB free (the checkpoint is 71.6 GB). So the
       expert's real cache, the reasoning's rows in it, and the decode of the reasoning before a trajectory (about 4 tok/s at the
       bandwidth estimate) are not run. The expert is verified on synthetic caches and on one layer.
     - The expert attends the prompt and the reasoning generated up to EOS (`_generate_with_shared_prefill`,
       `build_expert_pos_ids_and_attn_mask`), so a trajectory needs that reasoning decoded first.
     - The gate is the per-step check. The free-running sampler is not a gate: the sampled action is very sensitive to x (a 1e-4 change
       of the starting noise moves the reference's own final action by 5%).
     - Decision needed: the multi-camera input API (per camera the frames with timestamps, the ego history with its timestamps, the
       prompt; and what it answers).
     - The card's numbers (LingoQA, AlpaSim, minADE) need `nvidia/PhysicalAI-Autonomous-Vehicles`, which is gated too.

9. **Concurrency (`--parallel`).**
   - The default is `--parallel 2` (2026-12-01; `--draft` and a sidecar `parallel: 1` keep one conversation). So a model's MTP draft (its
     own block or a draft head) is off unless it runs one conversation: the cost of that default until the first stage below lands. The
     serial path answers `/metrics`, `/v1/status` and `/health` between its tokens (Web::Route's `pump`); the other requests wait for it.
   - Speculative decoding under `--parallel` (not started; three stages): per-sequence draft-head state and a batched forward with
     single-token rows (a bit-for-bit check against the sequential path); verify rows (k+1 per sequence, tested against
     `forward_verify`); per-sequence rollback, and the server's loop with drafts per job. Blocked in the engine: `forward_seqs` refuses a
     model with a draft head, and the head's state is one per model. Measured on Qwen3.5-4B (2026-11-18): one sequence 15.8 ms a step,
     two 23.7 ms (1.33x together); a batched forward of 1 to 4 rows has about 15 ms of fixed cost, then 1.1 to 2.2 ms a row. The verify
     pass's cost is not measured (no MTP head for the 4B here), so the break-even is open. The sequential sidecar gave about 38 to 50 tok/s.
   - Watch on the deployment: the store's resume (the `kv` line's mapped blocks), and `--parallel` on the 27B and 35B; `--store-max` 32 or
     more (one 130k-token 27B conversation is about 14 GB).
   - The 10 identical resends in opencode's log (5 each before two compactions, at about 210k tokens) look like failed requests whose
     replies the log lacks.
   - Shutdown crash (found 2026-12-01, not fixed): with the server under `timeout`, a SIGTERM during a `--parallel 2` stream segfaults it
     in some runs (3 of 18 on `7100e4a`; none in 6 runs without the wrapper). The cause is not found; the path is the parallel job's
     cancel against the engine at exit.
   - Not done: a disk tier for the store; the store on by default in `run.sh`; several models generating at once; loads off the request
     path (a request during a cold load waits minutes); fairness and queue limits per user; llama-server on the same GPU.

10. **Server identity and logging.** With `--parallel`, the done line's store counters (the `kv` line) are the model's over the request,
    so another job's blocks can show in them. Identity: the user (nginx `X-Remote-User`; the harness's login token later, item 15 i),
    the client address (`X-Real-IP`), the conversation id (`X-LLamaCPP-Id-slot`).

11. **Flash (Qwen3.8-Flash-Next) measurements, in a deployment window** (the model file is 122.8 GB and shares the host's 124 GB with
    the deployment):
    - The model's own MTP block as draft head: acceptance and tok/s (`build/mtp_verify F F 128`). If the own block's acceptance is worse
      than the sidecar's, check the base file's `nextn.hc_head_norm` (the sidecar's `output_hc_norm` + 1.0; the base file is likely right).
    - PLE rows in parallel, in the deployment (`PLE_THREADS`, `MADV_RANDOM`): 30k-token prompts were 400 to 480 tok/s with cold rows read
      one at a time.
    - `events_test MODEL DRAFT` with the Flash draft (not run).
    - YaRN beyond 262,144 positions (the card reaches 1M by a `factor` 4.0 override): not started (frequencies, attention scale, a
      `--rope-factor` option, a quality check). The 16 GB KV budget caps it at about 600k positions at F16.
    - The fork's qwen4exp is behind upstream's (`recurrent_layers` as indices, not bool flags): the user's to port.

12. **Watch or table:** Qwen3.8-2.4T-A95B (tabled); the memory measurement of the deployment's GPU pins (tabled: GLM runs on the CPU).
    - **Qwen4-35B-A3B (out, 2026-12; scheduled as Next item 5).** The Hugging Face card (`Qwen/Qwen4-35B-A3B`) and its `config.json` were read on
      2026-12-04. Apache-2.0; `Qwen4MoeForConditionalGeneration`; 40 layers, hidden 2048. The layers are hybrid: 30 Gated DeltaNet
      (32 V heads, 16 QK heads, head dim 128) and 10 full attention (16 Q heads, 2 KV heads, head dim 256, partial RoPE 0.25) with a
      sparse indexer (budget 2048 tokens). 256 experts, 8 routed and 1 shared (512 each); vocab 248320; context 1,048,576; MTP with one
      layer; hyper-connections (4 streams, rank 256); a vision encoder (`qwen4_moe_vision`, 27 layers, hidden 1152); a 10M-row n-gram
      embedding at layer 2. The card says 35B total, 3B active, plus 20B n-gram embedding and 2B MTP; the Hub shows 57B parameters
      (about 114 GB in BF16). None of it is in the engine. The nearest is `qwen4exp` (hyper-connections, the n-gram hash table as PLE,
      DeltaNet, MTP), but it has 512 experts top-10 and no indexer. `rocm-convert` has no class for this name (`Qwen4Exp` in
      `Convert.pm` is for `qwen4exp`). The card names no GGUF in its repo. Not checked: the vision encoder against `src/vision.cpp`,
      the indexer's rule, and the table's size in a quantized file.

13. **The Perl suite on the 122B.** `t/10` and `t/15` fail with `hipHostRegister failed (-3)` on an in-process load of the 122B (the
    server's load of the same file works); `t/65-models-dir` hung once (killed); `t/70-stage` ran for hours (killed). Cause (2026-11-27,
    this container): a process can hold about 29 GiB registered for the device, and `hipHostRegister` answers "invalid argument (-3)"
    past it. The source of that limit was not found here (not the TTM page limit, not the cgroup, not `ulimit -l`); the server works on
    the user's host. To check on a host: one 1 GB chunk at a time until the first `invalid argument`. The tests take
    `ROCM_INFERENCE_TEST_STAGE` (a tmpfs directory) and `ROCM_INFERENCE_TEST_MODEL`.
    - The 122B file was deleted 2026-12-02 (63 GB; its second name in `/data/rocm-work/q35-122b/` was the same file; the mmproj stays).
      To run `t/10` and `t/15` again, convert the Qwen3.5-122B-A10B checkpoint with `rocm-convert` as `q4_0_rocmfp4_fast` (the settings at
      the top of `/data/rocm-work/q35-122b/convert.log`) and point `ROCM_INFERENCE_TEST_MODEL` at it.

14. **`--parallel 2` and a second big model (122B).** Under `--parallel 2`, a server that loads one 122B-sized file and then another
    (alpha, beta, alpha under `--models-max 1`) fails at beta's load: `hipHostRegister of 66353926592 bytes (a GGUF map) failed: invalid
    argument (-3)`. `--parallel 1` passes, in one process and across two; so do one 122B load and Flash's two loads. Ruled out: the KV
    size, the second sequence's logits registration and its recurrent-state registration. Not found: what `--parallel 2` changes at load
    time. The host rule (ARCHITECTURE.md section 11) keeps such models at `parallel` 1 until then. Needs the 122B file again (item 13).

15. **TRELLIS.2 (image to 3D): served; what is open.** The pipeline and its checks are in ARCHITECTURE.md section 12. Last numbers: the
    vase at 512, about 131 s for an STL and 200 s textured; the 1024 cascade about 814 s of stages; the solid rebuild 0.7 to 2 s and its
    simplification 2 to 6 s; the hollow vase at 2 mm walls is 31% of the solid's material. The user found the 1024 vase about the same as
    ComfyUI's, if anything sharper.
    - (b) the 1536 cascade the ComfyUI workflow runs (memory is no longer the limit; its time is).
    - (c) the normal-map and AO bakes and their GLB inputs.
    - (d) UnwrapMesh's "pec" segmenter (ours is CuMesh's charts).
    - (e) printing, as the user decided (2026-11-26): a solid request stays solid (the model's own thin sheets are not thickened: about
      1.2 grid cells, 0.2 mm at 100 mm); a hollow request has walls of at least 2 mm; the model's own hollows are kept (open ones through
      openings wider than about 1.6% of the size, sealed ones by the even wall count; tiny ones under min_piece are filled). Crevices
      narrower than about 1.6% of the size are filled. Not checked on a real model with a designed cavity (a whistle): the example's 12
      sealed hollows were all tiny.
    - (f) the simplification stops below its target (667k for 700k; python's stops at it).
    - (g) the unwrap (74 s on the vase: xatlas per chart, single-threaded) and the host sorts, to move to the device or to threads.
    - (h) RemeshMesh (udf, 768) only if wanted: the user prefers the sharper result without it.
    - (i) access by the harness's login. It waits on the user: when this project joins the AI harness (`./aicli.git`), or its token is
      accepted by purhie.aardbeiplantje.link. The harness's auth service (`aicli.git/auth.pl`) signs an RS256 JWT (cookie `aicli_jwt` or
      a Bearer token; claims `sub`, `roles`, `acct` (the account's uuid), `sid`, `exp`, `aud` for API tokens), and its nginx checks it with
      `auth_request` to `/auth/verify` (200 with `X-User`, `X-Roles`, `X-Account`). Then: this nginx checks the token the same way, sets
      `X-Remote-User` from `X-User` and drops the client's; the models go to `/scratch/<acct>/<job>/model.glb`; `/rocm-files/<acct>/...`
      is served only to a token whose `acct` is that directory. Until then: random job ids, jobs per `X-Remote-User`, the internal files
      location (the identity is only as good as the proxy that sets the header).
    - The solid rebuild's grid stays at 512 for both resolutions: at 1024 the fill's `close` (in cells) let the vase leak, and the
      26M-face simplification was slow.
    - Lost in the 2026-11-26 `git clean`: `comfy/example.png` (the TRELLIS example input of `tests/image_cond_verify.cpp` and
      `tools/dinov3_oracle.py`) and `comfy/zimage_mve_0000*_.png` (the ComfyUI reference images). The user may have them in ComfyUI's
      input and output folders. The oracle dumps in `/data` are intact.

16. **Qwen-Image 2.1 (served) and its image edit; Qwen-Image 1 (served).** 2.1 is served: `qwen-image-2.1` on
    `/v1/images/generations` and `/v1/images/edits` (`--qwen-image DIR`), about 127 s for 40 steps at 1024 x 1024 on the BF16 file (the
    int8 file is about eight times slower). Checks: `tests/qwenimage21_pipe_verify` (47.28 dB), `tests/qwenimage21_edit_verify` (BF16
    54.55 dB, int8 54.75 dB), `t/73-qwenimage21.t`, `t/75-qwenimage21-cancel.t`. The asynchronous jobs (`/v1/images/jobs`) and the
    chunked synchronous answers are in git (2026-12-01).
    - Open: the decoder's convolutions (1.36 s at 1024: the BF16 patches 0.38 s, the products 0.6 s; an implicit-GEMM convolution would
      save most of the patches); the flash attention's registers (see the leads below); the ComfyUI workflow's 25 steps with `simple` and
      CFG 1 (its own sigmas: not checked).
    - Open, server: the job endpoints' tests cover a generation, its content (JSON and PNG), the list and the refusals for both
      models, and a cancel for qwen-image-1 (`t/77`, `t/73`); a 2.1 edit job and a 2.1 cancel are not tested. The jobs are in memory
      (a restart drops them); a limit on the wait of a queued job. A chat completion during a 40-step image took 54 s (against 0.1 s without one):
      the image takes the device, not a queue.
    - Qwen-Image 1 (served as `qwen-image-1`; end to end on the engine, 2026-12-04): `tests/qwenimage_e2e_verify` runs the prompt to a 256 x 256
      image with true CFG 4 (negative prompt " ") and 8 steps: the tokens match diffusers (46 ids, 34 dropped), the seeded noise matches
      (4.8e-7), and the image is 32.9 dB PSNR against diffusers' FP32 pipeline (`tools/qwenimage_e2e_ref.py`; the pass mark, 30 dB, was set
      before the first run; mean 3.7 levels, the large differences along the red square's edge). 36 s. A second run gives the same bytes.
      Served: `--models-dir/qwen-image-1` (the four ComfyUI files as symlinks in `/models/qwen-image-1/`) gives `qwen-image-1` on
      `/v1/images/generations`: an RGB PNG, sizes multiples of 16 from 256 to 2048, 20 steps by default, `cfg` 4 (true CFG; cfg 1 takes
      one pass) and `negative_prompt` (" " by default). The layers: `src/qwenimage1_pipe.h` (`qi1_*`, the background job as 2.1's) and
      `ROCm::Inference::QwenImage1`. The VAE decoder takes the latent's size (`dev_vae_decode`'s H0 and W0; 32 for 256). Checks:
      `t/77-qwenimage1.t` (44 checks, with the jobs; `ROCM_INFERENCE_TEST_QWENIMAGE1=/models`), the 256 end-to-end check above (its 32.9 dB, unchanged by
      the VAE change), and a 512 x 512 image at 8 steps, which looks right (a red square on blue). Measured: about 11 s a step at 512 x 512
      and 51 s a step at 1024 x 1024. The 1024 x 1024 image at 8 steps (417 s end to end) is a clean rounded red square on blue, with a dark halo along its
      edge (the edge the 256 check measures; not checked against a reference at 1024). Its jobs (`/v1/images/jobs` with `model`
      `qwen-image-1`, `cfg` and `negative_prompt`) share the one-image queue and the busy state with 2.1's (2026-12-04). The text
      encoder took at most 64 tokens (the template's 34 included), so a prompt of about 25 words or more failed in 2 s with "the image
      failed" (2026-12-04); it takes 1024 now (`kTextMaxTokens`), and the failure names the length. The e2e test checks a 140-token
      prompt (runs, not flat; no reference) and a 2040-token refusal. The synchronous route still answers 200 and sends a failure
      as the body, since its status goes out first. Open: the
      C API's job code repeats `qwenimage21_pipe.cpp`'s (a shared helper would remove the copy); the VAE's middle attention (head width
      384) takes the GEMM path, chunked by rows, at 1024 (its time per launch is not measured). Facts: "ComfyUI" below.
    - Through aicli (2026-12-04): `generate_image` with `qwen-image-1` is a job of this service (`bacc780`). aicli read the job's 202
      as an error until `e81a137`, so the attempts before it failed with "HTTP status 202" while the image was not polled. The first
      picture took 539 s to reach step 10 of 20 at its first poll, so about 17 minutes or more in all. The user found it weak and slow
      and left it as it is.

17. **Z-Image-Turbo: what is open.** Served (`--zimage DIR`, `z-image-turbo` on `/v1/images/generations`; 9 steps by default; sizes in
    multiples of 16 from 64 to 1024; 1024 x 1024 by default). The 1024 run: 24.25 s of DiT and VAE for nine steps, about 41 s end to end
    through the Perl module with the load; PSNR 27.45 dB against ComfyUI's output (seed 42).
    - The chain's remaining cost: flash attention 0.43 s a step; the attention's FP32 output converted to BF16; the modulation. The linear
      plans are not calibrated (the rule's first candidate is already the fastest class there); the table covers 1024 x 1024 only (other
      sizes take the same-bits rule).
    - The warm end-to-end time in the server is not measured against the 30 s target (the model's load dominates the 41 s).
    - Not checked: the 1024 output against diffusers at nine steps (the reference's VAE decode stalled the desktop's graphics ring at
      1024: run it only when the desktop is idle).
    - Unexplained: the BF16 chain and the `SD_ROUND_OUT=1` experiment should match and differ by 1.1 dB (likely the algorithm the tuner
      picked; not proved).
    - `sd_gemm_wmma128` faults on the VAE's conv shape (K 1152, cs_m 1, cs_n = HW): not used, not investigated.
    - Not yet: the memory policy for the pipeline (it stays loaded for the server's life).

18. **FLUX.2 klein 4B and 9B (served); FLUX.2 dev (not served).**
    - Klein: text to image, Apache-2.0, four steps, no guidance, 1024 x 1024 by default. The 4B's files are in `/data/flux2-klein-4b`
      (the VAE and the Qwen3-4B text encoder are links into ComfyUI); its checks and commits are in git (`783a8a9`, `901fe9e`, `007ab8e`,
      `85930e1`, `91279ab`).
    - Klein 9B: the NVFP4 file `/models/FLUX.2-klein-9b-nvfp4/flux-2-klein-9b-nvfp4.safetensors` (8 double and 24 single blocks, width
      4096) and the BF16 `/models/FLUX.2-klein-9b` (complete). Its text encoder is Qwen3-8B (`/models/Qwen3-8B`); its VAE is ComfyUI's,
      under `--zimage`. The stage checks are `tests/flux2_nvfp4_verify`, `tests/flux2_dit_verify` and `tests/flux2_text_verify`, all
      passing. The NVFP4 decode reads each code pair high nibble first and the block scales in cuBLAS's blocked 128 x 4 tile order
      (`882aca1`). At 512 px through the server the NVFP4 image reads "HELLO", the 4B's "HELCO".
    - Served (2026-12-03): the three klein models are aux records found in `--models-dir` (`flux2-klein-4b/`, `FLUX.2-klein-9b-nvfp4/`,
      `FLUX.2-klein-9b/`; the 9B pair also needs `Qwen3-8B/`). Each is listed as usable, loaded by its first request, and unloaded (LRU,
      `make_room`) when another model needs the room; the scan runs at each listing and image request. The flags (`--flux2 DIR`,
      `--flux2-9b-nvfp4 FILE`, `--flux2-9b FILE`, `--flux2-9b-text DIR`, `--flux2-vae FILE`) give the same models at other paths.
      With `--models-max 1` the 9B's load unloads the 4B.
    - Measured on the server 2026-12-04 (`--models-dir /models --zimage /comfyui`, the 9B BF16 included; the serve check passed too).
      Under the default memory policy the three klein models stay loaded together (about 116 GB available, no unloads); the 9B
      repeated, the 9B after the others, and the three at once give the same bytes as each alone. With `--models-max 1` the 4B's
      load unloads the 9B, and the reloaded 9B (66.7 s; the first load took 72.3 s with a cold read) and the NVFP4 after an
      unload give the same bytes as their first images. With `--models-margin 90` a load unloads an idle model the new one does not
      fit beside: the 4B's load unloads the 9B, and the 9B reloads byte-identical. The same unload reaches a chat model: with
      `--models-margin 90` the 9B's load unloads Qwen3-0.6B (its reload takes 0.4 s; its three replies are the same as without the
      unload). With `--store` the reload reuses the stored KV blocks (512 of the 755 prompt tokens, 29.8 MB, mapped from
      `/dev/shm`; the rest prefilled); without the store all 755 are prefilled again. The store works in 256-token blocks, so a
      conversation under 256 tokens publishes and reuses nothing (the first chat test showed none for that reason). Not measured:
      the default margin with a chat model loaded beside the three klein models. The stage bar for the
      BF16 file must be the measured floor, not 1e-2: the engine's image attention at the first double block is 6.3e-4 from float64 (the
      float32 oracle 4.6e-5). The 9B's tokenizer folder is not local (the oracle used Qwen3-8B's own). The float path for bit-level
      parity is tabled (see Tabled).
    - FLUX.2 dev: the DiT is on the engine (2026-12-03): the same `dev_dit` as klein, with the FP8 E4M3 feed-forwards and single linears
      (`sddev::linear_f8_mx` since 2026-12-05; the scalar `linear_f8` before), the guidance embedding, and the output AdaLN in (shift, scale) order; `tests/flux2_dit_verify` ALL PASS at 1 + 1
      and 2 + 2 blocks (RMS 1e-3 to 3e-3). Its file is `diffusion_models/flux2_dev_fp8mixed.safetensors`. The 8 + 48 run, when the
      35 GB file was above the registration limit, registered each block's tensors as it ran (`Options::window`; 15.9 s a call at 64
      tokens, mostly the registration). Measured 2026-12-05: the transformer and the text encoder register whole, together, in one
      process (15.3 s), so the dev API registers the files whole and runs no window. The text encoder is on the engine: `flux2::dev_mistral_stack`
      (`src/flux2_text.cpp`; Mistral-Small-3.1's 30 layers, each registered as it runs); `tests/flux2_mistral_verify` ALL PASS within the
      oracle's own noise. Tokenizer on the engine (2026-12-04): `tokenizer_load_hf_json` (`src/tokenizer_hf.cpp`) reads the
      folder's `tokenizer.json` (byte-level BPE with llama3's pre-tokenizer; the added tokens are split out of the text first;
      `tokenizer_create_llama3` in `src/tokenizer.cpp`). The reference is that file as transformers reads it by default
      (`tekken.json` has another regex; see the regex note under the prompt bullet below).
      `tests/tokenizer_hf_verify`: 331 of 331 prompts (`tests/data/mistral_small31_tokenizer.tsv` from `tools/gen_tokenizer_hf_ref.py`;
      the tokenizers and transformers libraries agree on every one) encode to the same ids and decode back; load and all 331 take
      0.37 s. Refused with the reason: a normalizer, ignore_merges off, byte fallback, another regex, normalized added tokens (mutated
      copies checked). The GGUF tokenizer still passes its Qwen3 reference (21 of 21).
    - Prompt (2026-12-04): `flux2::dev_prompt_ids` (`src/flux2_prompt.cpp`) builds diffusers' text (the system message, then the
      prompt as the user turn with every "[IMG]" removed) as `<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]...[/INST]`, tokenizes it,
      cuts it to 512 and pads on the right with `<pad>` (11). `tests/flux2_prompt_verify` checks the text and the real ids of 12
      prompts (`tests/data/flux2_dev_prompt.tsv` from `tools/flux2_dev_prompt_ref.py`: diffusers' `format_input` and transformers'
      `apply_chat_template` with padding, truncation and 512) and the stage check's 512 ids (`/data/flux2-dev-ref/text-b/ids.i32`):
      all pass; a corrupted line fails.
    - Not settled, FLUX.2's own tokenizer folder is gated (its file list is visible, its contents are not read): (a) the regex.
      The file's pre-tokenizer regex is the one Mistral's Hub discussion #84 calls wrong; the correct one is `tekken.json`'s, which
      transformers applies with `fix_mistral_regex=True` (the discussion's fix is open, not merged). BFL's pinned reference
      (black-forest-labs/flux2 `text_encoder.py`) loads the public Mistral repo with `AutoProcessor(..., use_fast=False)` and no flag,
      which is what this file gives (the slow and fast tokenizers agree on 17 prompts). On the 12 FLUX prompts the Tekken regex changes
      no ids; on the 331-prompt stress corpus it changes 29 prompts (333 of 6564 tokens). (b) the chat template: the FLUX.2 folder's
      `chat_template.jinja` is 2.67 kB and the public Mistral one is 14.8 kB; the rendering of a system and a user turn is not checked
      against the FLUX.2 folder. Its `tokenizer.json`, `tokenizer_config.json` and `special_tokens_map.json` have the sizes of the local
      copies (17.1 MB, 198 kB, 21.4 kB).
    - Open for dev: the scheduler config (dev's is gated; klein's is assumed); the sampler's steps at size (the 50 default is not run); the
      LoRA's role; the FP8 linear's speed (the sampler bullet below).
    - Sampler and C API (2026-12-05): `flux2::dev_generate` takes the guidance (dev's guidance embedding, one pass; klein's file has none
      and ignores it) and refuses an unwindowed transformer that is not registered whole (the GPU would read unregistered memory);
      `dev_mistral_stack(..., windowed)` does the same for the text file. `src/flux2_dev_api.{h,cpp}` (`f2dev_open`, `f2dev_generate`,
      `f2dev_generate_noise`) takes the prompt through the 512-token Mistral prompt, the text stage, the sampler and the decode, and
      registers the three files whole at open. `tests/flux2_dev_run` writes one prompt's PNG (`make build/flux2_dev_run`). With the real
      files, 256 x 256, four steps, guidance 4.0, seed 0, and the stage check's prompt: a red fox in snow facing left (looked at, not
      compared with a reference: the full-size reference is not run; a CPU oracle of the 32B FP8 model does not fit here). Timing on the
      same files: open 3 s, the text stage 3.6 s (512 tokens), the decode 0.9 s, one DiT step 27 s at 256 (768 tokens with the text).
      That was about 2 TFLOPS on the scalar `qi_linear_f8` (its own comment measures 2.4). Replaced for dev on 2026-12-05 by
      `linear_f8_mx` (next line).
    - FP8 linears on the matrix units (2026-12-05): `sddev::linear_f8_mx` (`qi_linear_f8_wmma`, `src/sd_gpu.hip`): the input rounded
      to BF16 once per call (as `linear_bf16` does), the weights read in place and decoded E4M3 to BF16 in LDS (exact), F32 accumulation
      on the 128 x 128 tile of `sd_gemm_wmma128`, `wscale` and the bias in the epilogue. Launches of at most 5e10 multiply-adds. Its
      4-byte loads: a checkpoint's tensor offsets are 4-byte aligned (the F32 scalars between them), and a 16-byte check had sent every
      dev linear to the scalar path (found by the kernel trace). `tests/linear_f8_verify` against the scalar kernel: the largest error
      1.5e-3 of the largest output, RMS 2e-4 to 5e-4, the misaligned cases included. The stage check at 2 + 2 blocks ALL PASS (RMS up to
      3.4e-3 against the 1e-2 gate); klein's check unchanged (ALL PASS). Per DiT step at 256 (768 tokens): the FP8 linears 25.1 s to
      3.4 s (rocprofv3), the step 27 s to 4.6 s; 50 steps 1306 s to 228 s, and the image looks the same as the scalar's (viewed, not
      compared pixel by pixel). One step at 1024 with the text stage and the decode: 47.7 s. Bench (registered weights, the engine's
      way; scalar 1.2 to 1.9 TFLOPS): the matrix kernel 6 to 13 TFLOPS at 768 tokens, 7 to 12 at 4608, where the BF16 path (hipBLASLt,
      the huge tile) gets 8 to 21. A prefetch of the next tile into registers made no measurable difference. The attention: `attn_flash_d128`
      at 285 ms a step at 768 tokens and 1192 ms at 1536 (quadratic), about 2.7 TFLOPS: the next term at 1024 (about 11 s a step).
    - Attention on the BF16 flash kernel (2026-12-05): `attention` takes head width 128 to `attention_flash` (`sd_flash_attn`: BF16 Q
      and K, transposed BF16 V, FP32 out), and `flux2_dit.cpp` calls it instead of `attention_f32`. Its query rows go in launches of at
      most `kFlashLaunchPairs`, which leaves the result bit-identical to one launch (`attention_bf16`, max difference 0). Against the
      FP32 flash on random data (48 heads of 128) the BF16 result is 2.8e-3 RMS relative at 768, 1536 and 4608 tokens. Times for one
      call: 2.0, 6.4 and 46 ms against 4.8, 19.4 and 200 ms (FP32); one launch of `sd_flash_attn` takes 38 ms at 4608. The stage check
      at 2 + 2 blocks ALL PASS, RMS up to 4.2e-3 (the output velocity 3.4e-3, against 2.9e-3 on FP32; gate 1e-2). A 256 px, 4-step
      image (seed 1, guidance 4.0) is coherent (viewed; no same-seed pixel comparison with FP32). Qwen-Image's note says its BF16 flash
      was 1 % off the FP32 reference, so it stays on `attention_f32`; the 2+2 stage check is at 90 tokens, so the longer sequences
      rest on the bench's random-data error.
    - Attention, a further pass (2026-12-05, not shipped): `sd_flash_attn` is 2.5 s a step (504 launches, 37.5 to 38.4 ms a call at 4608
      tokens, 13.6 to 13.9 TFLOPS nominal). Ablations of one call: no P-V matmuls 31 ms; no exp2 36 ms; no barriers around the tile
      store 34 ms; no next-tile global loads 26 ms (the loads of the next K and V tile are exposed, but copying them in coalesced 16-byte
      chunks changed nothing, 38.5 ms). Q re-read from global at each key tile: 50 ms (slower). The kernel spills 46 VGPRs at 256 (in
      the hot loop); removing the spills alone left the time unchanged. A 256-row block (16 waves; K and V shared by twice the rows;
      XOR-swizzled LDS, 64 KB) is byte-identical and 36.5 to 38.3 ms: within the noise, not shipped (patch at
      `/data/flux2-attn/flash256-experiment.patch`). The next lever is a lower-register design (fewer live fragments, the softmax per
      32 keys) or an LDS double buffer for K and V; neither is started.
    - Matrix FP8 kernel without scratch memory (2026-12-05): `qi_linear_f8_wmma` held its activation tile in a `uint4` array, which
      went to scratch memory (80 bytes a lane, a load and a store of it every k tile); the array is a native vector (`u32x4_t`) now,
      and the kernel has 244 VGPRs, no scratch, occupancy 5 (was 232, 80 bytes, occupancy 6). The result is bit-identical: the DiT
      stage check's numbers match the previous run line for line, and `tests/linear_f8_verify` PASS (rel 1.5e-3). Bench
      (`dev_linear_bench`, the matrix kernel, 4608 tokens): 7 to 12 TFLOPS before, 15 to 20 now (linear1 20.0, linear2 15.4, img_mlp.0
      19.8, img_mlp.2 16.3); at 768 tokens 15 to 22 now (was 6 to 13). Tried and not used: a 256 x 128 block tile (251 VGPRs, spills) and a 128 x 256 block tile (256 VGPRs, 11 to 46 spills):
      both slower on every shape. The E4M3 decode is not the limit (no-decode ablation: the same speed).
    - 256-token tile (2026-12-05): not shipped at the 5e10 cap (the step was 6 s slower); shipped at the 1.5e11 cap (see the cap bullet
      below). `qi_linear_f8_wmma256` (512 threads, a 128 x 256 block tile, 178 VGPRs, no scratch,
      256 tokens a block) is 1.4 to 1.5 times faster than the 128-token tile on the K = 6144 shapes in `dev_linear_bench` (single
      linear1 at 4608 tokens 27.5 against 19.1 TFLOPS; img_mlp.0 24.7 against 16.4; `REG_W=1`, the registered weights, the same), and
      the same on K = 18432 and 24576. In the DiT it is slower: `dev_time` (one step = the two-step run minus the one-step run, one
      process, the switch alternated, two pairs) gives 28.4 and 30.9 s a step with the tile, 24.0 and 23.9 s without. The output PNG
      is byte-identical either way, and the stage check passes. The cause is not known. The open question is whether a per-kernel
      profile of one step (rocprofv3) shows the tile's kernels slower in the DiT than in the bench (clocks or power under a long run, or
      a call the bench does not make). The patch is `/data/flux2-tile256/tile256-experiment.patch`. Judge a tile by the step time in
      `dev_time`, not by the bench alone.
    - Profile of one 1024 px step (2026-12-05, rocprofv3 kernel trace of `flux2_dev_run` at 1 step; `/data/flux2-profile/dev_1024_step_fd0f944.db`,
      tables `kernels` and `kernel_symbols`): the run is 32.7 s with the GPU busy throughout, in three phases: the text stage 0 to 4.0 s
      (3.6 s of kernels, BF16), the DiT 4.0 to 28.0 s (23.0 s), the decode 28.0 to 32.7 s (3.5 s). In the DiT, the FP8 linears
      (`qi_linear_f8_wmma`) are 16.0 s (69%), attention (`sd_flash_attn`, 504 launches) 2.5 s, the hipBLASLt BF16 GEMMs 2.3 s, and the rest
      2 s. The FP8 linears split by launch: the K = 24576 linear (`out` 6144) took 7.5 s at 256 tokens a launch (96 blocks, 9 TFLOPS in
      situ), because the 5e10 multiply-add cap allowed only 96 to 288 blocks a launch and the GPU's CUs stood idle.
    - FP8 launch cap 1.5e11 (2026-12-05): `linear_f8_mx` takes up to 1.5e11 multiply-adds a launch (was 5e10; about 15 ms at 20 TFLOPS,
      under the 50 ms bound). `dev_linear_bench` (registered weights, 4608 tokens) runs the four dev shapes 1.4 times faster at 1e11 to
      2e11 (linear1 169 to 116 ms, linear2 121 to 68, img_mlp.0 124 to 75, img_mlp.2 67 to 54) and 3e11 is worse again. The DiT step, by
      `dev_time` with the switch alternated: 24.4 and 24.8 s at 5e10, 21.4 and 21.3 s at 1.5e11 and 2e11. The stage check is identical,
      `linear_f8_verify` passes, and the 1024 px PNG is byte-identical to the 5e10 run. In the kernel trace (`/data/flux2-profile/dev_1024_step_cap1p5e11.db`)
      the FP8 linears fall from 16.0 s to 14.6 s (launches from 2904 to 1080) and the DiT's kernel time from 23.0 s to 21.6 s; the
      rest of the 3.3 s step gain is probably launch and sync overhead (a host sync follows each launch), which the trace's per-dispatch
      overhead also inflates in the old run. Tried and not kept: the attention's launch cap
      (`kFlashLaunchPairs`, 2^27 to 2^29: 21.7 to 22.8 s a step, within noise).
    - 256-token tile at the 1.5e11 cap (2026-12-05): shipped. `dev_time`, alternated, two pairs: 19.4 and 19.6 s a step with the tile,
      22.6 and 21.7 s with the 128-token tile (one build, a switch since removed). The stage check is identical, `linear_f8_verify`
      passes, and the 1024 px PNG is byte-identical to the 128-token run. The 6 s loss of the tile at 5e10 is gone with the larger
      launches; why the small launches hurt it is not established.
    - FLUX.2 VAE decode (2026-12-05): 2.6 s warm at 1024 (3.6 to 3.8 s before; the first decode of a process takes 4.4 s). Two changes:
      the FP32 convolution runs as an implicit GEMM (`sd_conv_af128`: the B tile is read from the input under each tap, so no im2col
      matrix is written or read back; `sd_conv_taps` builds the per-tap table), and `sd_gemm_af128` prefetches the next k tile into
      registers (the same tiles and order of products). Both are in the FP32 path that the other VAEs and the vision tower use, so
      `sd_vae_verify` (cosine 1.0000000), `audioldm2_vae_verify` (rel L2 5.8e-7) and `vision_verify` (Qwen3.5-0.8B, all rows) pass, as do
      `flux2_vae_verify` (ALL PASS, rel 5.7e-6) and `flux2_dit_verify` (2+2, identical to before). The 1024 px, 2-step PNG is
      byte-identical to the one before, and the decoded image's checksum is unchanged. Both kernels use 151 to 152 VGPRs, no scratch, 9 waves
      an SIMD. Tried and rejected: the BF16 convolution route for the FLUX.2 VAE (`conv2d_f32`'s non-exact path, the BF16 patches) fails the
      oracle: max difference 0.0221 on an image range of 0.936 (rel 2.4e-2) against a 1e-3 tolerance; the FP32 route is kept.
      The VAE's remaining costs are about 0.6 s of silu, groupnorm and add, not yet tuned.
    - Server (2026-12-05): `flux2-dev` is an aux record, a unit of the memory policy (71.4 GB), loaded by its first request. Its files:
      the transformer (`--flux2-dev`, else `--zimage`'s `diffusion_models/flux2_dev_fp8mixed.safetensors`), the text encoder
      (`--flux2-dev-text`, else `text_encoders/mistral_3_small_flux2_bf16.safetensors`), the tokenizer (`--flux2-dev-tokenizer`, else
      `--models-dir`'s `Mistral-Small-3.1/tokenizer.json`) and the VAE (`--flux2-vae`, else `--zimage`'s). Bindings: `ROCm::Inference::Flux2::Dev`
      and `_f2dev_*` in `Inference.xs` (`src/libinference.map` exports `f2dev_*`). The route takes `guidance` (0 to 20, 4 by default; refused
      for klein) and `steps` (50 by default). Checked on a local server (port 8099, not the deployed one): `/v1/models` lists it; a 256 x 256,
      four-step request is byte-identical to `flux2_dev_run`'s PNG (md5 61383db1...); a repeat is identical; guidance 25 gives 400; klein 4B
      still makes its image (256 x 256, four steps) and refuses guidance. Not run: the 50-step default (about 23 minutes at 256 x 256 at
      this speed) and 1024 x 1024. `./aicli.git`'s `generate_image` description does not list `flux2-dev` (that repository: the user's
      go-ahead first).
    - Regressions 2026-12-05: `tests/flux2_mistral_verify` ALL PASS (the windowed default); `tests/flux2_generate_verify` (klein's
      sampler, 4 steps, tolerance 0.15 by its own noise floor) ALL PASS; the klein path has no guidance and no unwindowed call changed.

19. **CAD and PCB design (investigated 2026-11-26, not started).** A working object (a whistle: a windway, a chamber, an edge) is CAD, not
    a generated mesh. The field's answer: a model writes CAD code (CadQuery, build123d or OpenSCAD) that a kernel runs into an exact
    B-rep, then STEP or STL; for boards, circuit code (SKiDL, atopile, tscircuit) into KiCad, with placement and routing by tools. The
    user agrees with this analysis (2026-11-26).
    - Open-weight CAD models: cadrille (ICLR 2026, Apache-2.0; Qwen2-VL-2B; points, views or text to CadQuery), CAD-Recode (ICCV 2025;
      Qwen2-1.5B; CC BY-NC), CAD-Coder (MIT; an image to CadQuery). They know mechanical parts (sketch and extrude, holes, fillets), not
      organic shapes.
    - Blender Python, for meshes and organic shapes: BlenderLLM (weights' licence to check), MeshCoder (release not confirmed), LL3M (no
      trained model: planner, retrieval, coder and a critic over stock LLMs), and blender-mcp (MIT; it runs generated code unguarded, so a
      sandbox is needed).
    - PCB: no open model designs a board. Placement and routing are KiCad, Freerouting (open), and commercial tools.
    - Options: (a) tools in the harness (aicli; the user's to approve): a `cad` tool running OpenSCAD or CadQuery code in the sandbox to
      STL or STEP, plus a rendered view for the vision model to check; a `blender` tool the same way; SKiDL, `kicad-cli` and Freerouting
      for boards; the local chat models write the code (no new model on the engine). (b) cadrille on the engine (Qwen2-VL-2B and a point
      encoder): an image, or TRELLIS's mesh as points, to editable CadQuery. (c) CAD-Recode (non-commercial licence).

20. **OCR: Nanonets-OCR2-3B (Qwen2.5-VL, 3B) on the engine: served at `POST /v1/ocr` (`--ocr DIR`).** The whole path is on the engine
    (the processor, the vision tower, the language model with M-RoPE, the C API with a background job, the Perl binding and the route).
    Verified against transformers 5.5.1 (`tools/ocr_qwen25vl_oracle.py`): a test page, a portrait page, a banner, a small card, a question
    prompt, and a 382-token answer through the server (`t/76-ocr.t`). Pictures are capped at 8192 patches (about 2048 merged tokens; the
    cache holds 2560 rows, prompt and answer together). EXIF orientation is applied to every picture (decision 2026-11-29); the oracle does
    not rotate, so a rotated photo's check must hand it the rotated picture.
    - Decode: 77 ms a token (a 294-token page takes about 23 s). The user decided to leave it (2026-11-30). 40 ms needs the weight bytes
      halved, which needs a quantised weight path (a numerics decision for the user). The chunked one-row attention and the one-row
      products are dead ends (see Tried).
    - JPEG decodes with libjpeg-turbo (as PIL does). The describe answers on two showcase photos are close to transformers' but not
      identical: the JPEG pixel rows differ from the oracle's in 0.24% of values (up to 2 levels, the resize's arithmetic). Every JPEG
      consumer uses libjpeg now; not re-checked there.

21. **A download script to recreate `/models` (TODO, not started).** `tools/mmproj/fetch_vision.py` (committed) fetches a checkpoint's
    vision tensors into a checkpoint directory; the rest is open. Goal: a script that rebuilds what the server serves under `MODELS_DIR`,
    from the Hugging Face repositories and the ComfyUI tree, with `rocm-convert` and each file's quantization (the file name gives it).
    Requirements: in Perl (decision 2026-12-02; the Python script with no PyTorch in it is to be ported when next touched); resumable
    downloads with a size or SHA-256 check (the links ran at 1 to 11 MB/s); each rebuilt file compared with the current one (size, and
    `tests/mmproj_verify.py` for the towers); gated repositories left out.
    - Inventory of `/mnt/data3/models` (= `/models`) on 2026-12-02, which the script must cover:
      - Chat GGUFs: `GLM-5.3-Flash-FAST`, `Qwen3.8-Flash-Next-Q4_0_ROCMFP4_FAST-PLE_Q8_0`, `Qwen3.8-27B-Q4_0_ROCMFP4_FAST`,
        `Qwen3.6-35B-A3B-ROCMFP4`, `Qwen3.5-4B-ROCMFP4`, `Qwen3.5-0.8B-UD-Q8_K_XL`, `Qwen3-0.6B-Q8_0`, `gemma-4-26B-A4B-it-Q4_0_ROCMFP4`,
        `embeddinggemma-300M-Q8_0`. Their source checkpoints and conversion options are not recorded in the repository: writing them down
        is the first step.
      - Vision towers (`NAME.mmproj.gguf` beside the chat GGUF; five of them): four come from `fetch_vision.py` on Qwen/Qwen3.5-4B-Base,
        Qwen/Qwen3.6-35B-A3B, Qwen/Qwen3.8-27B and Qwen/Qwen3.8-Flash-Next, then `rocm-convert --mmproj`; the 0.8B's is a copy of
        `/data/vision-ref/q35-0.8b-mmproj.gguf`. Gemma has none (the engine has no gemma vision).
      - Speech: `qwen3tts-talker.gguf` (BF16), `qwen3tts-codec.gguf` (`rocm-convert` of the 0.6B Base checkpoint and of its speech
        tokenizer's decoder), `whisper-tiny.gguf`, `voices/`.
      - Image and 3D: `trellis2/` (TRELLIS.2-4B, TRELLIS-image-large; DINOv3 and BiRefNet are links into the ComfyUI tree), `audioldm2/`,
        `flux2-klein-4b/` (the transformer; its VAE and text encoder are links into the ComfyUI tree), `minimax-h3/` (the four GGUFs that
        serving uses; `te-quant/text-encoder-q8_0.gguf` is kept; the alternates were removed on 2026-12-02; `/hf/MiniMax-H3-Image` is the
        source for remaking them with `rocm-convert --type`). Since 2026-12-03 also `FLUX.2-klein-9b-nvfp4/`, `FLUX.2-klein-9b/` and
        `Qwen3-8B/` (the user's downloads; the 9B text encoder).
      - ComfyUI tree (`/mnt/data1/comfyui-data/models`, mounted at `/comfyui`; not under `/models`): Z-Image, Qwen-Image 2.1, BiRefNet,
        DINOv3, the FLUX.2 VAE and the Qwen3-4B text encoder. The script checks these are present; it does not fetch them.
      - Not to recreate: `combined-test/` (hard links and duplicates; its 122B file was deleted 2026-12-02, item 13) and
        `qwen3tts-talker-f32.gguf`. These are cleanup candidates; the user decides.

## Audio, vision and image: what is open per feature

| Feature | Open |
|---|---|
| **Speech output** (`/v1/audio/speech`, Qwen3-TTS 0.6B) | Pieces do not share prosody (decided: kept); a streamed WAV's header is not a finished file; the sampled frames are not torch's (its generator); one request at a time per talker |
| **Speech input** (`/v1/audio/transcriptions`, Whisper tiny) | The cut between windows is a pause, not a timestamp; languages other than English are checked only on the token table (plus one French clip); the GPU path (the host runs it: about 0.4 s for the encoder per window) |
| **Text to audio, AudioLDM 2** | One clip at a time (about 48 s for 5 s at 100 steps); only that setting is checked against diffusers; the T5 tokenizer is the engine's own unigram Viterbi, not SentencePiece |
| **Vision** (`image_url` in chat) | The tower runs on the GPU (`vision_encode_device`, `src/vision_gpu.cpp`); the host reference is kept for checks (`build/vision_gpu_verify`). Attention is the tensor-core kernel `attn_wmma_d64` (relative error 1e-3 on the output; threshold 2e-3). Warm: 4096 patches 1.2 s; 47524 patches (a 12 MP photo at native size) 81 s, 70 s of it attention; the linears are FP32 (about 1.3 TFLOPS). The 4B is checked only against the host reference, not transformers; the store does not share image sequences. On the deployed service (2026-12-01) no served model lists `vision`, and the data-URL form and a vision answer are not checked there |
| **sd-turbo** | One image at a time; the seeded noise is not torch's; only the one-step sampler |
| **MiniMax-H3-Image** | Item 7 |
| **Z-Image-Turbo, Qwen-Image, TRELLIS.2** | Items 17, 16, 15 |
| **OCR** (`POST /v1/ocr`, Nanonets-OCR2-3B) | Decode 77 ms a token (item 20); the pixels within one 8-bit level of torch's; a cap of 8192 patches |
| **FLUX.2 klein 4B and 9B** (`/v1/images/generations`, `flux2-klein-4b`, `flux2-klein-9b-nvfp4`, `flux2-klein-9b`) | All three served and measured on the server, the 9B BF16 included (item 18). The serve check (2026-12-04) and the aicli suite (another session, 2026-12-04) are done |

Not on this host, or not checked: the 4B vision tower; the Whisper GPU path (only whisper-tiny is here); ffmpeg's encoders on any host
other than the image.

## Per-model gaps

Not re-tested for this summary. A blank means no open item is recorded.

- **GLM-5.3-Flash (glm5-next):** the CPU pass has a block store, measured through the server (item 2: cold 15 min, a resume of 50 s with
  1280 tokens reused, the same replies); the memory check's warning is open. Prefill 1.5 tok/s and decode 1.0 to 1.2 tok/s at 1.3k tokens
  on 2026-11-30; the deployment is unmeasured (item 3). The GPU pass has no store, and its divergence fix is unverified (item 2). The MTP
  block (blk.45) is not bound as a draft head (the index is shared, so a verify's rollback must roll it back too). Sparse MLA prefill is
  about 40% of a long prefill and is not on WMMA. Batched sequences are not supported. Its vision track (`glm5_next_vision`) is not
  started. Speed work tabled (user, 2026-11-12: 4.3 to 7.6 tok/s is fine).
- **Qwen3.8-Flash-Next (qwen4exp):** item 11. Its `--parallel` and store checks are on the deployment (item 9).
- **Qwen3.5 (0.8B, 4B, 122B):** vision on the GPU (2026-12-02; its attention is FP16 on the tensor cores, see the Vision row); the 4B's
  vision is not yet checked against transformers. The picture is not capped (2026-12-04, the user's decision): `pixels` has no maximum
  unless `max_pixels` is given, so a 24 MP picture gives 94k patches and about 577 MB of host pixel rows. Launches (AGENTS.md's 50 ms
  rule, rocprofv3, 2026-12-04): at 24 MP the longest were the GELU at 17 ms (one launch per layer, now in 16M-value launches: 0.75 ms,
  `f976d9e`), attention at 14 ms and the GEMM at 12 ms. Open: attention's 128-row floor makes its launch grow with the patch count
  (about 14 ms x N / 94k), so it passes 50 ms near 85 MP (an estimate, not measured).
- **Qwen3.6-35B:** the full regression's perplexity baselines are not recorded (item 5). The MoE decode streams its experts at about
  125 GB/s against about 200 for dense layers (latency-bound launches). Its Q4_0 forward_verify drifts to cos 0.989 at layer 21 (smooth; the
  next token equals llama.cpp's); the suite's row uses min cos 0.985.
- **Qwen3.8-27B (dense, ROCmFP4_FAST):** compute-bound on `matmul_wmma_q4_0_rocmfp4_fast` (about 26 of 59 TOPS, 70% of a 32k prefill). The
  epilogue fix (FP16 WMMA on pre-scaled weights, twice the LDS) is tabled.
- **Qwen3 (0.6B and the rest of the family):** prefill against token-by-token decoding is a bound, not exact (up to 0.4 logits on
  Qwen3-0.6B; the top token the same). Exact only with `QMATVEC_NO_WMMA=1`.
- **Gemma-4 26B (gemma4):** prefill is fp32 for Gemma (about 3x slower than the WMMA prefill; the user's decision).
- **Nemotron-3 (Nano, Super):** the reply format is not checked against its template.
- **Llama 3.x:** no Llama 3.1 files here; its built-in tools (`<|python_tag|> brave_search.call(...)`) are not parsed.
- **Mistral:** llama architecture with a SentencePiece tokenizer; untested (an older architecture, tabled).
- **Qwen2.5-0.5B:** no quantized KV cache (2 x 64 cannot satisfy `n_kv * D % 256 == 0`).
- **DeepSeek-V4 (deepseek4):** not implemented: the engine has no KV compressors, hash routing or grouped output projection. Like GLM it does
  not fit 128 GB resident and would use the expert pager. Its MTP layer is a separate draft file (later).
- **FLUX.2 klein 4B and 9B:** item 18. **Nanonets-OCR2-3B (ocr):** item 20.

## Open leads (speed and quality; not scheduled)

Speed:
- Long-context prefill attention runs at about 25% of the FP16 WMMA peak. The attention kernel alone (`build/attn_bench`, 1024 tokens at
  position 31,744): D 256 at 17 TFLOPS, D 128 at 12, D 64 at 13. The lever left is registers (D 256 runs 4 waves per SIMD at 256 VGPRs).
  Share of a 32k prefill in attention: Qwen3-0.6B 84%, Gemma-4-26B 67%, Llama-3.2-1B 63%, Qwen3.6-35B 35%, Qwen3.5-4B 28%,
  Nemotron-Nano 25%, Qwen3.8-27B 20%.
- MTP verify: read the experts shared by the verified tokens once (about 19% of a 2-token pass's expert bytes). Draft cost 2.7 ms, mostly
  the head's LM head (a vocabulary cut hurts other scripts; a shortlist from the main model's top logits, or an int8 copy).
- Decode leftovers on Flash (each under 5%): `moe_router`, `hc_norm`, `deltanet_rule`, `hc_mix`, about 930 launches of about 1.7 us of gaps.
- Prefill: `deltanet_conv` at about 100 GB/s; the quantizing producers compute both Q8_0 and Q8_K though each consumer reads one; attn_k and
  attn_v as two launches (about 1%).
- Small F16 matrices (1024 to 2048 rows) are latency-bound at 55 to 76 GB/s; BF16 FFN down (K 17408) is the slowest shape (23 TFLOPS). MoE
  experts in F16 or BF16 run `matmul_f_id` (no model here has them).
- hipBLASLt's FP32-output plans (2026-11-26): the first candidate (the tuner's numerics) is a slow algorithm, about 5.5 TFLOPS on the DiT
  shapes, where the faster ones have other numerics; `sd_gemm_bench` measures this path (5.5 TFLOPS now, 25 when the timing chose).
  Z-Image's DiT and Qwen-Image 2.1's BF16 file use BF16 outputs; any other FP32-output large product (the VAEs' convolutions are
  calibrated, `blt_calib.h`) is worth checking.
- Qwen-Image 2.1's decoder (1.36 s at 1024): the products about 0.6 s (about 25 TFLOPS), the BF16 patches 0.38 s (about 49 GB written and
  read again at 1024), the norms 0.16, the widening 0.13. An implicit-GEMM convolution (the taps read from the activations, no patch matrix)
  would save most of the patches' share. Qwen-Image 1's VAE (`src/qwenimage_vae.cpp`) still takes the FP32 route (`qi21_linear_bf16`,
  about 3 TFLOPS); the same BF16 route applies when it is served.
- Z-Image's MLP-down shape: its weights have a 20 KB row stride (read in place, fixed); the activation copy is ours to lay out. The
  engine's own `sd_gemm_wmma256b` reached 19 to 20 TFLOPS on QKV and MLP-up and 9 to 13 on MLP-down (58 to 63% of the wave cycles waiting
  on vector memory, L2 hit rate 3%); hipBLASLt runs these now.
- Qwen-Image 2.1's flash attention (`sd_flash_attn`, head width 128, BF16): Q lives in 64 registers and 46 of 256 VGPRs spill
  (`-Rpass-analysis=kernel-resource-usage`); about 12 TFLOPS. A kernel under the limit is the lever, worth about 0.5 s a step at 1024. The
  next-tile prefetch is in (bit-identical).

Speech:
- Matvec kernels at 175 to 206 GB/s (the predictor stack: about 905 us against a floor of about 760 at 256 GB/s; fewer launches and the
  samplers' sort are the leads, a few percent each).
- Codec host stages: 36 ms of a 142 ms piece run on the host before the device; overlap them with the device's work or move the
  pre-convolution and the upsamplers to the kernels. The kernel-7 inner loop of the residual units is 63% of the codec.
- Whisper's encoder: the attention allocates a score vector per query and head (about 9000 allocations a call); the decoder's
  cross-attention runs on six threads. Low value: only whisper-tiny is here.

Quality and correctness:
- K-quants dot Q8_K activations (one scale per 256, as ggml's CPU backend); ggml's GPU backend uses Q8_1 (per 32): about 1% better
  perplexity at Q2_K. An option for the K-quant kernels.
- The Q8_0 predictor's activations are read as `float4` from dynamic shared memory, which assumes 16-byte alignment (true here, not
  guaranteed by the language). A toolchain change would show in the predictor's timing and codes first.
- The predictor's Q8_0 draws differ from BF16's in about 1 case of 43 (total variation mean 2.3%). The BF16 default stays.
- One forward_verify run on the 35B hit a GPU memory fault in `matvec_q8_id_q5_K`, never reproduced; likely the test buffer overrun fixed on
  2026-11-04. Close after a few clean runs.
- The XS module lacks `inference_prefill_logits`, `model_name` and `set_seed` (add when a Perl user needs them).
- Raw completions (done 2026-11-30): `prompt` as an array and `logprobs` (0 to 5), in the serial and the `--parallel` paths, checked by
  `tests/logprobs_verify`. Open: several prompts with `--parallel 2` are refused (one raw job is one prompt); chat's `logprobs` are not
  implemented.
- GLM's chat template key order: Perl's hash order differs from Python's (`tool.items()` and `|tojson` sort keys), so GLM's tool definitions
  may render differently. Not measured. Fix: keep each object's key order from the JSON parser.

## ComfyUI

`/comfyui` holds the user's model library (safetensors). What the engine has of it, and where the references are:

- **Z-Image-Turbo** (`diffusion_models/z_image_turbo_bf16`, `text_encoders/qwen_3_4b`, `vae/ae`): served (item 17). References: diffusers
  0.43.0 in `/data/zimage-lib2` (`PYTHONPATH=/data/zimage-lib2` with the system python; torch 2.9.1 ROCm, transformers 5.5.1);
  `/data/zimage-ref` (`ref_gen.py`, the stage dumps, `z1024/`, the Qwen3-4B config and tokenizer). The ComfyUI reference image for 1024 /
  seed 42 (`comfy/zimage_mve_00001_.png`) was lost in the git clean (item 15); its noise is `torch.Generator('cpu').manual_seed(42)`,
  `torch.randn(1, 16, 128, 128)[0]` (`ZI_NOISE=<file>` for `zimage_1024_verify`).
- **Qwen-Image 1** (`diffusion_models/qwen_image_fp8_e4m3fn`, MMDiT, 60 blocks, dim 3072, plain E4M3 without scales; the edit variant
  `qwen_image_edit_2509_fp8`; text `text_encoders/qwen_2.5_vl_7b_fp8_scaled`; VAE `vae/qwen_image_vae`; Lightning LoRAs): every stage on the
  device passes `tests/qwenimage_verify` (the oracle `/data/zimage-ref/qwenimage/`). Facts for the server path: true CFG 4 by default (two
  DiT passes); the sigmas linspace(1, 1/n, n) with the exponential dynamic shift (base 256 -> 0.5, max 8192 -> 0.9, shift_terminal 0.02);
  RoPE axes (16, 56, 56), theta 10000, scale_rope on (the text positions start at max(h/2, w/2)); the timestep is t/1000 with a 1000x
  sinusoid. `ref_pipeline.py` differs from the stage checks by 6 to 15% over 8 steps: it is not the reference for the engine. The end-to-end
  check (item 16) uses `tools/qwenimage_e2e_ref.py` in FP32, with the math SDPA backend (the flash and memory-efficient kernels fail here).
- **Qwen-Image 2.1** (ComfyUI int8 ConvRot files): the DiT (32 blocks), the Qwen3-VL 8B text encoder and the residual VAE (64 latent
  channels) on the device match their FP32 oracles (`/data/zimage-ref/qwenimage2`, `/data/zimage-ref/qwen3vl`). Open: item 16.
- **FLUX.2** (`diffusion_models/flux2_dev_fp8mixed`, the dev DiT; `text_encoders/mistral_3_small_flux2_bf16`; `vae/flux2-vae`; LoRA
  `Flux_2-Turbo-LoRA`): item 18. The klein 4B's and 9B's files: item 18.
- **SD1.5 family:** `checkpoints/DreamShaper_8_pruned`, `vae/vae-ft-mse-840000-ema-pruned`, `diffusion_models/lotus-depth-d-v1-1` (depth
  output), `loras/nlc_pink`. The engine's sd is SD2.x: a config-driven UNet and an LDM key converter are needed. Not planned.
- **Utility models:** BiRefNet and DINOv3 are on the engine (item 15). MoGe-2 (`geometry_estimation/moge_2_vitl_normal`) and Pixal3D
  (`diffusion_models`) are not planned.
- **Qwen-Image InstantX ControlNet Union** (`controlnet/Qwen-Image-InstantX-ControlNet-Union`, BF16, 181 tensors): a ControlNet for
  Qwen-Image 1 (dim 3072: five `controlnet_blocks`, `controlnet_x_embedder`, and five transformer blocks). The engine has no ControlNet code.
  It applies only to Qwen-Image 1 (served, item 16), so it is not started.
- **full_encoder_small_decoder** (`vae/full_encoder_small_decoder`, F32, 251 tensors): its encoder has the same shapes as `vae/flux2-vae`
  (`encoder.conv_out` 64x512x3x3), and its decoder is narrower (`decoder.conv_in` 384 channels against 512). It is probably a faster decoder
  for FLUX.2 latents; that is not checked against `flux2-vae`'s output. The engine does not use it.
- **Verified 2026-12-04 (references in the repo, links from `/models`; not a run of each model).** Served through the links or the
  `/comfyui` mount: Z-Image-Turbo (its DiT, `ae`, `qwen_3_4b`), Qwen-Image 2.1 (BF16 and int8 ConvRot DiTs, `qwen3vl_8b_int8_convrot`,
  its VAE), Qwen-Image 1 (`qwen_image_fp8_e4m3fn`, `qwen_2.5_vl_7b_fp8_scaled` with its tokenizer, `qwen_image_vae`), FLUX.2 klein 4B
  (`flux2-vae`, `qwen_3_4b`), TRELLIS.2 (`birefnet`, `dino_v3_L_naf_fp32`; the TRELLIS.2 weights come from `/data/trellis2`). All the
  links into this tree resolve. On the engine but not served: `flux2_dev_fp8mixed` with `mistral_3_small_flux2_bf16` (item 18). Not read by
  the engine, no code or test names them: `qwen_image_edit_2509_fp8_e4m3fn` (the Qwen-Image 1 edit; the edit is 2.1's), the Lightning
  LoRAs for Qwen-Image 4 and 8 steps and the Qwen-Image edit Lightning LoRA, `Flux_2-Turbo-LoRA`, `trellis_2_int8_convrot` with the two
  TRELLIS VAEs `trellis_2_shape_vae_bf16` and `trellis_2_texture_vae_bf16`, the Pixal3D pair, `moge_2_vitl_normal_fp16`, and the SD1.5 files
  (`DreamShaper_8_pruned`, `vae-ft-mse-840000-ema-pruned`, `nlc_pink`, `lotus-depth-d-v1-1`, the `configs/*.yaml`). Not started:
  `Qwen-Image-InstantX-ControlNet-Union`. `text_encoders/.cache/huggingface` holds about 0.6 GB of `.incomplete` downloads and a lock for
  `mistral_3_small_flux2_bf16`: leftovers, not deleted (the user's library).

Decisions (2026-11-20): the component API and the node package are on hold until the engine supports the models. The node API is ComfyUI's
(a node is a Python class: `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, `CATEGORY`, registered through `NODE_CLASS_MAPPINGS` or
`comfy_entrypoint()` in V3; nodes pass MODEL, CLIP, VAE, CONDITIONING, LATENT, IMAGE). Ours would be the step set those nodes call (encode
text, sample, decode). Memory policy: load per request; a request that needs room evicts the least recently used idle model (`make_room`).
The image models stay BF16 (or F32); GGUF quants only as an explicit choice; FP8 sources stay FP8 in the engine's FP8 operand path.

## Decisions by the user

- 2026-12-03: MiniMax-H3-Image's default is the exact path; the fast linears stay an option (item 7).
- 2026-12-04: confirmed again: MiniMax-H3-Image's fast path is not the default; the exact path stays the default.
- 2026-12-03: models are found in `--models-dir` and loaded on their first request, never all at start; each can be unloaded (LRU); run.sh
  passes no FLUX.2 flags (the server scans the directory).
- 2026-12-02: new download, conversion and check scripts are Perl, to limit the dependencies: the server and `rocm-convert` are Perl
  already, so a Perl script adds no interpreter. Python stays for the reference oracles that run PyTorch (`tools/alpamayo2/`,
  `tools/ocr_qwen25vl_oracle.py`, the diffusers and transformers oracles). This limits new Python rather than banning it.
- 2026-11-30: the FLUX.2 klein float path is tabled ("table the float patch for now"); the bf16 noise floor is the current state.
- 2026-11-30: the aicli `generate_image` default stays z-image-turbo; klein (4B and 9B) is listed by hand in the tool's description, not
  from the service's model list (the user's choice, for reliability).
- 2026-11-30: the OCR decode stays at 77 ms a token (item 20).
- 2026-11-30: the container's time zone comes from the host through `run.sh` (`TZ`: the host's zone, by lookup).
- 2026-11-29: the OCR's temporal positions follow transformers 5.5.1, the version of the oracle (an older version differs: item 20).
- 2026-11-29: the OCR's decode is the user's to take further: a quantised weight path changes the numbers (item 20).
- 2026-11-29: pictures are rotated by their EXIF orientation before the vision and OCR paths (a phone photo is shown the right way up). The
  oracle does not rotate, so its checks on such photos use the rotated picture (item 20).
- 2026-11-26: 3D printing: hollow prints are wanted (cheaper, and some objects only work hollow), with walls of at least 2 mm; a solid
  request stays solid; a model's own hollows (a whistle's) are kept. The STL is a closed solid by default. Access to the 3D files by the
  harness's login waits for the projects to join (item 15 i).
- 2026-11-25: TRELLIS.2 without RemeshMesh (the sharper result).
- 2026-11-22: hipBLASLt as a dependency; BF16 outputs for the DiT's large linears.
- 2026-11-16: the speech pieces keep their own prosody. ffmpeg is in the image. The Q8_0 predictor is an option (BF16 default).
- 2026-11-16: Gemma-4's prefill keeps fp32 (the 3x prefill cost accepted).
- 2026-11-16: request logs roll over each hour; the user deletes old files.
- 2026-11-16: requested: KV snapshots during prefill, every 500 tokens, opt-in for the large CPU-only models (item 2). Done for GLM on the CPU
  pass (2026-11-30): the grid is per 256-token block, so `--store-snapshot-every 2` is 512 tokens (the default 4: 1024).
- 2026-11-15: audio closed as functionally complete; the talker's and codec's device paths are the default.
- 2026-11-14: the image models load from the original checkpoints, not GGUF conversions; LLM safetensors loading is left as is.
- 2026-11-14: the DiT's BF16 stays the default; the mixed Q8_0 recipe stays supported as an option.
- 2026-11-12: GLM-5.3's speed work is tabled (4.3 to 7.6 tok/s is fine).
- 2026-11-07: a conversation's KV persists; one conversation's cache is not cleared by another's.
- 2026-11-04: the older architectures (gpt-oss, deepseek2, glm4, phi3, gemma2 / gemma3, Mistral) are tabled.

## Tabled

- GLM-5.3-Flash speed work (see above).
- Older architectures: gpt-oss, deepseek2, glm4, phi3, gemma2 / gemma3, Mistral.
- The ROCmFP4_FAST WMMA kernel work ("move on, table this for now", 2026-11-04).
- A CPAN release of ROCm::Inference, Minijinja and Web::Route (the Docker image builds them from source).
- A disk tier for the KV store.
- The FLUX.2 klein float path for bit-level parity with diffusers (2026-11-30, "table the float patch for now"): the transformer's linear
  layers in FP32 instead of the bf16 input rounding. The noise floor measured is the current state (RMS 5.7e-3 at 8 x 8, 9.1e-3 at 16 x 16,
  the 1024 image 5.6e-3); the cost (speed, memory) is not measured.

## Tried and rejected (measured; do not repeat without a new idea)

- Prefill attention with 32-position blocks (2026-11-12): slower on every shape (D 256 41.7 / 42.7 ms against 31.7 / 32.6, D 128 28.3
  against 22.8, D 64 22.7 against 21.0). The same code with 16-position blocks already loses 8 to 19% on D 256 from the aliasing; the Q row
  padding is neutral.
- GPU reads of an unregistered mapping (2026-11-11, with `amdgpu.noretry=0`): a kernel reading unregistered pages that are in memory hangs
  the GPU (a full reset after about 20 s, no page fault logged). Registration is not optional.
- HIP graphs for decode launch gaps: about 0.3% (1.96 vs 1.88 us per dependent kernel).
- Small-kernel merges (moe_combine into add_rmsnorm: slower, each workgroup recomputes the expert sum).
- WMMA operand pipelining in the FAST kernel: 10% slower (173 VGPRs); bigger dense WMMA tiles, 2 tiles per wave, 32 weight rows per wave: no
  gain.
- Decode attention on a Q8_0 cache: 16-byte K pieces, 4 V dims per thread, 128-position chunks: no gain.
- Flash prefill prefetch of the next K/V block at D 256: spills (13 VGPRs), -5%; kept for D <= 128 only.
- MTP vocabulary shortlist: +2 to 5% on English, -18% on Chinese (tokens spread over the vocabulary).
- moe_router: per-wave argmax top-k instead of the bitonic sort (15.3 vs 14.3 us); 8 waves per router row.
- Unrolling the FAST matvec quad loop by 2; fewer lanes per row for the Q8_0 matvec (32 is best).
- IQ WMMA staging prefetch; a K rotation per workgroup in the expert kernels.
- Loads inside branches or `c ? load : 0` in kernels: they serialize (keep loads unconditional, select after).
- Speech: 32 input channels per chunk for the codec's kernel 7 (302 ms against 282: 52 KB of shared memory a block); decoding only the last 25
  reference frames as codec context (waveform changes, cosine 0.973).
- Vision: a 4x4 register block (the OpenMP reduction over array elements gave wrong results); a 4x2 blocked linear and a per-pair attention
  buffer on Whisper (no measurable gain; reverted).
- Z-Image DiT linears in the engine's own kernel (2026-11-22): one LDS tile with two blocks per CU (15.8 / 14.9 / 8.8 TFLOPS); three register
  sets two tiles ahead (spills, 8 TFLOPS); the 256 x 256 tile with 16 waves (no gain); 64-byte row pieces (no gain); device-only scratch for
  the BF16 input (+15-20% in the bench, not the engine's step). Pinned host memory against device memory for the operands: +30% in the
  bench, not taken (the zero-copy rule).
- hipBLASLt's algorithm chosen by timing (2026-11-22): the candidates' numerics differ (42% of the bytes between processes); the tuner now
  takes only candidates bit-identical to the first, or the calibrated table.
- The solid rebuild on a 1024 grid (2026-11-26): the vase leaked to a thin shell (close is in cells) and the 26M-face simplification took
  over 10 minutes.
- MiniMax's fast linears in launches of 1152 rows (2026-12-02): a 110 s sampler, against 82 s with the launches capped at 2^38
  multiply-adds (about 2300 rows on the QKV, 3000 on the FF); one launch over all 9216 rows took 64 ms on the QKV, over AGENTS.md's 50 ms.
- MiniMax's prompt expansion with thinking (2026-12-02, the 4B): 60 to 66 s, and the captions were no better than without it (8 to 10 s).
- One-row products for the OCR decode (2026-11-29): a block per output row for the down projection (55 to 76 GB/s: too little work per block);
  the input staged in shared memory with eight rows a block (131 GB/s on the gate shape, against 160 for a wave per row reading the input
  from global memory: no net gain); the split-K workspace in pinned host memory (0.32 ms against 0.20 ms in device memory: device-only now).
- Qwen-Image's T = 1 modulation products through the one-row kernel (2026-11-29): the BF16 edit fell from 54.55 to 54.25 dB. The one-row
  path is separate (`linear_bf16_rows`); `linear_bf16_f32` keeps the other models' numbers.
- The one-row attention split over four key chunks with a join kernel (2026-11-29, the OCR decode): 3 ms faster a token (74 against 77), but
  the greedy transcription changed at character 17 (a near tie in the logits: the rounding order of the softmax's sums moves it). The
  single-block kernel stays. Its arithmetic matches a double-precision reference to about 1e-7 on random data.
- Torch's uint8 bicubic reproduced in float (2026-11-29): one 8-bit level off in 1746 values (float) and 789 (double); the Pillow-exact
  resize is 1578 values off after normalisation. Not chased further.
