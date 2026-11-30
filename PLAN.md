# Project Plan: rocm-hip (Strix Halo, gfx1151)

State as of 2026-11-29. This file holds open work only: the next steps, the open items with what is known about them, the
leads, the decisions that still matter, and the measured dead ends. Finished work is in git (the commit messages carry the
numbers and the checks; this file before the 2026-11-26 pruning is PLAN.md at `7b85ea5`). Design: ARCHITECTURE.md.

How the work runs: each open item is a package with its check. The main session briefs it, reviews the commit, reruns the
check on `main`, commits, pushes, and (AGENTS.md) touches `.build-trigger` when the image needs a build. Timing packages
run alone on the machine.

## ▶ Next

1. **Waiting on the user:** the deployed service check (item 1); the GLM-5.3 CPU measurement in the deployment (item 3). The GLM
   store (item 2) is done: a resume from the store is measured on the CPU pass; the deployment has not run it.
2. **GLM-5.3 on the CPU through the server with a store: done (2026-11-30).** A cold chat of a 1321-token prompt (24 tokens, greedy):
   15 min 11 s, the prefill at 1.5 tok/s, the decode at 1.0 tok/s. Restarted on the same store and sent again: 1280 tokens reused (5
   blocks), 41 prefilled, 50 s in all, the same reply (reasoning and content). Finding: the memory check counts the 171 GB file as held
   and the KV for the context (21 GB at the 1M default, so `--ctx` matters): a warning only; the CPU pass pages the file, so the count
   is wrong for this mode: open.
3. **FLUX.2 klein 4B (text to image; Apache-2.0; 4 steps, no guidance): working on the engine and on the server.** Weights at
   `/data/flux2-klein-4b` (transformer, verified by SHA-256; tokenizer.json, vocab.txt, merges.txt; scheduler config; the VAE and the
   text encoder as links to the ComfyUI files). Stages: the text conditioning (`783a8a9`), the VAE decoder (`901fe9e`, relative 6e-6),
   the transformer (`007ab8e`, the output at the bf16 noise floor), the sampler (`85930e1`: the schedule to 1e-8; one step to RMS 7.6e-3;
   four steps to RMS 5.9e-2, the sampler's sensitivity to a 1e-6 change of the start noise is 8.9e-2). The 1024 x 1024 run (4096 image
   tokens): latents RMS 1.6e-2, image RMS 5.6e-3 (in [-1, 1] units), 37 s for the four steps and the decode; the image is a red LEGO
   minifigure with a HELLO sign. Launches: the attention's query rows in launches of 1024 (the 50 ms rule); the exact convolutions
   already split. The server: `--flux2 DIR` (`91279ab`: the C API `src/flux2_api.cpp` with `tests/flux2_api_verify`, the Perl module
   `ROCm::Inference::Flux2`, `t/78-flux2.t` 8 checks, the route `/v1/images/generations` with `flux2-klein-4b`, four steps and 1024 by
   default). Live run through the server at 1024 x 1024 (`--flux2 /data/flux2-klein-4b`, 37.4 s, the same picture as the engine's); the aicli `generate_image` tool (`aicli.git` `8eed588`: the model is listed by hand, the default stays z-image-turbo);
   The float path for bit-level parity is tabled (see Tabled).
4. **GLM-5.3 divergence: the CPU pass is done (2026-11-30); the GPU pass is not verified.** On the CPU pass a divergent prompt through
   the server (its first 512 tokens shared with a stored chat) reuses 512 tokens, prefills 809 (11 min 45 s), and gives the same reply
   (reasoning and content) as a full run with no store (15 min 42 s). The GPU pass's divergence fix (a prompt that diverges in the same
   process restarts from position 0, since its KDA state is not rewound) has no GPU test here.
5. **Open, not scheduled:** `convert_verify` (item 4: `/data` had 18 GB free after the cleanup of 2026-11-30); `regress-full`
   (item 5); OCR decode speed left at 77 ms a token (the user's decision, 2026-11-30).

## Status in brief

- **Engine:** runs qwen2, qwen3, qwen3moe, qwen35 / qwen35moe, qwen4exp (Qwen3.8-Flash-Next), gemma4, gemma-embedding,
  nemotron_h_moe, llama and glm5-next (GLM-5.3-Flash, experts paged from disk) from zero-copy GGUF mappings on the UMA.
- **Images, audio, 3D on the engine:** sd-turbo; Z-Image-Turbo (1024 x 1024, nine steps in about 24 s of DiT and VAE;
  item 17); Qwen-Image 2.1 (RGBA, 1024 x 1024 at 40 steps in about 127 s; item 16); MiniMax-H3-Image; AudioLDM 2; Qwen3-TTS (speech) and Whisper tiny (transcription); vision towers for chat
  models; TRELLIS.2 image to 3D (textured GLB, the mesh alone, STL for printing, solid or hollow) with BiRefNet for
  background removal. On the engine but not served: Qwen-Image 1 (item 16).
- **OCR on the engine:** Nanonets-OCR2-3B (Qwen2.5-VL, 3B): a picture to its transcription at `POST /v1/ocr` (`--ocr DIR`); 77 ms a
  token (item 20).
- **Surfaces:** the C API (`libinference.so`), the Perl XS module ROCm::Inference (Minijinja templates),
  `rocm-inference-server` (OpenAI-compatible: chat, raw completions, embeddings, audio, images, 3D jobs, `--models-dir`,
  `--parallel`), and `bin/rocm-convert`. The AI harness (`./aicli.git`, its own repository) has tools for each generator.
- **Deployment:** the image is built from this repository (`docker-bake.hcl`) from GitHub `main`; the user's watcher
  restarts the container from each new image; a build starts when `.build-trigger` is touched. Last completed build:
  2026-11-29 (exit 0) from `61cd0fe` (JPEG decoding with libjpeg-turbo, item 20; the version stamp in `build-watch.log`, 23:26).
  Before it: `1d7d0ff` (the OCR server route, `POST /v1/ocr`), 21:17.
- **Tests:** `make regress` (quick tier) passed 47 of 47 on 2026-11-16 (not rerun since); `make regress-full` has not
  been run. The 3D server test `t/72-trellis2.t`: 53 of 53 (2026-11-26). The OCR server test `t/76-ocr.t` (`ROCM_INFERENCE_TEST_OCR`): 20 of 20 (2026-11-29).

## Open items

1. **Deployed service check (on the user's host).** `GET /rocm/v1/models`, one short chat through `/rocm/` (the fixup:
   `conv_id` and `id_slot` added), one short speech request. The 3D route works through nginx and the harness (the user,
   2026-11-26). This session cannot reach the service.

2. **KV snapshots during prompt processing, for the large CPU-only models (GLM first, then DeepSeek).** Done 2026-11-30 for GLM-5.3
   on the CPU pass (`INFERENCE_CPU_ONLY=1`); DeepSeek not started. The store's blocks are 256 tokens, so `--store-snapshot-every 2`
   gives a snapshot every 512 tokens (the server default 4: every 1024; 0 refuses the store for GLM).
   - **What was wrong:** GLM's state was not in the store at all (`qwen_model_state_memory` covers the qwen recurrent state only):
     a resume reused the KV blocks and restored nothing else. Read from the code (not run): the GPU pass would continue with zero
     KDA state and empty rows (silently wrong), and the CPU pass would fail on `pos0 > cpu_hist`. Also read from the code: the GPU
     pass did not rewind its KDA state when a prompt diverged in the same process, so it started from the wrong state.
   - **What it does now:** the KDA state (`.rst`, 152.6 MB per snapshot, eager, written at each grid point and the prompt's end) and
     each block's MLA rows (`.glr`, 9.0 MB per 256-token block, written before the block's `.kvb`). A resume restores every block's
     rows from position 0 and the deepest snapshot's KDA state. The GPU pass refuses a store (`inference_store_open`); a divergent
     prompt on the GPU pass restarts from position 0 (not run on the GPU: no GPU test here).
   - **Measured** (`tests/store_verify`, `GLM-5.3-Flash-FAST.gguf`, 1306-token prompt, CPU pass): the reply matches the uninterrupted
     run in all phases. Phase 2: a new process resumes from 1280 tokens (1 snapshot restored) and gives an identical reply; a prompt
     sharing 3 blocks resumes at 512; writes inside shared blocks leave the files unchanged. Phase 3: with block 1 deleted, 0 tokens
     are reused and the reply is identical. Store: 481 MB (5 `.kvb`, 5 `.glr`, 3 `.rst`). Each run took 6 to 12 minutes, most of it
     the expert pager (171 GB model, 124 GB RAM). Phase 4 (sequences) does not apply: the CPU pass is one sequence.
   - **Disk:** `/data` had 5.4 GB free (2026-11-30). A 10k-token prompt at every 512 tokens: about 20 snapshots (about 2.9 GB) plus
     about 0.35 GB of rows; at the default 4 about 1.5 GB. Set `--store-max` or move the store to a larger disk before a long run.
   - **Not done:** the Perl server with a GLM store (no server test; `t/` has no GLM store test); the GPU pass store.
3. **GLM-5.3 on the CPU in the deployment (user).** Measure tokens per second and `VmLck`, `RssAnon`, `RssFile`, `RssShmem`
   during a real conversation. Last measured: 2.9 tok/s CPU-only. Wait for item 2: a container restart resets the prefill.

4. **`tests/convert_verify.sh` in full.** Blocked on disk: `/data` has 20 GB free (2026-11-26); the run needs several GB.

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

8. **Alpamayo 2 Edge.** Licence confirmed (OpenMDW-1.1 weights, Apache-2.0 code). The modeling code is at
   `NVlabs/alpamayo2-edge`, outside this session's GitHub scope: blocked until the user attaches the repository. The weight
   headers are read (the language model: 28 layers, hidden 2048, 16 query / 8 KV heads of 128, `relu2` MLP, M-RoPE
   `[24, 20, 20]`, vocab 135168; the vision tower: 27 layers, hidden 1152, 16 heads, learned absolute positions; the action
   expert: 28 layers, hidden 512, non-causal attention over the VLM's keys and values).

9. **Concurrency (`--parallel`).**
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
   - Not done: a disk tier for the store; the store on by default in `run.sh`. Later: `--parallel` by default; several
     models generating at once; loads off the request path (a request during a cold load waits minutes); fairness and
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

16. **Qwen-Image 2.1 (served) and its image edit; Qwen-Image 1 (not served).** Both sets of stages run on the device and pass their
    oracles. 2.1 is served: `qwen-image-2.1` on `/v1/images/generations` and `/v1/images/edits` (`--qwen-image DIR`), about 127 s for
    40 steps at 1024 x 1024 on the BF16 file (the int8 file is about eight times slower). The checks: `tests/qwenimage21_pipe_verify`
    (47.28 dB), `tests/qwenimage21_edit_verify` (BF16 54.55 dB, int8 54.75 dB), `t/73-qwenimage21.t` and `t/75-qwenimage21-cancel.t`.
    Open: the decoder's convolutions (1.36 s at 1024: the BF16 patches 0.38 s, the products 0.6 s; an implicit-GEMM convolution would
    save most of the patches); the flash attention's registers (open leads); the ComfyUI workflow's 25 steps with `simple` and CFG 1
    (its own sigmas: not checked). Qwen-Image 1: its server path, and true CFG 4 (it needs a negative prompt).
17. **Z-Image-Turbo: what is open.** Served (`--zimage DIR`, `z-image-turbo` on `/v1/images/generations`, steps 9 by
    default, sizes in multiples of 16 from 64 to 1024, 1024 x 1024 by default). Nine steps at 1024: 24.25 s of DiT and VAE
    (the DiT's linears on hipBLASLt with BF16 outputs, the VAE's convolutions as BF16 hipBLASLt products, the algorithms of
    the 1024 shapes from the calibrated table `src/blt_calib.h`); about 41 s end to end through the Perl module with the
    model's load. Against ComfyUI's own output (seed 42, the noise is torch's CPU randn, `src/torch_randn.h`): PSNR 27.45
    dB. The user's ComfyUI run takes 26 s.
    - The chain's remaining cost: flash attention 0.43 s a step, the attention's FP32 output converted to BF16, the
      modulation; the linear plans are not calibrated (the rule's first candidate is already the fastest class there); the
      table covers 1024 x 1024 only (other sizes take the same-bits rule).
    - The warm end-to-end time in the server is not measured against the 30 s target (the model's load dominates the 41 s).
    - Not checked: the 1024 output against diffusers at nine steps (the reference's VAE decode stalled the desktop's
      graphics ring at 1024: run it only when the desktop is idle).
    - Unexplained: the BF16 chain and the `SD_ROUND_OUT=1` experiment should match and differ by 1.1 dB (likely the
      algorithm the tuner picked, not proved).
    - `sd_gemm_wmma128` faults on the VAE's conv shape (K 1152, cs_m 1, cs_n = HW): not used, not investigated.
    - Not yet: the memory policy for the pipeline (it stays loaded for the server's life).

18. **FLUX.2 dev (image generation), not started.** The weights are on disk (see "ComfyUI"). Needs: the DiT on the engine
    (the FP8 layers stay FP8 in the FP8 operand path), the text encoder, the 32-channel VAE decoder, a stage check against a
    python oracle, and a server route. The oracle needs a diffusers build with Flux.2 (0.35.2 has none) or ComfyUI on CPU.
    Open: the sampler's steps and the LoRA's role.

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

20. **OCR: Nanonets-OCR2-3B (Qwen2.5-VL, 3B) on the engine.** Served at `POST /v1/ocr` (`--ocr DIR`; the image build with it is
    `1d7d0ff`). The engine runs the whole path: the image processor (`src/qwen25vl_preprocess.cpp`), the vision tower
    (`src/qwen25vl_vision.cpp`: 32 windowed blocks, four full-attention ones), the language model (`src/qwen25vl_lm.cpp`: Qwen2 with
    M-RoPE, the K and V cache expanded to the 16 query heads), the C API (`src/qwen25vl_ocr.cpp`: `ocr_*`, with a background job), and
    the Perl binding and server route. The checks against transformers 5.5.1 (`tools/ocr_qwen25vl_oracle.py`; the outputs in
    `/data/ocr-ref/nanonets-doc-lm`): the vision tower 4.9e-6 relative; the M-RoPE positions and the input embeddings exact; the
    prefill's last-row logits 2.0e-6 relative with the same top five; the transcription of the test page (14 lines, 294 tokens, 815
    characters) equal to the oracle's, from the picture (`tests/ocr_picture_verify.cpp`), through the C API (`tests/ocr_api_verify.cpp`)
    and through the server (`t/76-ocr.t`). The processed pixels are within one 8-bit level of the oracle's everywhere: torch's uint8
    bicubic is not PIL's arithmetic, and the engine's resize is PIL's (1578 of 3.4 million values differ, by one level).
    - Decisions: the checkpoint loads as safetensors (2026-11-14); the temporal positions follow transformers 5.5.1 (2026-11-29). An
      older transformers keeps an image's start unscaled: a different model input, not the oracle's.
    - Decode: 77 ms a token; a 294-token page is about 23 s of decode. The parts, measured through the wrapper: the gate and up products
      0.31 ms each (about 170 GB/s), the down projection 0.20 ms (225 GB/s), the LM head 3.3 ms, the attention 0.25 ms a layer; about
      20 launches a layer, each followed by a sync (about 11 us a pair). To reach 40 ms: fuse the residual and bias launches into the
      products, a faster one-row attention (`attn21_row`), fewer syncs per step. Halving the weight bytes needs a quantised weight
      path: a numerics decision.
      Measured since: the chunked attention (rejected, see the dead ends); the GEMVs' bandwidth is about 170 to 220 GB/s on these shapes, and
      the 6.2 GB of BF16 weights a token need about 30 ms at best. So 40 ms needs the weight bytes halved.
    - JPEG input decodes with libjpeg-turbo (2026-11-29; `src/image.cpp`, the library in the image's apt lists), at its defaults as PIL
      uses them: the JPEG pixel rows now differ from the oracle's in 0.24% of values (up to 2 levels, the resize's arithmetic); with
      stb_image it was 7%. A describe prompt ("Describe this image in one or two sentences.") on two showcase photos is close to
      transformers' answer but not identical (the cat's text, the temple's sunset). Every JPEG consumer now uses libjpeg (chat vision,
      the edit, 3D input): not re-checked there.
    - Coverage (2026-11-30; the pictures and oracle outputs in `/data/ocr-ref/coverage`): a portrait page of 78 x 58 patches (382 tokens),
      a wide banner (26 x 92 patches), and a small card (22 x 30) all transcribe equal to the oracle's answers, the pixel rows within one
      8-bit level. A question prompt on the card ("Who is this card for, and what is the phone number?") gives the oracle's answer through
      the C API. The long answer (382 tokens, `max_tokens` 1024) through the server is the oracle's (`t/76-ocr.t`, 22 checks). The
      oracle stops early on the banner's second line: the engine matches that, not the text.
    - Open: a picture is capped at 8192 patches (about 2048 merged tokens; the cache holds 2560 rows, prompt and answer together). EXIF orientation is applied to every picture (decision 2026-11-29); the oracle
      (PIL's convert('RGB')) does not apply it, so a rotated photo's check must hand the oracle the rotated picture.

## Audio, vision and image: what is open per feature

| Feature | Open |
|---|---|
| **Speech output** (`/v1/audio/speech`, Qwen3-TTS 0.6B) | Pieces do not share prosody (decided: kept); a streamed WAV's header is not a finished file; the sampled frames are not torch's (its generator); one request at a time per talker |
| **Speech input** (`/v1/audio/transcriptions`, Whisper tiny) | The cut between windows is a pause, not a timestamp; languages other than English are checked only on the token table (plus one French clip); the GPU path (the host runs it: about 0.4 s for the encoder per window) |
| **Text to audio, AudioLDM 2** | One clip at a time (about 48 s for 5 s at 100 steps); only that setting is checked against diffusers; the T5 tokenizer is the engine's own unigram Viterbi, not SentencePiece |
| **Vision** (`image_url` in chat) | The tower runs on the host in float32 (a GPU path would save at most 0.5 s an image: not started); the 4B is not checked; the store does not share image sequences |
| **sd-turbo** | One image at a time; the seeded noise is not torch's; only the one-step sampler |
| **MiniMax-H3-Image** | Item 7 |
| **Z-Image-Turbo, Qwen-Image, TRELLIS.2** | Items 17, 16, 15 |
| **OCR** (`POST /v1/ocr`, Nanonets-OCR2-3B) | One page verified end to end; decode 77 ms a token (item 20); the pixels within one 8-bit level of torch's |

Not on this host, or not checked: the 4B vision tower; the Whisper GPU path (only whisper-tiny is here); ffmpeg's encoders
on any host other than the image.

## Per-model gaps

Not re-tested for this summary. A blank means no open item is recorded.

- **GLM-5.3-Flash (glm5-next):** no store resume for GLM's state (item 2). CPU-only speed 2.9 tok/s (earlier); the
  deployment is unmeasured (item 3); memory at a long conversation is unmeasured. The MTP block (blk.45) is not bound as a
  draft head (the index is shared, so a verify's rollback must roll it back too). Sparse MLA prefill is about 40% of a long
  prefill and is not on WMMA. Batched sequences are not supported. Its vision track (`glm5_next_vision`) is not started.
  Speed work tabled (user: 4.3-7.6 tok/s is fine).
- **Qwen3.8-Flash-Next (qwen4exp):** item 11. Its `--parallel` and store checks are on the deployment (item 9).
- **Qwen3.5 (0.8B, 4B, 122B):** vision on the host only; the 4B vision not checked.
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
- Raw completions: `prompt` as an array and `logprobs` are not implemented (400, and always null). Do them when a client
  asks. `logprobs` needs the logits out per step (`get_logits` exists).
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
- **FLUX.2 dev** (`diffusion_models/flux2_dev_fp8mixed`: BF16 and FP8 layers with scales and a quantization table; double
  and single blocks, dim 6144; text `text_encoders/mistral_3_small_flux2_bf16`; VAE `vae/flux2-vae`, 32 channels; LoRA
  `Flux_2-Turbo-LoRA`): item 18.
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
- 2026-11-16: requested: KV snapshots during prefill, every 500 tokens, opt-in for the large CPU-only models (item 2).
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
