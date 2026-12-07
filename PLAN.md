# Project Plan: rocm-hip (Strix Halo, gfx1151)

State as of 2026-12-06. This file holds open work only: the next steps, the open items with what is known about them, the leads, the
decisions that still matter, and the measured dead ends. Finished work is in git: the commits name what was checked. The file before
the 2026-12-06 pruning is at `7f7526d`, before the 2026-12-05 pruning at `30c68be`, and before the 2026-12-04 pruning at `a2ff341`. Item numbers are kept from those files, because
code comments cite them. Design: ARCHITECTURE.md.

How the work runs: each open item is a package with its check. The main session briefs it, reviews the commit, reruns the check on
`main`, commits, pushes, and (AGENTS.md) touches `.build-trigger` when the image needs a build. Timing packages run alone on the machine.

## ▶ Next

Refreshed 2026-12-07. Each item names its open part only.

1. **Decisions: none open for the engine.** The vision fallback is Qwen3.5-4B (the user's decision, 2026-12-04; confirmed 2026-12-06: aicli's `vision_label` picks it when it is listed). The user dropped qwen-image-1's speed on 2026-12-06 (its DiT pass takes about 25 s at 1024 against 2.1's 3 s, with similar compute; not profiled).
2. **GLM-5.3: dropped by the user (2026-12-06).** Its open points are under Tabled.
3. **Deployment, waiting on the user:** the deployed service check (Open items 1). The user reports Qwen4-35B-A3B listed and working on their server (2026-12-06).
4. **Open, not scheduled:** `regress-full` (Open items 5); OCR decode speed at 77 ms a token (item 20: the user's decision, 2026-11-30); and the chat stalls while an image runs: 0.1 to 0.2 tok/s during a qwen-image-1 job (2026-12-04, with `linear_f8`'s pieces built). That breaks the rule that the chat stays responsive (AGENTS.md), so it stays open until someone schedules it.
5. **FLUX.2 (item 18): served; all three klein models and dev run as image jobs (2026-12-05). The open part:**
   - The image jobs of z-image-turbo, sd-turbo and minimax-h3-image are in (2026-12-07, below); minimax-h3-image's live check passed.
   - **z-image-turbo as an image job (2026-12-07, 847934f).** `zi_gen_begin/step/done/finish` (src/zimage_pipe.h) run the sampler one
     DiT pass at a time; the one-call `zi_generate_steps` is built on them, so `tests/zimage_job_verify` (in `make all`) compares the
     two by construction (0 of 196608 bytes differ at 256 px, 4 steps). The numbers are checked against the reference by
     `zimage_pipe_verify`; the job test checks the progress guards (an early finish and a step after the last are refused). Through the
     server on a private instance (127.0.0.1:18477, `--zimage`, 256 px, 8 steps, seed 1): the job completes in 9 s in nine rounds, its
     PNG equals the synchronous one (131021 bytes each); a synchronous request during the job answers 503 (as FLUX.2's); a cancel ends
     the job at its next round. The FLUX.2 route, regression run on klein 4B (256 px, 4 steps): the job's PNG equals the synchronous
     one (109864 bytes). `t/68-zimage.t` runs the job API (env-gated, passes against the ComfyUI files).
   - **sd-turbo as an image job (2026-12-07).** `sd_gen_begin/step/done/finish` (src/sd.h) run the one UNet step as its own stages;
     unlike the Z-Image one, `sd_generate` is not rebuilt on them, so `tests/sd_job_verify` compares two separate code paths: 0 of
     196608 bytes differ (256 px, seed 5). Through the server (`--sd`, 512 px, one step, seed 1): the job completes in 3 s; its PNG
     equals the synchronous one (622448 bytes each); the busy answer is 503 as above. `stage_size_check` covers sd's multiples of 8
     (64 to 1024). sd's `Image->generate` is the job's loop now; the XS `_sd_generate_png` is gone.
   - **minimax-h3-image as an image job (2026-12-07).** Its image is made on its own thread (`mm_gen_*`); the server's staged route
     serves it as one stage: `ROCm::Inference::MiniMaxImage::Run` polls the thread, cancels it after 30 minutes and hands its log lines
     to the server each round. The device marker is `%QI21` (aux `minimax`), so the chats wait for it as before (`mm_busy`). The
     synchronous request and `POST /v1/images/jobs` both go through `stage_start/stage_drive/stage_end`; the job route expands the
     prompt as the synchronous route does. The image-job size default for sd-turbo is now 512 x 512 (it was 1024 in the job route only).
     `t/68-minimax-image.t` (env-gated, 256 px) runs the synchronous image, then the same as a job, and checks the two PNGs are equal.
     Live run 2026-12-07 (real weights, `/models/minimax-h3`, `ROCM_INFERENCE_TEST_MINIMAX`): `t/68-minimax-image.t` passes 8 of 8.
     The synchronous 256 px image is a PNG; the same request as a job is queued (202), completes, and its PNG equals the synchronous
     one (the same seed). The whole test took 830 s of wall time: two images and the server's start (the images' times are not split out).
   - **The server's staged route** is generic: `stage_start/stage_drive/stage_end` serve the Z-Image pipeline (`stage_model`: eager, so
     no aux record and no LRU entry) and the FLUX.2 and sd aux records (`aux_get`). The `busy` flag is set on an aux record only when
     one exists, so a Z-Image job cannot create an `%AUX` entry by accident.
   - The klein 9B slowdown: 442 s for 5 steps at 1024 px on the server. Not diagnosed.
   - The HTTP job route for dev and for klein 9B: run on the GPU 2026-12-07, a private server on 127.0.0.1:18477 (256 px, 4 steps,
     seed 1): dev's job completes in 20 s, klein 9B NVFP4 in 18 s, klein 9B BF16 in 30 s, and each job's PNG equals its synchronous
     request's (`flux2_http_test.sh`, scratchpad). A synchronous request during a job answers 503 ("the device is busy with an image of
     MODEL: try again when it is done"). The BF16 job's first step (24.5 s, the block registration) outlasts the client's 10 s poll, so
     two polls got no answer, then the job went on. The server answers between rounds, so a long first step delays polls.
   - Dev's step time: settled 2026-12-07. The full pipeline at 256 px, 50 steps, takes 145.9 s (2.92 s a step with the text stage
     and the decode; the sampler 141.2 s). The older 50-step run's 1305.7 s (26 s a step) predates the matrix-unit linears.
   - The aicli progress bar (aicli `e99f2c3`) is in aicli, its own repository, which its own session owns. It is not in the last
     deploy (2026-12-05 14:19, from before `e99f2c3`).

6. **AudioLDM 2 as an audio job (2026-12-07).** `aud_gen_begin/step/finish` (src/audioldm2_api.h) run the clip by stages: one DDIM
   step (two UNet passes) a call. `audioldm2::Pipeline::generate` is begin, the steps and finish, so `tests/audioldm2_gen_verify`
   (`build/audioldm2_gen_verify`) gets the stages' samples equal to the whole run's, bit for bit (16000 of 16000, 1 s at 8 steps; the
   guards hold). The server's audio jobs are staged runs in the image queue and on the device (`stage_start/drive/end`, kind
   `audioldm2`, `%QI21` marks the device): `POST /v1/audio/jobs` (202), `GET /v1/audio/jobs[/ID[/content]]` (the WAV),
   `DELETE /v1/audio/jobs/ID` (a running one ends at its next round). `POST /v1/audio/generations` is a job the request waits for
   (`Web::Route::defer`), so the loop no longer holds for the whole clip. Live (private server, `--audioldm2 /data/audioldm2`): a 5 s
   clip at 100 steps completes in 39.9 s, one round a step (about 0.37 s); `GET /v1/version` answered in 0.27 s on average, 0.38 s at
   most, while it ran (the old route held the loop for about 48 s); the job's WAV equals the synchronous one's bytes; a cancel ends the
   job within a round. An audio job queued behind a FLUX.2 image starts when the image ends. `t/74-audioldm2-job.t` (env-gated by
   `ROCM_INFERENCE_TEST_AUDIOLDM2`) passes 23 of 23. `tick` now counts a staged run with a device step as work, so the loop does not
   wait its idle second between rounds: this applies to the FLUX.2, Z-Image and sd jobs (a code-level change; their timings are not
   re-measured). MiniMax-H3-Image is left out: its step only polls its thread.
   - **Is audio the last slow generator? Not quite, and the two others are done (2026-12-07).** OCR: `POST /v1/ocr/jobs` (202;
     `GET /v1/ocr/jobs[/ID[/content]]`; `DELETE` cancels a queued job, or a running one after its current token) runs on the model's
     thread (the C job `ocr_start/poll/take`), one at a time with the synchronous `POST /v1/ocr` (kept), and waits for the device as the
     image jobs do. Transcription: `POST /v1/audio/transcriptions` runs on the speech model's thread (`whisper_start/poll/take` in
     `src/whisper.{h,cpp}`; the WAV is decoded there too; `g_error` is per thread), and the answer is deferred, so the loop serves the
     others. Checked against whisper-tiny: `t/66-whisper-job.t` (new) 19 of 19; `t/64-audio.t` 17 of 17 (a `GET /v1/version` sent after a
     transcription answers first; a second transcription waits its turn). Not run here: the live OCR job checks in `t/76-ocr.t` (env-gated:
     no Nanonets checkpoint in this sandbox). `t/76-ocr-jobs.t` (ungated: 503 without the model, 404, the empty list) passes 9 of 9.
     Speech (`/v1/audio/speech`) streams its pieces, so the proxy sees bytes.
   - **aicli takes the audio job route** (in aicli's `main`; not deployed): `generate_audio` posts to `/v1/audio/jobs` and follows the job
     (its state polled, the WAV at `.../content`, through the image job's code with `jobs`, `env` and `accept`); `t/146_generate_audio.t`
     51 of 51; `tools/ui-check/fake-services.py` answers jobs too.

## Finished: Qwen4-35B-A3B (2026-12-07)

The user considers this finished (2026-12-07). The points left open at its bring-up are accepted as they stand, and the record below stays as the reference. It is no longer in ▶ Next.

**Qwen4-35B-A3B (served as `qwen4-35b-a3b`; arch `qwen4exp`, `q4_0_rocmfp4_fast`).** The bring-up is done: the converter (`ROCm::Inference::Convert::Qwen4Moe`), the tokenizer, the chat template, the vision tower, QSA sparse attention, batched decode, and the server's listing. Its suites pass: `t/15-qwen4-chat.t` 32, `t/20-chat.t` 17, `t/60-server.t` 124, `t/63-server-image.t` 24, `t/80-seq.t` 21, `t/81-seq-batch.t` 4, `t/82-long-prompt.t` 18. Accepted as they stand:
   - **Speculative decoding (measured 2026-12-06).** The model's own MTP block is the draft head (`--draft` with the model's file). Every
     run gave plain greedy's tokens (the same output hash: `qwen_demo` prints `Output:` with it; 128 tokens each). Generation tok/s with
     plain greedy, then 1, 2, 3 and adaptive drafts (the acceptance of the proposed drafts; tokens a pass):
     - prose (`ARCHITECTURE.md`'s first 3 kB, 834 tokens): 58.4; 60.7 (82.6%; 1.83), 53.8 (57.8%; 2.16), 44.4 (39.8%; 2.19), 54.5 adaptive.
     - code (`src/qsa.hip`'s first 3 kB, 1,034 tokens): 60.5; 66.2 (95.4%; 1.95), 62.0 (73.5%; 2.47), 51.9 (51.3%; 2.54), 64.3 adaptive.
     - repetitive (the fox text, 2,051 tokens): 62.6; 68.2 at one draft (100%; 2.00), 68.8 at three (78.1%; 3.34).

     A pass with one draft takes about 30 ms against 17 ms for one plain token, and each further draft adds about 9 to 11 ms. So the
     gain is small: 4 to 10% at one draft, and a loss at two or three. The second draft is accepted given the first about 43% of the
     time (prose) and 56% (code). With the floor at two (Qwen3.8's `SPEC_MIN_DRAFTS`), the adaptive rule kept two drafts on nearly
     every pass and lost to one draft on both prompts.
     - 2026-12-07: the adaptive floor is `spec_min_drafts`: one for Qwen4-35B-A3B (40 decoder layers, width 2048), two for other
       qwen4exp models (Flash-Next). With one as the floor, the adaptive rule picks one draft on most passes of the prose prompt
       but two or three on others (the France prompt, and some code passes). Single runs: prose adaptive 57.1 tok/s against 62.0
       at `--drafts 1`; code adaptive 36.1 and 62.7 (the first run was GPU contention: its prefill was also slower) against 67.6
       at one draft. The greedy hashes match in every mode. So one draft a pass is the setting for this model: the server sets it (the host rule
       for the id `qwen4-35b-a3b`, 2026-12-07; a NAME.json `drafts` key overrides it, 0 adaptive or 1 to 3 fixed). Served that way,
       every draft pass proposed one draft (`t/71-model-config.t` 10 of 10; the rejection of `drafts: 4` is tested).
       The deployed server needs an image build for this.
     - The verify pass's cost: sharing the experts' reads across a verify's tokens is bit-identical (`expert_share_verify` 48 of 48; `QMATVEC_EXPERT_SHARED=1` turns it on) but slower, so it is off. Same window, shared against per-entry: arch 1 draft 59.4 against 62.5, 3 drafts 43.0 against 46.1; code 1 draft 64.1 against 67.7, 3 drafts 47.6 against 53.5. The rocmfp4 owner kernel (`matvec_q8_idt_q4_0_rocmfp4_fast`, four tokens' accumulators) takes 241 VGPRs against 154 for the per-entry kernel, so 5 waves a SIMD against 9. Capping it at two entries did not lower the count and failed the verifier (23 of 24 rocmfp4 cases); the cause is not found. The head's own cost is not split out yet.
     - Under the server's default `--parallel 2` the head is off (item 9).
   - **Speed.** Decode 62.7 tok/s at 2k and 62.4 at 8k (128 greedy). A decode token is about 15.9 ms: MoE about 4.2 ms, DeltaNet 3.4, hyper-connections 2.7 (`hc_norm` is 406 launches a token), the LM head 2.3, QSA about 0.66. Measured 2026-12-06: a decode token is 812 dispatches in a 16.2 ms window, of which 14.3 ms is kernel time and 1.9 ms is idle between dispatches (about 2.3 µs a dispatch; a dependent tiny kernel costs the same on `hipMalloc`, coherent host memory and `/dev/shm`). The cold QSA partial is about seven serialized memory round trips on 18 workgroups; a 128-position decode chunk would double the workgroups, but it changes `qsa_nch` and the partial buffers. Prefill's QSA looks bound by the selected rows' reads (an estimate: 8.6 GB of K and V per 2048 rows at about 250 GB/s); rows that select the same positions could share a read. 2026-12-06: `qsa_score` (the indexer's block scores, quadratic in the prompt) read its key rows as scalar halves and its queries from global memory; now it reads 16-byte vectors and stages the queries in LDS, with the same dot-product order (bit-identical: the 8K, 32K, arch and code outputs keep their hashes). At 32K it drops from 2,527 to 496 ms of kernel time (the 32K prefill from 0.80 to 0.70 ms a token); at 8K from 57 to 25 ms. The rest of the 32K prefill (kernel time 22.1 s): expert matmuls 3.3 s, `qsa_attn_part` 3.2 s, `hc_norm` 2.6 s, DeltaNet rule 1.5 s, `hc_mix` 1.1 s.
  Investigated 2026-12-06:
  - `qsa_attn_part` (0.72 s at 8K, 3.2 s at 32K) is arithmetic-bound, not memory-bound. Timing-only experiments at 8K, each removed afterwards: no query loads saves 44 ms; no value multiply-adds saves 206 ms; no score multiply-adds (with their shuffles) saves 261 ms. What remains is about 130 ms of fixed work (softmax, barriers, partial writes) and about 77 ms of real K and V traffic. Making each group of 8 rows read one shared selection (about 8x less unique data) saved only 12%. Every chunk runs its full multiply-add work, including slots past a row's count, so chunks past the count are wasted (about 10% at 8K). Built: a chunk past its row's count returns at once with the empty partial it would have written (bit-identical; the 8K and 32K hashes hold). Its traces, 663 ms at 8K and 3,190 ms at 32K, are within the run-to-run noise of about 8%, so there is no measured gain. Open: move the two products onto the matrix units (fp16 operands change the rounding; split precision keeps fp32-level error). The earlier reading that this kernel is limited by memory requests was wrong, so multi-row sharing would not help it. Chunk-major launch order cut DRAM fetch by 14% with no change in time.
  - `hc_norm` and `hc_mix` move 186 KB per token-call: `hc_norm` reads 40 KB and writes 72 KB, of which 32 KB is the normed float streams (`y`), and `hc_mix` reads 64 KB and writes 10 KB. Both run at DRAM speed (about 130 GB/s and 185 GB/s). `hc_mix` reads `y` as floats, so `y` cannot be dropped, but a fused `hc_norm` + `hc_mix` per token would remove its write and read: 34% of the bytes, with the same arithmetic.
  - Decode dispatches (2026-12-06, a 129-token trace): hyper-connections 324 (`hc_norm` 82, `hc_mix` 81, the up and down matvecs 161), MoE 240 (`matvec_f32` router, `moe_router`, expert gate|up, `swiglu`, expert down, `moe_combine`: 40 each), DeltaNet 150 (qkv|z|beta|alpha, `deltanet_pre`, `deltanet_rule`, `deltanet_norm`, ssm_out), attention and QSA about 100. The ROCmFP4 matvecs run at 171 GB/s in `matvec_bench` (cold), the Q8_0 LM head at 231, the f32 router at 155. Tried and dropped: 16-byte loads for the quads (no change); the input staged in LDS for the plain matvecs (ROCmFP4 171 to 165 GB/s); the decode arithmetic removed (+3%, so not ALU-bound). Kept: four loads in flight for Q8_0 rows of four or more pairs a lane (the hyper-connection down, K = 8192: 13.8 to 13.0 µs a call; the hashes hold). Fusions, not built. The upper bound of each is the trace's kernel time plus its idle gap, with the consumer's added cost counted as zero (so the real gain is lower): `swiglu` and `moe_combine` (80 dispatches, 0.40 ms, 2.5% of a token together; the next `hc_norm` would read nine slots of 2,048 floats a workgroup, and the expert down would quantize its own input); `deltanet_norm` into `deltanet_rule` (30 dispatches, 0.16 ms, 1.0%; the rule would then run 32 workgroups, not 256); `hc_norm` into the hyper-connection down matvec (82 dispatches, 0.63 ms, 3.9%; each down workgroup would recompute the row's norm); `hc_mix` into the up matvec (81 dispatches, 0.41 ms, 2.6%; the up matvec's rows are split across workgroups by stream, so the mix needs a different row layout).
  - Measured ceilings (2026-12-06, a scratch benchmark not kept in the repository): streaming read 242.9 GB/s (256 spec-derived),
    FP32 FMA 18.6 TFLOP/s (29.7 spec-derived), fp16 WMMA 50.8 TFLOP/s (59.4 spec-derived). Decode moves 2.3 GB a token at about 61
    tok/s (140 GB/s, 58% of streaming); prefill attention runs at about 1.9 TFLOP/s; the prefill matmuls at roughly 17% of the WMMA rate (a rough count of the dense and expert matmuls).
   - **Numerics against the fork's oracle (the local `llama.cpp/`, git-ignored; `tests/qwen4exp_verify`).** Short prompts agree to the fork's rounding floor. Longer prompts drift, and the drift starts at a layer-2 router tie that a one-ulp change to the fork's embedding reproduces: the engine's hc gate sits at the int8 rounding floor. At 2,314 tokens the residual passes the verifier's bar (0.250 against the lowest of the fork's own perturbation floors, 0.243) and the logits miss it by 0.0007 (0.965422 against 0.966156; the minimum over the floors, as the user approved). The per-layer check there fails with `qwen_model_run_layers: bad arguments` (the known limit). QSA selection above 2,051 tokens agrees with the fork on 98.8% of each row's positions; the fork's own one-ulp perturbation gives 98.8%. The 9,103-token needle prompt still answers " 7419.".
   - **Not checked numerically:** the MoE gating (the fork uses softmax; the config does not say), the DeltaNet sigmoid gate, and the layer-2 PLE table (the dry run's sizes match). There is no PyTorch reference: transformers 5.5.1 has no qwen4 model and `config.json` has no `auto_map`, so the fork's graph is the oracle.
   - The MTP draft head stays dense attention (not QSA).

## Status in brief

- **Engine:** runs qwen2, qwen3, qwen3moe, qwen35 / qwen35moe, qwen4exp (Qwen3.8-Flash-Next and Qwen4-35B-A3B, served 2026-12-06 with QSA sparse attention and an MTP draft head), gemma4, gemma-embedding, nemotron_h_moe,
  llama and glm5-next (GLM-5.3-Flash, experts paged from disk; on the CPU pass with a block store) from zero-copy GGUF mappings on the UMA.
- **Images, audio, 3D on the engine:** sd-turbo; Z-Image-Turbo (item 17); Qwen-Image 2.1 (item 16); Qwen-Image 1 (`qwen-image-1`,
  item 16); FLUX.2 klein 4B (`flux2-klein-4b`), klein 9B (`flux2-klein-9b-nvfp4`, `flux2-klein-9b`) and dev (`flux2-dev`), item 18;
  MiniMax-H3-Image (item 7); AudioLDM 2; Qwen3-TTS (speech) and Whisper tiny (transcription); vision towers for chat models; TRELLIS.2
  image to 3D (item 15) with BiRefNet for background removal.
- **OCR on the engine:** Nanonets-OCR2-3B (Qwen2.5-VL, 3B) at `POST /v1/ocr` (`--ocr DIR`); 77 ms a token (item 20).
- **Image jobs (`/v1/images/jobs`):** FLUX.2 (klein 4B, klein 9B, dev) by stage (item 18), and Qwen-Image 1 and 2.1. z-image-turbo,
  sd-turbo and minimax-h3-image are jobs too (2026-12-07; the MiniMax live check passed, ▶ Next 5).
- **Surfaces:** the C API (`libinference.so`), the Perl XS module ROCm::Inference (Minijinja templates), `rocm-inference-server`
  (OpenAI-compatible: chat, raw completions, embeddings, audio, images, 3D jobs; `--models-dir`, `--parallel`), and `bin/rocm-convert`.
  The AI harness (`./aicli.git`, its own repository) has a tool for each generator: `generate_image` takes a `model` argument, and the
  FLUX.2 names are listed in its description by hand (`3b86155`). `run.sh` passes the host's time zone to the container (`TZ`).
- **Deployment:** the image is built from this repository (`docker-bake.hcl`) from GitHub `main`; the user's watcher restarts the
  container from each new image; a build starts when `.build-trigger` is touched. Last completed build: 2026-12-06 20:52 (exit 0), from
  `7f7526d` (QSA's radix select and DPP reductions, the Q8_0 up fusion). Older builds: `build-watch.log`.
- **Tests:** `make regress` (quick tier) passed 47 of 47 on 2026-11-16 (not rerun since); `make regress-full` has not been run.
  The 2026-12-06 checks: the Qwen4-35B suites (Finished: Qwen4-35B-A3B), and `qsa_select_verify`, `qsa_partial_verify` and `hc_up_fused_verify` pass.
  `tests/convert_verify.sh` passed 2026-12-03 (27 comparisons, exit 0). The 3D server test `t/72-trellis2.t`: 53 of 53 (2026-11-26). The
  OCR server test `t/76-ocr.t` (`ROCM_INFERENCE_TEST_OCR`): 20 of 20 (2026-11-29). The FLUX.2 server test `t/78-flux2.t`: 8 checks
  (2026-11-30). The FLUX.2 stage checks on 2026-12-05: `flux2_mistral_verify`, `flux2_generate_verify`, `flux2_dit_verify`,
  `flux2_vae_verify`, `linear_f8_verify` ALL PASS. GLM's store on the CPU pass: `tests/store_verify` phases 1 to 3 (2026-11-30) and the server.

## Open items

1. **Deployed service check (on the user's host).** `GET /rocm/v1/models`, one short chat through `/rocm/` (the fixup: `conv_id` and
   `id_slot` added), one short speech request. The 3D route works through nginx and the harness (the user, 2026-11-26). This session
   cannot reach the service.

2. **Retired 2026-12-06 (the user dropped GLM-5.3's CPU work):** the KV snapshots during prompt processing for the large CPU-only models
   (done for GLM on the CPU pass: `5071860`, `e227e8a`, `bf8f737`; measured 2026-11-30 through the server: a 1321-token prompt cold in
   15 min 11 s, and 50 s with 1280 tokens reused from the store, the same reply), and the GLM CPU measurement in the deployment. Their
   open points are under Tabled.

3. **Retired 2026-12-06:** the GLM-5.3 CPU measurement (item 2).

4. **Retired 2026-12-04:** `tests/convert_verify.sh` passes in full (`4779d8a`). Nothing open.

5. **The full regression tier (`make regress-full`).** It has perplexity rows for models not run here (Flash, the 122B and 120B files)
   that need `tests/regress.sh --update` on those rows.

6. **ComfyUI backend: the component API and the node package.** On hold until the engine supports the models; see "ComfyUI".

7. **MiniMax-H3-Image.** Served as `minimax-h3-image`. The exact path is the default (the user's decision, 2026-12-03). The fast
   linears (`--minimax-fast`, a request's `"fast": true`) differ from the exact image. The 2026-12-04 pair (1024 x 1024, seed 42, the
   default prompt): PSNR 26.09 dB, largest difference 248 levels; the fox matches and the background differs (the user: "pretty good").
   Speed, earlier and warm at 1024 x 1024: sampler 159 s exact, 82 s fast; the synchronous image 218 s and 143 s. Open:
   - Fidelity against the released pipeline: the timestep convention (t = 1 - sigma) and the PDD heads' role. The engine's arithmetic is
     checked (the reference chain matches); whether the released model is reproduced is not. In the 2026-12-04 pair, 95.8% of pixels
     differ, and the mean difference is largest in the upper-left and left-middle tiles (20 to 56 levels). Not measured: the denoising
     step where the two start to differ (it needs per-step latents). `build/mm_pipe_verify` with `MM_FAST` 0 or 1 renders one.
   - FP8 as a weight type: not measured (the engine has no FP8 weight type to write; it needs an encoder and its operand path).
   - DiT drift from block 30 (the engine's error grows against the fp32 chain). Not chased.
   - Prompt expansion (the card's step): `serve.sh` passes `--expander Qwen3.5-4B-ROCMFP4` (thinking off by default:
     `--expander-thinking` 0), with `--expander-prompts /models/expander-prompts` when the release's `task_prompt.txt` is in
     `MODELS_DIR/expander-prompts`; `EXPANDER=` turns it off. aicli's `expand` argument (true, false or empty) names the caption in its
     result. Not tested with a model yet. Open: the 27B expander (the closer match: a Qwen3.8-27B fine-tune), which the 4B probe did not
     run. The PE model itself is NVFP4 safetensors (18 GB) that `rocm-convert` does not read; only needed if the PE is wanted.
   - The 504s of 2026-12-02 (chat requests while an image runs): nginx's `proxy_send_timeout` fired, because the single server takes no
     connection during a synchronous MiniMax image (195 s at 2048 x 2048). The quick fix is done: 300 s in `nginx.conf` (`ba378eb`).
     The fix is in the server (2026-12-07, ▶ Next 5; its live check passed): the image on its own thread (`mm_gen_*` in
     `minimax_pipe.cpp`, as qwen's `qi21_*`), the request held as the staged jobs' (the status at once, the body when made, cancelled
     when the client leaves), and the text generations wait (`Web::Route::defer`) until it is done. To check on the GPU: the thread's PNG equals the synchronous one
     for the same seed, chat and the image's log lines flow meanwhile, and a client that leaves stops the image before its next step.
     The first 504 (2026-12-02, 10:13Z) is still unexplained: `nginx.conf`'s `/rocm/` had `proxy_read_timeout 900s` (3600 s since
     `af31e32`, 2026-12-04); the `sum=` suffix is aicli's (ai.pm).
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
    - **Qwen4-35B-A3B: served (2026-12-06); finished 2026-12-07 (Finished: Qwen4-35B-A3B above).** The card (`Qwen/Qwen4-35B-A3B`, Apache-2.0; read 2026-12-04): 40
      layers, hidden 2048; 30 Gated DeltaNet and 10 full-attention layers (QSA at layers 3, 7, ..., 39, budget 2048 tokens); 256 experts
      with 8 routed and 1 shared; hyper-connections (4 streams); one MTP layer; a vision encoder; a 10M-row n-gram embedding at layer 2
      (the engine's PLE). The card says 35B total and 3B active; the Hub shows 57B parameters. The card names no GGUF in its repo.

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
    int8 file is about eight times slower). Its jobs (`/v1/images/jobs`) and chunked synchronous answers are in git (2026-12-01). Checks:
    `tests/qwenimage21_pipe_verify`, `tests/qwenimage21_edit_verify`, `t/73-qwenimage21.t`, `t/75-qwenimage21-cancel.t`.
    - Open: the decoder's convolutions (1.36 s at 1024: the BF16 patches 0.38 s, the products 0.6 s; an implicit-GEMM convolution would
      save most of the patches); the flash attention's registers (see the leads below); the ComfyUI workflow's 25 steps with `simple` and
      CFG 1 (its own sigmas: not checked).
    - Open, server: a 2.1 edit job and a 2.1 cancel are not tested (`t/77` and `t/73` cover a generation, its content (JSON and PNG), the
      list, the refusals for both models, and a cancel for qwen-image-1). The jobs are in memory (a restart drops them); a limit on the
      wait of a queued job. A chat completion during a 40-step image took 54 s (against 0.1 s without one): the image takes the device,
      not a queue.
    - Qwen-Image 1 (served as `qwen-image-1`, `--models-dir/qwen-image-1`: the four ComfyUI files as symlinks): an RGB PNG, sizes
      multiples of 16 from 256 to 2048, 20 steps by default, `cfg` 4 (true CFG; cfg 1 takes one pass) and `negative_prompt` (" " by
      default). The layers: `src/qwenimage1_pipe.h` (`qi1_*`, the background job as 2.1's) and `ROCm::Inference::QwenImage1`. Checks:
      `t/77-qwenimage1.t` (44 checks, with the jobs; `ROCM_INFERENCE_TEST_QWENIMAGE1=/models`) and `tests/qwenimage_e2e_verify` (the
      256 x 256 image with true CFG 4 and 8 steps: 32.9 dB PSNR against diffusers' FP32 pipeline, `tools/qwenimage_e2e_ref.py`; the
      pass mark 30 dB; the large differences along the red square's edge). Measured: about 11 s a step at 512 x 512 and 51 s a step at
      1024 x 1024 (417 s end to end at 8 steps; a clean rounded red square on blue, with a dark halo along its edge, not checked against a
      reference at 1024). The text encoder takes 1024 tokens now (`kTextMaxTokens`); a longer prompt fails with the length named (it
      failed in 2 s with "the image failed" before, for prompts of about 25 words or more). The synchronous route still answers 200 and
      sends a failure as the body, since its status goes out first. Open: the C API's job code repeats `qwenimage21_pipe.cpp`'s (a shared
      helper would remove the copy); the VAE's middle attention (head width 384) takes the GEMM path, chunked by rows, at 1024 (its time
      per launch is not measured).
    - Through aicli: `generate_image` with `qwen-image-1` is a job of this service. A picture took about 17 minutes or more; the user found
      it weak and slow and left it as it is.

17. **Z-Image-Turbo: what is open.** Served (`--zimage DIR`, `z-image-turbo` on `/v1/images/generations`; nine steps by default; sizes in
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
    - Not yet: the memory policy for the pipeline (it stays loaded for the server's life); the image job (item 6).

18. **FLUX.2 klein 4B, klein 9B and dev (served; jobs).**
    - **Served.** Klein 4B (`flux2-klein-4b`, four steps, no guidance, 1024 x 1024 by default). Klein 9B: NVFP4 (`flux2-klein-9b-nvfp4`,
      from `/models/FLUX.2-klein-9b-nvfp4/`) and BF16 (`flux2-klein-9b`, from `/models/FLUX.2-klein-9b/`, run windowed by the server). The
      9B pair's text encoder is Qwen3-8B (`/models/Qwen3-8B`); the VAE is ComfyUI's, under `--zimage`. Dev (`flux2-dev`): FP8 transformer
      (`diffusion_models/flux2_dev_fp8mixed.safetensors`), the Mistral-Small-3.1 text encoder on the engine (`flux2::dev_mistral_stack`),
      guidance 4 and 50 steps by default. All are aux records found in `--models-dir` (the 9B pair also needs `Qwen3-8B/`), loaded by their
      first request, and unloaded (LRU, `make_room`) when another model needs the room. The flags (`--flux2 DIR`, `--flux2-9b-nvfp4 FILE`,
      `--flux2-9b FILE`, `--flux2-dev FILE`, `--flux2-dev-text FILE`, `--flux2-dev-tokenizer FILE`, `--flux2-vae FILE`) give the same models
      at other paths. Dev's tokenizer and prompt are checked (`tests/tokenizer_hf_verify`, `tests/flux2_prompt_verify`). The memory policy
      counts dev as 71.4 GB.
    - **Image jobs (2026-12-05; `30c68be`, `6fe8fd7`).** All four names run as image jobs by stage: the text stage (5% of a run), one
      sampler step a round (90%), the decode (5%). The server answers between rounds, with no callback. The C API: `f2_job_*` in
      `src/flux2_api.h` (klein) and `f2dev_job_*` in `src/flux2_dev_api.h` (dev); the Perl class `ROCm::Inference::Flux2::Job`. A
      synchronous request for a FLUX.2 model is a job of its own, and is refused while the device is busy. The per-step line on stderr
      is a log, separate from the progress.
    - **Checked on the GPU (2026-12-05).** Through the server, klein 4B at 256 px, four steps: the job's PNG equals the synchronous one; the
      progress runs 5, 27.5, 50, 72.5, 95, 100; a cancel ends the job at its next round. Directly (Perl, not in the repository), at 256 px:
      dev (two steps, guidance 4), klein 9B NVFP4 (four steps) and klein 9B BF16 (four steps, windowed): the job's PNG equals `generate`'s
      byte for byte in all three. Step times: dev about 2.7 s, NVFP4 about 2.4 s, BF16 about 1 to 1.5 s after a first step of 14 s (the
      block registration). The 2-step dev image is a blurred red blob on grey and white, as expected at 2 steps; it checks the pipeline,
      not the quality.
    - **Open.**
      - The HTTP job route for dev and for klein 9B: run 2026-12-07 (▶ Next 5): each job's PNG equals its synchronous request's.
      - The klein 9B slowdown: 442 s for 5 steps at 1024 px on the server. Not reproduced directly (2026-12-07, warm page cache,
        5 steps, no other job): NVFP4 143 s (28.7 s a step, decode 4.2 s); BF16 windowed 84 s (first step 28.7 s for the block
        registration, then 13.8 s a step; decode 4.3 s). So the server's time was either a cold read of the 5.7 or 18 GB transformer
        and the 16 GB text encoder, or GPU load from another job. Next: the server log for that request (its `load` and `job` lines).
        NVFP4 was about twice BF16's step time because its linears were a scalar FP32 tile (`qi_linear_fp4`: each weight decoded
        once per 64 tokens, no matrix units). 2026-12-07: `qi_linear_fp4_wmma` runs them on the matrix units, the same 128 x 128
        tile as the FP8 linear, with the activations split into two BF16 parts (`fp4_split_bf16`; the weights are exact in BF16).
        Now 13.4 s a step at 1024 px (67 s for five steps, decode 4.1 s), the same as BF16's 13.8 s; the user's regular image
        (commit 2b54777) gives 65 s for five steps. `linear_fp4_mx` is the DiT's
        path (`linear_fp4` stays the scalar reference). Checks: `flux2_nvfp4_verify` RMS 1.3e-5 and 5.5e-5 against the 1e-4
        bar (the second is the wider layer, in 16384: about half the bar); the first layer at 4608 tokens 459 ms scalar, 172 ms
        matrix units. `flux2_dit_verify` (klein 9B, full depth) passes every stage on both paths; its final velocity RMS is 9.2e-3
        on the matrix units against 7.9e-3 scalar (the oracle's float32 inputs for these layers; the split is not exact).
        The server's log (`purhie.log`, 2026-12-07, 4 steps at 1024 px): NVFP4 57.5 s sampled (14.0 to 15.0 s a step), decode 3.9 s,
        done in 61.5 s; BF16 59.3 s sampled (12.4 to 16.8 s a step), decode 2.8 s, done in 62.6 s. The two are at parity. The log has no
        442 s job.
        Tried and dropped (2026-12-07): the 256-token tile for the narrow inputs (512 threads, two BF16 parts, a 32-input k tile so the
        LDS fits in 50 KB). Per linear it is faster in `flux2_nvfp4_verify` (the first layer at 4608 tokens 131 to 140 ms against 170),
        but in the full klein step it is slower: 15.1 to 15.5 s a step against 13.3 to 13.6 s on the 128-token tile (alternating A/B,
        two runs each). Reverted; the patch was kept only in the scratchpad. The cause is not measured (the 32-wide k tile doubles
        the syncs, and the 512-thread block is less resident).
      - Dev's step time, settled 2026-12-07 (the user had restarted the server, so the GPU's memory was free): `flux2_dev_run` at
        256 px, 50 steps, seed 0, takes 145.9 s in total (the text stage and decode included; the sampler 141.2 s, 2.92 s a step
        overall). The 2026-12-05 01:02 run's 1305.7 s (26 s a step) predates the FP8 matrix-unit linears (cdde1c0, 08:49) and the BF16
        flash attention (c4876a4, 09:57), which is the cause. The run's image is a red fox in snow. The same day, the registrations
        failed while the server held the GPU's memory: amdgpu's "SVM mapping failed, exceeds resident system memory limit" (dmesg).
      - Dev at its 50-step default through the server: not run (about 23 minutes at 256 px at the old speed; now faster). At 1024 px a
        DiT step is about 19.5 s (`dev_time`, 2026-12-05), and the VAE decode 2.6 s.
      - Dev's scheduler config is gated (klein's is assumed); its LoRA (`Flux_2-Turbo-LoRA`) is not used, and its role is not checked.
      - FLUX.2's own tokenizer folder is gated, so two things are not settled: (a) the pre-tokenizer regex (the file's is the one Mistral's
        Hub discussion #84 calls wrong; `tekken.json`'s fixes it, and BFL's reference loads the public repo without the fix, which is what
        this file gives; they differ on 29 of 331 stress prompts and on none of the 12 FLUX prompts); (b) the chat template (the FLUX.2
        folder's `chat_template.jinja` is 2.67 kB, the public Mistral one 14.8 kB; the rendering is not checked against the FLUX.2 folder).
      - Klein's float path for bit-level parity with diffusers is tabled (see Tabled).
      - The klein 9B's stage bar for the BF16 file must be the measured floor, not 1e-2: the engine's image attention at the first double
        block is 6.3e-4 from float64 (the float32 oracle 4.6e-5). The 9B's tokenizer folder is not local (the oracle used Qwen3-8B's own).
      - The default memory margin with a chat model loaded beside the three klein models: not measured (`--models-margin 90` was).
    - **Not yet as jobs:** none; minimax-h3-image joined on 2026-12-07 (▶ Next 5). The aicli progress bar is in aicli (`e99f2c3`).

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
| **Speech input, large-v3-turbo** (not started: [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)) | Only Whisper tiny is served today. Open: converting the large-v3-turbo weights (not checked yet), checking its encoder and decoder against the reference, and its speed (not measured) |
| **Speech recognition, VibeVoice-ASR** (not started: [microsoft/VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR)) | No VibeVoice path in the engine yet. Open: its weights' format and conversion (not checked), its architecture against a reference, and its speed (not measured) |
| **Speech model, s2-pro** (not started: [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro)) | No path in the engine yet. Open: its weights' format and conversion (not checked), its architecture against a reference, and its speed (not measured) |
| **Text to audio, AudioLDM 2** | An audio job since 2026-12-07 (▶ Next 6); one clip on the device at a time (39.9 s for 5 s at 100 steps); only that setting is checked against diffusers; the T5 tokenizer is the engine's own unigram Viterbi, not SentencePiece |
| **Vision** (`image_url` in chat) | The tower runs on the GPU (`vision_encode_device`, `src/vision_gpu.cpp`); the host reference is kept for checks (`build/vision_gpu_verify`). Attention is the tensor-core kernel `attn_wmma_d64` (relative error 1e-3 on the output; threshold 2e-3). Warm: 4096 patches 1.2 s; 47524 patches (a 12 MP photo at native size) 81 s, 70 s of it attention; the linears are FP32 (about 1.3 TFLOPS). The 4B is checked only against the host reference, not transformers; the store does not share image sequences. On the deployed service (2026-12-01) no served model lists `vision`, and the data-URL form and a vision answer are not checked there |
| **sd-turbo** | One image at a time; the seeded noise is not torch's; only the one-step sampler |
| **MiniMax-H3-Image** | Item 7 |
| **Z-Image-Turbo, Qwen-Image, TRELLIS.2** | Items 17, 16, 15 |
| **OCR** (`POST /v1/ocr`, Nanonets-OCR2-3B) | Decode 77 ms a token (item 20); the pixels within one 8-bit level of torch's; a cap of 8192 patches |
| **FLUX.2 klein 4B and 9B, dev** (`/v1/images/generations`, `/v1/images/jobs`) | Served and on the jobs path; the open part is item 18 and item 6 |

Not on this host, or not checked: the 4B vision tower; the Whisper GPU path (only whisper-tiny is here); ffmpeg's encoders on any host
other than the image.

## Per-model gaps

Not re-tested for this summary. A blank means no open item is recorded.

- **GLM-5.3-Flash (glm5-next):** the CPU pass has a block store, measured through the server on 2026-11-30 (cold 15 min; a resume of 50 s with
  1280 tokens reused, the same replies); the memory check's warning is open. Prefill 1.5 tok/s and decode 1.0 to 1.2 tok/s at 1.3k tokens
  on 2026-11-30; The GPU pass has no store. The store and the CPU measurement were dropped on 2026-12-06 (Tabled). The MTP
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
- **FLUX.2 klein 4B, klein 9B, dev:** item 18. **Nanonets-OCR2-3B (ocr):** item 20.

## Open leads (speed and quality; not scheduled)

Speed:
- Long-context prefill attention runs at about 25% of the FP16 WMMA peak. The attention kernel alone (`build/attn_bench`, 1024 tokens at
  position 31,744): D 256 at 17 TFLOPS, D 128 at 12, D 64 at 13. The lever left is registers (D 256 runs 4 waves per SIMD at 256 VGPRs).
  Share of a 32k prefill in attention: Qwen3-0.6B 84%, Gemma-4-26B 67%, Llama-3.2-1B 63%, Qwen3.6-35B 35%, Qwen3.5-4B 28%,
  Nemotron-Nano 25%, Qwen3.8-27B 20%.
- MTP verify: read the experts shared by the verified tokens once (about 19% of a 2-token pass's expert bytes). Tried 2026-12-06: the
  shared reads are bit-identical but slower (Finished: Qwen4-35B-A3B), so they are off. Draft cost 2.7 ms, mostly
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
  next-tile prefetch is in (bit-identical). FLUX.2 uses the same kind of kernel (`sd_flash_attn`, 38 ms a call at 4608 tokens, about 14
  TFLOPS): the spills and the score tile's registers are the same lever (see Tried for what did not help).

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

`/comfyui` holds the user's model library (safetensors). What the engine has of it, and what is open:

- **Z-Image-Turbo** (`diffusion_models/z_image_turbo_bf16`, `text_encoders/qwen_3_4b`, `vae/ae`): served (item 17). References: diffusers
  0.43.0 in `/data/zimage-lib2` (`PYTHONPATH=/data/zimage-lib2` with the system python; torch 2.9.1 ROCm, transformers 5.5.1);
  `/data/zimage-ref` (`ref_gen.py`, the stage dumps, `z1024/`, the Qwen3-4B config and tokenizer). The ComfyUI reference image for 1024 /
  seed 42 (`comfy/zimage_mve_00001_.png`) was lost in the git clean (item 15); its noise is `torch.Generator('cpu').manual_seed(42)`,
  `torch.randn(1, 16, 128, 128)[0]` (`ZI_NOISE=<file>` for `zimage_1024_verify`).
- **Qwen-Image 1** (`diffusion_models/qwen_image_fp8_e4m3fn`, MMDiT, 60 blocks, dim 3072, plain E4M3 without scales; the edit variant
  `qwen_image_edit_2509_fp8`; text `text_encoders/qwen_2.5_vl_7b_fp8_scaled`; VAE `vae/qwen_image_vae`; Lightning LoRAs): served (item 16).
  Facts for the server path: true CFG 4 by default (two DiT passes); the sigmas linspace(1, 1/n, n) with the exponential dynamic shift
  (base 256 -> 0.5, max 8192 -> 0.9, shift_terminal 0.02); RoPE axes (16, 56, 56), theta 10000, scale_rope on (the text positions start at
  max(h/2, w/2)); the timestep is t/1000 with a 1000x sinusoid. `ref_pipeline.py` differs from the stage checks by 6 to 15% over 8 steps:
  it is not the reference for the engine. The end-to-end check (item 16) uses `tools/qwenimage_e2e_ref.py` in FP32, with the math SDPA
  backend (the flash and memory-efficient kernels fail here).
- **Qwen-Image 2.1** (ComfyUI int8 ConvRot files): the DiT (32 blocks), the Qwen3-VL 8B text encoder and the residual VAE (64 latent
  channels) on the device match their FP32 oracles (`/data/zimage-ref/qwenimage2`, `/data/zimage-ref/qwen3vl`). Open: item 16.
- **FLUX.2** (`diffusion_models/flux2_dev_fp8mixed`, `text_encoders/mistral_3_small_flux2_bf16`, `vae/flux2-vae`, LoRA
  `Flux_2-Turbo-LoRA`, and the klein files): item 18.
- **SD1.5 family:** `checkpoints/DreamShaper_8_pruned`, `vae/vae-ft-mse-840000-ema-pruned`, `diffusion_models/lotus-depth-d-v1-1` (depth
  output), `loras/nlc_pink`. The engine's sd is SD2.x: a config-driven UNet and an LDM key converter are needed. Not planned.
- **Utility models:** BiRefNet and DINOv3 are on the engine (item 15). MoGe-2 (`geometry_estimation/moge_2_vitl_normal`) and Pixal3D
  (`diffusion_models`) are not planned.
- **Qwen-Image InstantX ControlNet Union** (`controlnet/Qwen-Image-InstantX-ControlNet-Union`, BF16, 181 tensors): a ControlNet for
  Qwen-Image 1 (dim 3072: five `controlnet_blocks`, `controlnet_x_embedder`, and five transformer blocks). The engine has no ControlNet code.
  It applies only to Qwen-Image 1 (served, item 16), so it is not started.
- **full_encoder_small_decoder** (`vae/full_encoder_small_decoder`, F32, 251 tensors): its encoder has the same shapes as `vae/flux2-vae`,
  and its decoder is narrower (`decoder.conv_in` 384 channels against 512). It is probably a faster decoder for FLUX.2 latents; that is not
  checked against `flux2-vae`'s output. The engine does not use it.
- **Not read by the engine, no code or test names them:** `qwen_image_edit_2509_fp8_e4m3fn` (the Qwen-Image 1 edit; the edit is 2.1's),
  the Lightning LoRAs for Qwen-Image 4 and 8 steps and the Qwen-Image edit Lightning LoRA, `Flux_2-Turbo-LoRA`,
  `trellis_2_int8_convrot` with the two TRELLIS VAEs `trellis_2_shape_vae_bf16` and `trellis_2_texture_vae_bf16`, the Pixal3D pair,
  `moge_2_vitl_normal_fp16`, and the SD1.5 files (`DreamShaper_8_pruned`, `vae-ft-mse-840000-ema-pruned`, `nlc_pink`,
  `lotus-depth-d-v1-1`, the `configs/*.yaml`). Not started: `Qwen-Image-InstantX-ControlNet-Union`. `text_encoders/.cache/huggingface`
  holds about 0.6 GB of `.incomplete` downloads and a lock for `mistral_3_small_flux2_bf16`: leftovers, not deleted (the user's library).

Decisions (2026-11-20): the component API and the node package are on hold until the engine supports the models. The node API is ComfyUI's
(a node is a Python class: `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, `CATEGORY`, registered through `NODE_CLASS_MAPPINGS` or
`comfy_entrypoint()` in V3; nodes pass MODEL, CLIP, VAE, CONDITIONING, LATENT, IMAGE). Ours would be the step set those nodes call (encode
text, sample, decode). Memory policy: load per request; a request that needs room evicts the least recently used idle model (`make_room`).
The image models stay BF16 (or F32); GGUF quants only as an explicit choice; FP8 sources stay FP8 in the engine's FP8 operand path.

## Decisions by the user

- 2026-12-07: Qwen4-35B-A3B is finished. The points open at its bring-up are accepted as they stand: the numerics (the logits at 2,314 tokens miss the approved bar by 0.0007; MoE gating, DeltaNet sigmoid gate and layer-2 PLE table are unchecked, with no PyTorch reference, so the fork's graph is the oracle); speculative decoding (the draft head runs only with `--draft` or `ROCM_DRAFT`, one draft is the best measured, the adaptive floor is one for Qwen4 since 2026-12-07 (the other qwen4exp models keep two), and expert sharing across verify tokens stays off; the server sets one draft a pass for this model, by a host rule, 2026-12-07); and the MTP head stays dense attention. The record is under "Finished: Qwen4-35B-A3B".

- 2026-12-06: GLM-5.3-Flash's CPU work is dropped (Open items 2 and 3; Tabled); qwen-image-1's speed is not pursued (▶ Next 1).
- 2026-12-06: the Qwen4 verifier's residual and logits bars are the minimum over the fork's own perturbation floors (approved; Qwen4 finished 2026-12-07).
- 2026-12-03: MiniMax-H3-Image's default is the exact path; the fast linears stay an option (item 7).
- 2026-12-04: aicli's vision fallback is Qwen3.5-4B (the 27B and 35B towers cost about 5x the 4B's); confirmed 2026-12-06 (▶ Next 1).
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
- GLM-5.3-Flash's CPU KV store and CPU measurement (dropped 2026-12-06). The open points were: the memory check counts the 171 GB file and
  the KV for the context (the CPU pass pages the file, so the count is wrong for this mode); the GPU pass refuses a store, and its
  divergence restart is unverified (its KDA state is not rewound); DeepSeek's store is not started; a 10k-token prompt at every 512
  tokens is about 2.9 GB of snapshots (`--store-max` or a larger disk first).
- qwen-image-1's speed (the DiT pass; dropped 2026-12-06, ▶ Next 1).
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
- FLUX.2 attention on `sd_flash_attn` (2026-12-05): a 256-row block (16 waves, K and V shared by twice the rows, 64 KB of LDS) is
  byte-identical and 36.5 to 38.3 ms a call against 37.5 to 38.4: within the noise, not shipped (the patch is `/data/flux2-attn/`).
  Removing the spills alone left the time unchanged; copying the next K and V tile in 16-byte chunks changed nothing; re-reading Q from
  global memory at each key tile is slower (50 ms against 38). The attention's launch cap (`kFlashLaunchPairs` at 2^27 to 2^29): within
  noise.
- FLUX.2 FP8 linears (2026-12-05): a 256 x 128 block tile (251 VGPRs, spills) and a 128 x 256 tile (256 VGPRs, 11 to 46 spills) are slower
  on every shape; the next-tile prefetch into registers made no measurable difference; the 256-token tile is slower at the 5e10 launch cap
  (6 s a step) and shipped at the 1.5e11 cap, where it is 2 to 3 s a step faster.
- FLUX.2 VAE decode (2026-12-05): the BF16 convolution route (`conv2d_f32`'s non-exact path, the BF16 patches) fails the oracle: max
  difference 0.0221 on an image range of 0.936 (rel 2.4e-2) against a 1e-3 tolerance. The FP32 route is kept.
