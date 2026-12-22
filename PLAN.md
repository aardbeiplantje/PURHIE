# Project Plan: rocm-hip (Strix Halo, gfx1151)

State as of 2026-12-07. This file holds open work only: the next steps, the open items with what is known about them, the leads, the
decisions that still matter, and the measured dead ends. Finished work is in git: the commits name what was checked. The file before
the 2026-12-07 pruning is at `6acecb0`, before the 2026-12-06 pruning at `7f7526d`, before the 2026-12-05 pruning at `30c68be`, and before the 2026-12-04 pruning at `a2ff341`. Item numbers are kept from those files, because
code comments cite them. Design: ARCHITECTURE.md.

How the work runs: each open item is a package with its check. The main session briefs it, reviews the commit, reruns the check on
`main`, commits, pushes, and (AGENTS.md) touches `.build-trigger` when the image needs a build. Timing packages run alone on the machine.

## ▶ Next

Refreshed 2026-12-19. Each item names its open part only.

1. **Decisions: none open for the engine.** The vision fallback is Qwen3.5-4B (the user's decision, 2026-12-04; confirmed 2026-12-06: aicli's `vision_label` picks it when it is listed). The user dropped qwen-image-1's speed on 2026-12-06 (its DiT pass takes about 25 s at 1024 against 2.1's 3 s; not profiled). The user dropped offloading an idle conversation's KV to make room (2026-12-14): a model's KV caches are allocated at its load for all its conversations (at most `--kv-budget`, 16 GB; 3.1 to 4.5 GB at full context for Qwen3.6-35B, Qwen3.8-Flash-Next and Nemotron-3, only Gemma 4 26B at the 16 GB), so an idle conversation's blocks freed nothing, and a few GB is small against the weights (13.6 to 114 GB); the conversations are in the store already, and an idle model is evicted whole (LRU, its KV with it). It may matter only for a model whose KV is large: its cache could grow with its conversations rather than be taken whole at the load (not needed so far).
4. **FLUX.2 and the image jobs (item 18; MiniMax is item 7).** The open parts are listed under item 18. The klein 4B edit is in (2026-12-14/15, item 18), the klein 9B NVFP4 edit (2026-12-15, item 18), and the klein 9B BF16 edit (served 2026-12-17, item 18). Done 2026-12-17: the two-part BF16 products are the default for the all-BF16 FLUX.2 models (klein 4B and klein 9B's BF16 file; item 18). The klein 9B gates pass against f32; the step is about 2.0x (23.8 s against 12.0 s a pass at 1024 px). Dev and the NVFP4 file keep their results. Dev's edit (its C API is in, 2026-12-16; the server gate stays closed for dev until its sampler is checked, item 18), and dev's 50-step default through the server (over HTTP: not run; the engine's run at 1024 px with the server's defaults took 1082 s, 21.65 s a step, 2026-12-16). Dev's NVFP4 file (`/data/flux2-dev-nvfp4/`, not served) takes 28 s a step at 1024 px since the decode fix (`09fcf58`, 2026-12-16; 46 s before). Decided by the user (2026-12-16): dev keeps the original's results. So the server's dev default stays the FP8 file, and the NVFP4 lo product stays (dropping it would change the activations' precision). Speed work on dev must be bit-identical. Open: the edit's accuracy check against f32 for both dev files. The aicli progress bar (`e99f2c3`) is deployed (in the 2026-12-13 deploy of aicli `76357ec`).
6. **Live speech (item 22).** Served, and the web mic streams into the message box; the user tested it on 2026-12-09 and 2026-12-10. The legacy `/voice` fallback is FLM through `AI_ASR_FILE_URL` (aicli `acd05dd`; not yet run against a live FLM). Open: (a) the web mic's socket is one WebSocket per recording (aicli `e84cbfd`, deployed 2026-12-12), with a cancel and a "transcribing, N s behind" line (aicli `f46e65c`, deployed; not run in a browser here). The speech falls behind during a chat's prefill: 12 s of audio took 30 s during a 13,892-token prefill (purhie.log 2026-12-12), because the loop takes and answers a stream's push only between rounds (about two rounds a push), and aicli pushes one 80 ms piece at a time. The engine side: a prompt's chunk is now 256 tokens a round, and 128 while a live speech stream is open, changed each round (`--prefill-chunk`, `--prefill-chunk-live`, `inference_stream_set_prefill_chunk`). On qwen4-35b-a3b (a 6144-token prompt, two runs): 512 is 1194-1334 tok/s in 385 ms rounds, 256 1139-1191 in 220 ms, 128 about 885 in 144 ms, 64 about 650 in 99 ms. The cause was the GPU queue: the speech encoder and the chat both ran on the null stream, so each encoder chunk waited behind the prefill work queued before it. The encoder now has its own non-blocking stream at the highest priority (`sddev::StreamScope`, `priority_stream_create`), and aicli pushes all the pending audio in one request (aicli `live_speech.pm` `$PUSH_MAX` 10 s). Measured 2026-12-12 (a test server, qwen4-35b-a3b and the successor, a 5.9 s clip at real-time pace during an 18.6k-token prefill): the last words came 14.3 s after the audio ended with one piece a push (on the null stream or on its own), and 1.5 s with both changes (twice), the chat still prefilling; the prefill went 898 → 1002 tok/s. Not measured: a real mic through the page. A client that leaves cancels its prefill between rounds (purhie.log 2026-12-07 shows aicli stops doing it); (b) the revision window is 8 s (aicli `ff40e60`): the server keeps up on long speech, and the 8 s and 32 s WERs on ten clips are 4.6% and 5.3% (one word apart on 152 words); (c) the browser check `tools/ui-check/live-mic.js` has not run here (no browser; it now counts the socket as a `/voice/live` entry). Look-ahead 0 would show words about 0.2 s sooner without revision; its accuracy is not measured. The defaults are R=1 (English) and R=3 (the successor). The CLI's live input is later (Tabled).

7. **Vision (items 24 to 26).** Picture turns run on qwen4 with its own tower, and the open work is the cap on tool rounds (24), the
   choice of the vision model with a comparison on our pictures (25), and Gemma 4 vision (26), served since 2026-12-19; its open part is the greedy text match and the answer quality on our pictures.

## Finished: Qwen4-35B-A3B (2026-12-07)

Served as `qwen4-35b-a3b` (arch `qwen4exp`, `q4_0_rocmfp4_fast`); the user finished it on 2026-12-07. Its suites pass: `t/15-qwen4-chat.t` 32, `t/20-chat.t` 17, `t/60-server.t` 124, `t/63-server-image.t` 24, `t/80-seq.t` 21, `t/81-seq-batch.t` 4, `t/82-long-prompt.t` 18. The points accepted as they stand are under Decisions by the user (2026-12-07). What remains open:
   - **Speculative decoding.** The model's MTP block is the draft head (`--draft`), and every mode gives plain greedy's tokens. One draft is the best measured (2026-12-06; the 2026-12-07 reruns agree on one draft over adaptive): prose 58.4 tok/s greedy, 60.7 at one draft, 53.8 at two, 44.4 at three; code 60.5 greedy, 66.2 at one, 62.0 at two, 51.9 at three. The server sets one draft a pass for this model by a host rule (a NAME.json `drafts` key overrides it: 0 adaptive, or 1 to 3 fixed). The rule needs the image built from `6acecb0` (triggered 2026-12-07).
   - **Numerics.** The logits at 2,314 tokens miss the verifier's bar by 0.0007 (the minimum over the fork's perturbation floors, as the user approved). Longer prompts drift from a layer-2 router tie. QSA selection above 2,051 tokens agrees with the fork on 98.8% of each row's positions, the same as the fork's own one-ulp perturbation. MoE gating, the DeltaNet sigmoid gate and the layer-2 PLE table are not checked: there is no PyTorch reference (transformers 5.5.1 has no qwen4 model), so the fork's graph is the oracle.
   - **Speed.** Decode is 62.7 tok/s at 2k and 62.4 at 8k; a token is about 15.9 ms. The leads are under Open leads and the dead ends under Tried and rejected.
   - The MTP head stays dense attention (not QSA). Under the server's default `--parallel 2` the head is off (item 9).

## Status in brief

- **Engine:** runs qwen2, qwen3, qwen3moe, qwen35 / qwen35moe, qwen4exp (Qwen3.8-Flash-Next and Qwen4-35B-A3B, served 2026-12-06 with QSA sparse attention and an MTP draft head), gemma4, gemma-embedding, nemotron_h_moe,
  llama and glm5-next (GLM-5.3-Flash, experts paged from disk; on the CPU pass with a block store) from zero-copy GGUF mappings on the UMA.
- **Images, audio, 3D on the engine:** sd-turbo; Z-Image-Turbo (item 17); Qwen-Image 2.1 (item 16); Qwen-Image 1 (`qwen-image-1`,
  item 16); FLUX.2 klein 4B (`flux2-klein-4b`), klein 9B (`flux2-klein-9b-nvfp4`, `flux2-klein-9b`) and dev (`flux2-dev`), item 18;
  MiniMax-H3-Image (item 7); AudioLDM 2; Qwen3-TTS (speech) and Whisper tiny (transcription); vision towers for chat models; TRELLIS.2
  image to 3D (item 15) with BiRefNet for background removal.
- **OCR on the engine:** Nanonets-OCR2-3B (Qwen2.5-VL, 3B) at `POST /v1/ocr` (`--ocr DIR`); 55 ms a token (2026-12-18; item 20).
- **Image jobs (`/v1/images/jobs`):** FLUX.2 (klein 4B, klein 9B, dev) by stage (item 18), and Qwen-Image 1 and 2.1. z-image-turbo,
  sd-turbo and minimax-h3-image are jobs too (2026-12-07; the MiniMax live check passed, ▶ Next 4).
- **Surfaces:** the C API (`libinference.so`), the Perl XS module ROCm::Inference (Minijinja templates), `rocm-inference-server`
  (OpenAI-compatible: chat, raw completions, embeddings, audio, images, 3D jobs; `--models-dir`, `--parallel`), and `bin/rocm-convert`.
  The AI harness (`./aicli.git`, its own repository) has a tool for each generator: `generate_image` takes a `model` argument, and the
  FLUX.2 names are listed in its description by hand (`3b86155`). `run.sh` passes the host's time zone to the container (`TZ`).
- **Chat requests (2026-12-13):** a request with no `seed` (or -1) samples with a new random one, logged on its start line (`03250ee`;
  the library's default was 0, so a retry gave the same answer). `reasoning_effort` reaches the template as one of the template's own
  levels (`thinking_levels` in ROCm::Inference, cached per template; the start line's `template_effort`, `d6af59f`): qwen4 takes low,
  high and xhigh (medium goes to high, max to xhigh), Qwen3.8 low, medium and xhigh, DeepSeek V4 high and max; Qwen3, Qwen3.5,
  Qwen3.6 and Gemma 4 read only `enable_thinking`. No Nemotron chat GGUF is on this host to check.
- **Deployment:** the image is built from this repository (`docker-bake.hcl`) from GitHub `main`; the user's watcher restarts the
  container from each new image; a build starts when `.build-trigger` is touched, and `build-watch.log` has each result. The last one
  finished 2026-12-14 09:53 (exit 0), from `fe3b35c` (the load in steps on io_uring). aicli was last
  deployed 2026-12-13 11:11 (`76357ec`).
- **Tests:** `make regress` (quick tier) passed 47 of 47 on 2026-11-16 (not rerun since).
  The 2026-12-07 checks: the rocm-hip suite (`prove -I lib -I blib/arch`, 44 files, 1571 tests) passes, with the whisper files on
  (`ROCM_INFERENCE_TEST_WHISPER`, `ROCM_INFERENCE_TEST_WAV`); `t/66-whisper-list.t` 21 of 21, `t/66-whisper-job.t` 19 of 19, `t/76-ocr-jobs.t` 9 of 9, `t/64-audio.t` 17 of 17.
  The 2026-12-06 checks: the Qwen4-35B suites (Finished: Qwen4-35B-A3B), and `qsa_select_verify`, `qsa_partial_verify` and `hc_up_fused_verify` pass.
  `tests/convert_verify.sh` passed 2026-12-03 (27 comparisons, exit 0). The 3D server test `t/72-trellis2.t`: 53 of 53 (2026-11-26). The
  OCR server test `t/76-ocr.t` (`ROCM_INFERENCE_TEST_OCR`): 20 of 20 (2026-11-29). The FLUX.2 server test `t/78-flux2.t`: 8 checks
  (2026-11-30). The FLUX.2 stage checks on 2026-12-05: `flux2_mistral_verify`, `flux2_generate_verify`, `flux2_dit_verify`,
  `flux2_vae_verify`, `linear_f8_verify` ALL PASS. GLM's store on the CPU pass: `tests/store_verify` phases 1 to 3 (2026-11-30) and the server.

## Open items
6. **ComfyUI backend: the component API and the node package.** On hold until the engine supports the models; see "ComfyUI".

7. **MiniMax-H3-Image.** Served as `minimax-h3-image`, a job of its own since 2026-12-07 (its live check passed: `t/68-minimax-image.t` 8 of 8). The exact path is the default (the user's decision, 2026-12-03). The fast linears (`--minimax-fast`, a request's `"fast": true`) differ from the exact image. The 2026-12-04 pair (1024 x 1024, seed 42, the default prompt): PSNR 26.09 dB, largest difference 248 levels; the fox matches and the background differs (the user: "pretty good"). Speed, earlier and warm at 1024 x 1024: sampler 159 s exact, 82 s fast; the synchronous image 218 s and 143 s. Open:
   - Fidelity against the released pipeline: the timestep convention (t = 1 - sigma) and the PDD heads' role. The engine's arithmetic is checked (the reference chain matches); whether the released model is reproduced is not. In the 2026-12-04 pair, 95.8% of pixels differ, and the mean difference is largest in the upper-left and left-middle tiles (20 to 56 levels). Not measured: the denoising step where the two start to differ (it needs per-step latents). `build/mm_pipe_verify` with `MM_FAST` 0 or 1 renders one.
   - FP8 as a weight type: not measured (the engine has no FP8 weight type to write; it needs an encoder and its operand path).
   - DiT drift from block 30 (the engine's error grows against the fp32 chain). Not chased.
   - Prompt expansion (the card's step): `serve.sh` passes `--expander Qwen3.5-4B-ROCMFP4` (thinking off by default: `--expander-thinking` 0), with `--expander-prompts /models/expander-prompts` when the release's `task_prompt.txt` is in `MODELS_DIR/expander-prompts`; `EXPANDER=` turns it off. aicli's `expand` argument (true, false or empty) names the caption in its result. Not tested with a model yet. Open: the 27B expander (the closer match: a Qwen3.8-27B fine-tune), which the 4B probe did not run. The PE model itself is NVFP4 safetensors (18 GB) that `rocm-convert` does not read; only needed if the PE is wanted.
   - The 504s of 2026-12-02 (chat requests while an image runs) came from nginx's `proxy_send_timeout` during a synchronous MiniMax image (195 s at 2048 x 2048). The quick fix is in (300 s in `nginx.conf`, `ba378eb`), and the server's fix is in (2026-12-07: the image on its own thread, `mm_gen_*`; its live check passed). The first 504 (2026-12-02, 10:13Z) is still unexplained: `nginx.conf`'s `/rocm/` had `proxy_read_timeout 900s` (3600 s since `af31e32`, 2026-12-04); the `sum=` suffix is aicli's (ai.pm).
   - Cost: a 1024 request is rendered on the 2048 x 2048 canvas (the released pipeline's `canvas_size`), so it costs about what a 2048 request does; the canvas stays as the release has it. A new prompt loads the text encoder (about 18 s) and opens the DiT (about 20 s; 66 GB pinned while it is open, released after 300 s without an image: `mm_release`).
   - Next steps, in order: (1) read the per-phase times from the logging build (triggered 2026-12-02); (2) a hand-written photographic description of a cat at the same settings, to confirm the prompt sets the style; (3) the expander with a local chat model under the card's system prompt and task template; (4) the released edit mode (`edit.py`: reference images), not started.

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
   - Fixed (2026-12-13): the shutdown crash (a SIGTERM during a `--parallel 2` stream segfaulted the server in some runs under
     `timeout`). Perl's signal handler ran on one of the ROCm runtime's threads (`AsyncEventsLoop`, gdb), where a threaded Perl has
     no interpreter. `timeout` sends the TERM twice (to the child, then to its group); the kernel gives a signal to the main thread
     only when none is pending there, and on Gemma 4 the main thread was often waiting on the GPU with the first still pending, so
     the second went to another thread (1 of 8 runs under `timeout`; under gdb with two TERMs, the first run). The server now blocks
     SIGINT / SIGTERM before the engine loads, so every thread inherits the block, and Web::Route's `run` takes them on its own
     thread while it waits on the sockets (when the caller holds them blocked; `t/50-signals.t` in Web-Route). ffmpeg is started
     with them unblocked (`unheld`). After: 0 of 16 under `timeout` and 0 of 12 under gdb, each ending with the three requests
     cancelled; `t/61-server-signals.t` checks that each thread but the server's holds both, and that two TERMs stop it with 0.
     A TERM during a `--model` load now waits for the load.
   - Done (2026-12-14): a model's load in steps (ARCHITECTURE.md section 11, "Model loads"). A request for a model that is not
     loaded starts the engine's load in steps (`inference_load_begin`: the GGUF opened and mapped; `inference_prefetch_begin` for
     the vision tower) and waits deferred. The engine sends 16 MB pieces (`MADV_POPULATE_READ` after `MADV_HUGEPAGE`) to io_uring
     as `IORING_OP_MADVISE`, four in flight, which runs them on its own kernel workers; the tick takes the pieces done and sends
     the next, and the loop wakes on the ring's descriptor (`inference_load_fd`, Web::Route's `wake`). Without io_uring the tick
     reads the pieces itself for `--load-step-ms`. The request's next run finishes the load on the same mapping. It is the image
     jobs' pattern (begin, step, finish, driven by the tick). It replaced a first version the same day (bacef18), a child `dd`
     reading the files into `/dev/null`, then the reading on the server's thread (7238bf3). Live, a Qwen3-0.6B chat stream
     (223 tok/s alone) while a cold Qwen3.8-27B (14.56 GB) is asked for:

     | Way | 27B answered | The stream during the read | Its longest pause |
     |---|---|---|---|
     | io_uring (now) | 3.2 s (read 2.2 s, load 0.3 s) | 198 tok/s | 0.29 s |
     | on the server's thread, `--load-step-ms 10` | 4.0 s (read 3.0 s) | 58 tok/s | 0.28 s |
     | on the server's thread, `--load-step-ms 25` | 3.4 s (read 2.4 s) | 28 tok/s | 0.31 s |
     | `dd` child (bacef18) | 3.3 to 4.1 s | about 170 tok/s | 0.46 s |
     | `--no-readahead` | 4.0 s | 5 tok/s | 3.4 s |

     The pause is the load's finish (registration and KV cache, 0.3 s). The finished model's mapping is all resident now
     (13,885 of 13,885 MB on 2 MB pages, against 13,243 MB that the load alone faults in): the server counts the larger figure
     against its memory. io_uring is open here and in `run.sh`'s container (`seccomp=unconfined`); Docker's default seccomp
     profile blocks it, and the server then reads on its own thread.
   - The kernel ways to read a file in, measured on the cold 27B (then `load_model`'s page sizes):

     | Way | Read | Folios | Load after |
     |---|---|---|---|
     | `mmap`, `MADV_HUGEPAGE`, then `MADV_POPULATE_READ` (or `mlock`, or a byte a page) | 2.04 s | 2 MB | 0.35 s |
     | the same on io_uring (`IORING_OP_MADVISE`, 16 MB pieces, 4 in flight; the caller's 4.5 ms rounds at 221 a second, 222 alone) | 2.07 s | 2 MB | 0.3 s |
     | the same in 16 MB pieces on the caller's thread, 10 ms a round (its rounds at 63 a second) | 2.79 s | 2 MB | 0.3 s |
     | `dd` into `/dev/null` | 2.1 to 2.7 s | 2 MB | 0.36 s |
     | `MAP_POPULATE` or `MAP_LOCKED \| MAP_NORESERVE` | 6.2 s | 4 KB | 0.57 s |
     | `readahead(2)` looped in 2 MB steps | 2.05 s | 4 KB | 1.12 s |
     | `posix_fadvise(WILLNEED)` or `readahead(2)` or `MADV_WILLNEED`, one call | 0.0144% read | - | 3.4 s |

     The flags that populate inside `mmap()` do it before `MADV_HUGEPAGE` can be set, and the page cache keeps 4 KB folios
     (the GPU slower until `--recache`); `MAP_LOCKED` also leaves the range locked; `MAP_NORESERVE` changes nothing for a
     read-only file mapping. A forced readahead reads about 2 MB a call (`force_page_cache_ra`), and looped it leaves 4 KB
     folios. Populating lets go of `mmap_lock` while it waits for the disk (a thread populating stalled the server's thread's
     `mmap` 61 ms at worst, against 3,248 ms under a cold `hipHostRegister`).
   - Done (2026-12-14): the read ahead skips the tensors the CPU reads only a few rows of (`cpu_rows_only` in
     `src/inference.cpp`: the PLE table, and the token embeddings when `output.weight` is its own tensor; staging skips the
     same), and the server sums the bytes read (`Load::bytes`) instead of the files' sizes. A cold Qwen4-35B-A3B start took
     34.4 s to read 43.5 GB (1.3 GB/s), 21.8 GB of it the PLE table, and left 25,454 MB of the mapping resident against
     18,460 MB warm; its read is now 19.4 GB of the 41.7 GB file. Live after the build (cold, with its 1.8 GB
     vision tower): 21.1 GB read in 7.3 s (2.9 GB/s), load 1.1 s, 15,876 of 18,466 MB on 2 MB pages; about 8.5 s to the model
     against 38 s before. The 1.3 GB/s is not understood: the 27B read 14.56 GB in
     2.2 s (6.6 GB/s) from the same disk.
   - Left: the rest of the load (0.3 s for the 27B; the 123 GB Flash not measured) on the server's thread.
   - The KV block store is on in the deployment and on disk: `serve.sh` sets `ROCM_STORE_DIR` (`/mnt/data3/rocm-kvstore`, an ext4
     990 Pro), `run.sh` mounts it at `/kvstore`, and `app.sh` passes `--store /kvstore` with `--store-max 32` (checked 2026-12-14:
     1,409 blocks and 364 state snapshots, 33 GB, the last written 2026-12-13). The page cache is its memory tier.
   - Done (2026-12-14): several models generating at once, the device shared by time (ARCHITECTURE.md section 11, "Several
     models at once"; `ROCm::Inference::Share`, `--share-step-ms` 200). Each round one model steps, the one that has had the least
     device time; a staged image run takes its turns the same way. While shared, a prompt's chunk is sized to about 200 ms a step
     from the model's measured time per token (down to 32 tokens), and for 2 s after. A finished stream's response now ends in
     the round of its last piece (it closed a round later, 0.63 to 0.72 s beside the 27B's prefill). Qwen3-0.6B streaming beside
     a 3000-word prompt: during Qwen3.8-27B's prefill 2 → 95 tok/s (longest pause 0.84 → 0.22 s; the 27B's prefill 12.2 → 28.1 s,
     45 s at a 100 ms target); during qwen4-35b-a3b's 6 → 99 tok/s (its prefill 3.7 → 7.4 s); the decodes split in half (the 35B
     30.4 tok/s, the 0.6B 95). A new 0.6B request during the 27B's prefill: first token in 0.1 s.
   - Done (2026-12-14): a FLUX.2 run in pieces (klein 4B, klein 9B, dev: one sampler). A sampler step is a transformer pass,
     and `flux2::DitPass` runs it a block at a time (begin: the embeddings and modulations; run(n); finish: the output); the
     decode is `zimage::VaeDecode` (18 stages). `f2_job_part` / `f2dev_job_part` run blocks or stages for about a given time;
     the server gives each piece `--share-step-ms`. The pieces give the same bytes as whole steps (`t/78-flux2.t`: 118 pieces
     at 256 x 256, and a mix of pieces and whole steps). Klein 4B at 1024 x 1024 beside a Qwen3-0.6B stream: its longest pause
     5.7 → 0.33 s (94 of 219 tok/s; the image 24.9 → 48.3 s); a new request beside the image: first token in 45 ms. At 512 x 512
     `t/65-share.t` checks it (pause 0.27 s, first token 0.13 s; with whole steps 1.36 s and 1.0 s). A stop during a staged
     image exited 255 (the stop called `cancel`, which only the threaded image models have); it exits 0 now.
   - Done (2026-12-14): Z-Image-Turbo in pieces (`zimage::DitPass`, 34 blocks a step; `zimage::VaeDecode`, the Flux VAE's 18
     stages; `zi_gen_part`, `ZImage::Job->part`). At 1024 x 1024 beside a Qwen3-0.6B stream: its longest pause 2.36 → 0.52 s
     (94 of 220 tok/s; the image 23.6 → 45.0 s), a new request's first token 0.77 → 0.21 s; the same bytes as whole steps
     (`t/68-zimage.t`: 154 pieces at 256 x 256, and a mix). Found on the way: the DiT's device temporaries were never released,
     and a 1024 image left about 7 GB held (27.5 → 48.5 GB over four images); the process now stays at 26.4 GB (`0a15448`).
   - Done (2026-12-14): Qwen-Image 2.1 in pieces, generations and edits (`qi21_job_*`, `QwenImage21::Job`; the server's
     generations, edits and jobs run it staged, as FLUX.2). The conditioning is pieces too: the text encoder's layers
     (`Text21Encode`), and an edit's vision tower blocks (`VisionEncode`) and VAE encoder stages (`Vae21Encode`); then the DiT's
     prefix and steps by block (`Dit21`), the decode by stage (`Vae21Decode`). An edit's conditioning at 1024 was one 11.7 s
     call; its pieces take at most 173 ms warm (8.5 s in all: the text encoder's attention moved to `alp_attention`, 98.6 →
     28.5 ms a layer at 1064 tokens; same PSNR against diffusers). Beside a Qwen3-0.6B stream at 1024 (8 steps): longest
     pause 0.41 s during a generation (94 of 220 tok/s; the image 26.3 → 50.3 s), 0.32 s in an edit's conditioning; a new
     request's first token 0.12 s. On its thread before: 5 tok/s during a generation (pauses up to 5.9 s; the image 26.9 s),
     a new request's first token 1.07 s, pauses up to 10.9 s during an edit. The same bytes as the thread's
     (`t/73-qwenimage21-job.t`: 155 pieces at 256, 201 for an edit). `t/75-qwenimage21-cancel.t` read the chunked answer raw
     (its test 6 failed at the previous commit too): fixed.
   - Done (2026-12-14): a new shape's hipBLASLt tuning spread over its calls (`SD_BLT_TUNE=spread`, the server's default;
     `blt::tune_round`, for the BF16 plans `plan_for` and the FP32 products `gemm_impl`). A call times candidates for about
     40 ms (always until the reference, the first candidate that runs, is known) and runs the best one so far; each round runs
     the reference again first, so a candidate is compared on the same operands, and one whose bits differ is never chosen.
     The bytes are the same (a Qwen-Image 2.1 edit gives the same PNG either way; the image oracle checks give the same
     numbers). A fresh process's first image at 1024: a Qwen-Image 2.1 edit's longest tuning piece 3.06 → 0.57 s (the edit
     38.5 → 39.9 s; later edits 28.6 s either way), Z-Image's longest block 2.55 → 0.91 s. `SD_BLT_TUNE=once` keeps the
     first-call tuning (the default outside the server).
   - Done (2026-12-14): Qwen-Image 2.1's int8 ConvRot linears on the matrix units (`qi_linear_i8_wmma`: the NVFP4 kernel's
     128 x 128 tile, the int8 weights read in place and decoded to BF16 exactly, the rotated input as two BF16 parts, so about
     the F32 kernel's precision). The rotation is the fast transform (`qi_rotate256`: four radix-4 stages of H4, against a
     256 x 256 matrix product), and `linear_convrot` splits its own launches (no H argument; `SD_CONVROT_FP32=1` keeps the F32
     tile). The text encoder's linears at 1064 tokens: 130 → 38 ms a layer (4.7 → 1.4 s over 36 layers; 9 to 14 TFLOPS, 5 for
     4096 → 1024); at 200 tokens 0.36 s in all. An edit at 1024, warm: its conditioning 8.30 → 5.16 s, the edit 28.2 → 25.2 s
     (the first 39.3 → 36.2 s). Checks: the layer against the exact quantized one 1.5e-5 (F32 kernel 1.6e-6; the bar 1e-4); the
     text embeddings against diffusers 3.4e-5 → 2.2e-4 (the bar 2e-3), the images 47.28 → 47.22 dB and 54.75 → 54.72 dB.
     Left: the narrow shapes (4096 → 1024 at 5 TFLOPS, 12288 → 4096 at about 10 in one launch against 14 in two of 532
     tokens: not explained); one BF16 part would halve the products at a precision cost (not tried).
   - Not done:
     - The other staged runs still take a whole step a turn: sd-turbo (one step), AudioLDM 2 (a DDIM step); their text
       stages and FLUX.2's and Z-Image-Turbo's (`f2_job_begin`: 0.2 s for klein 4B, Z-Image's 0.2 s; dev's Mistral stack not
       measured) too. Not measured beside a chat.
     - A fresh process's first image at a size still has slow pieces that are not tuning: the first decode's allocations
       (measured 2026-12-14, an LD_PRELOAD timer on the HIP calls). Z-Image at 1024: stage 14 allocates 2 x 1.07 GB pinned
       (`hipHostMalloc`, 0.28 s each: about 3.9 GB/s) and a 4.8 GB device buffer (`hipMalloc`, 0.22 s), so 1.0 s against
       0.2 s warm; the first decode allocates about 6.5 GB pinned and 8 GB device, about 2 s over stages 1 to 15 (the pools
       keep them: none in later images). A Qwen-Image 2.1 edit at 1024 the same: its decode stage 18 (0.77 s) allocates 2 x
       1.2 GB pinned (0.65 s), stage 14 (0.42 s) 2 x 604 MB (0.34 s); stage 11 (0.49 s) allocates nothing large (not known,
       the same with the tuning in one call). Possible: grow the pools ahead (a helper thread at the job's start, or at the load), or
       pinned memory from huge-page `/dev/shm` with `hipHostRegister` (28 GB/s on the weights). The gain is small: once a
       process and size, and the first image's worst piece would still be the tuning's first block (0.91 s for Z-Image).
     - Memory: a model that does not fit waits for or evicts an idle one whole (`make_room`, least recently used: its weights and
       its KV caches); a busy one is never unloaded. An idle conversation's KV alone is not offloaded (the user's decision,
       2026-12-14, ▶ Next 1). Not measured: a third model while two run.
     - A model that waits on the disk (a model larger than memory, paged from the file) holds the device for its whole step; its
       step would need to give way while it waits (its own thread, or the reads in steps as the load does).
     - A request to an idle small model that comes more than 2 s after its last waits up to one large step (0.69 s for the 27B
       at 256 tokens).
     - Fairness and queue limits per user.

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
    - **Qwen4-35B-A3B: finished 2026-12-07.** Its record is under "Finished: Qwen4-35B-A3B"; the points accepted as they stand are under Decisions by the user.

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
    - Lost in the 2026-11-26 `git clean`: `comfy/example.png` (the TRELLIS example input; it was never committed and no copy is on
      disk) and `comfy/zimage_mve_0000*_.png` (the ComfyUI reference images). The TRELLIS input is now
      `/data/trellis2/vase/vase_input.png` (the 2000 px vase, RGB, from `vase_input.webp`), with its oracle in
      `/data/trellis2/oracle_dino_vase`: `tests/image_cond_verify` passes (rel L2 1.5e-4). The old `/data/trellis2/oracle_dino` dump is
      intact for `dinov3_verify` but matches no image on disk. The oracle's GPU run failed in torch's SDPA kernel here ("device kernel
      image is invalid"), so that dump was made on the CPU (`.cuda()` removed in a scratch copy; about 30 s).

16. **Qwen-Image 2.1 (served) and its image edit; Qwen-Image 1 (served).** 2.1 is served: `qwen-image-2.1` on
    `/v1/images/generations` and `/v1/images/edits` (`--qwen-image DIR`), about 127 s for 40 steps at 1024 x 1024 on the BF16 file (the
    int8 file is about eight times slower). Its jobs (`/v1/images/jobs`) and chunked synchronous answers are in git (2026-12-01). Checks:
    `tests/qwenimage21_pipe_verify`, `tests/qwenimage21_edit_verify`, `t/73-qwenimage21.t`, `t/75-qwenimage21-cancel.t`.
    - Open: the decoder's convolutions (1.36 s at 1024: the BF16 patches 0.38 s, the products 0.6 s; an implicit-GEMM convolution would
      save most of the patches); the flash attention's registers (see the leads below); the ComfyUI workflow's 25 steps with `simple` and
      CFG 1 (its own sigmas: not checked, the 2.1 workflow JSON is not on disk; `simple` is ComfyUI's own schedule). The engine's sigmas
      match diffusers 0.43's FlowMatch scheduler with the pipeline's call (linspace(1, 1/n, n), the dynamic shift, the 0.02 terminal) to
      1.2e-7 for 8, 20 and 40 steps at 256 to 9216 image tokens (2026-12-18; a scratch check, not committed).
    - Server (2026-12-18, `t/84-qwenimage21-http-jobs.t`, 31 checks): the 2.1 jobs over HTTP are tested: an edit as a job (its bytes
      equal the synchronous edit's), a DELETE of a running job ends cancelled (its content 409), a DELETE of a queued one cancels it at once
      (it never runs), a DELETE of a completed one is 409. `t/77` and `t/73` cover a generation, its content (JSON and PNG), the list,
      the refusals for both models, and a cancel for qwen-image-1. Done (2026-12-18): a job still queued after 30 minutes ends failed
      (`--image-queue-wait N`, default 1800 s; `t/85-image-queue-wait.t`, 10 checks; a running job is not limited; `t/84`, 31 checks, still
      pass). Open: restart persistence of the queue for all jobs is item 23. A chat request during a 40-step image is slowed, not held: the image takes the GPU (54 s for a chat completion, against 0.1 s without the image). Accepted as normal (the user, 2026-12-07). Only MiniMax's image holds the text generations (`mm_defer`).
    - Qwen-Image 1 (served as `qwen-image-1`, `--models-dir/qwen-image-1`: the four ComfyUI files as symlinks): an RGB PNG, sizes
      multiples of 16 from 256 to 2048, 20 steps by default, `cfg` 4 (true CFG; cfg 1 takes one pass) and `negative_prompt` (" " by
      default). The layers: `src/qwenimage1_pipe.h` (`qi1_*`, the background job as 2.1's) and `ROCm::Inference::QwenImage1`. Checks:
      `t/77-qwenimage1.t` (44 checks, with the jobs; `ROCM_INFERENCE_TEST_QWENIMAGE1=/models`) and `tests/qwenimage_e2e_verify` (the
      256 x 256 image with true CFG 4 and 8 steps: 32.9 dB PSNR against diffusers' FP32 pipeline, `tools/qwenimage_e2e_ref.py`; the
      pass mark 30 dB; the large differences along the red square's edge). Measured: about 11 s a step at 512 x 512 and 51 s a step at
      1024 x 1024 (417 s end to end at 8 steps; a clean rounded red square on blue, with a dark halo along its edge). Checked at 1024 (2026-12-18,
      `QWEN_SIZE=1024` on `tools/qwenimage_e2e_ref.py` and `tests/qwenimage_e2e_verify`): PSNR 53.34 dB against the float32 pipeline (mean
      0.26 levels, max 24), the noise 4.8e-7, two runs byte-identical; 406 s on the engine. The 1024 files carry the suffix `_1024`. The text encoder takes 1024 tokens now (`kTextMaxTokens`); a longer prompt fails with the length named (it
      failed in 2 s with "the image failed" before, for prompts of about 25 words or more). The synchronous route still answers 200 and
      sends a failure as the body, since its status goes out first. Done 2026-12-18: the job starter is one helper, `src/image_job.h`, for both
      pipes (the output is bit-identical: hashes before and after; `t/84` and `t/77` pass). Open: the job's poll, take and cancel are
      still written out in each pipe. Measured 2026-12-18 (a probe, rocprofv3 and wall clock agree within 2%): the VAE's middle
      attention (head width 384, one head, 16384 tokens) takes the GEMM path in 256-row chunks, 64 chunks of three launches at 1024. Per
      launch: the scores GEMM 1.05 ms, the softmax 0.16 ms, the PV GEMM 0.75 ms; the core attention is 125 ms of a 5.55 s decode (2.3%, the
      block with its projections 2.4%). Not optimized: removing it would save about 0.13 s a 1024 image. The decode is 93% convolutions
      (`qi21_linear_bf16` 3.9 s, `qv_patch` 1.2 s), the one target if the VAE is worked on.
    - Through aicli: `generate_image` with `qwen-image-1` is a job of this service. A picture took about 17 minutes or more; the user found
      it weak and slow and left it as it is.

17. **Z-Image-Turbo: what is open.** Served (`--zimage DIR`, `z-image-turbo` on `/v1/images/generations`; nine steps by default; sizes in
    multiples of 16 from 64 to 1024; 1024 x 1024 by default). The 1024 run: 24.25 s of DiT and VAE for nine steps, about 41 s end to end
    through the Perl module with the load; PSNR 27.45 dB against ComfyUI's output (seed 42).
    - The chain's remaining cost: flash attention 0.43 s a step; the attention's FP32 output converted to BF16; the modulation. The linear
      plans are not calibrated (the rule's first candidate is already the fastest class there); the table covers 1024 x 1024 only (other
      sizes take the same-bits rule).
    - Warm end to end over HTTP (2026-12-18, `bin/rocm-inference-server --zimage /comfyui`, 1024 x 1024, nine steps, seed 42):
      23.6 s for the second request, under the 30 s target. The first request, with the model load, took 33.4 s. The two outputs are
      byte-identical (deterministic).
    - Checked 2026-12-18 (the desktop idle, the user's go-ahead): the 1024 output against diffusers at nine steps, same noise
      (`/data/zimage-ref/z1024`, `ref_1024.py`): PSNR 27.45 dB, mean |diff| 3.6 levels, 33% of bytes exact, 63% within one level, max 211.
      The reference's diffusers run needs `torch.backends.cuda.enable_flash_sdp(False)` and `enable_mem_efficient_sdp(False)` here (the
      SDPA kernels fail with "device kernel image is invalid"); its post-processing was wrong (`output_type='pt'` is already in [0, 1])
      and is fixed in the script. Engine 23.6 s. The gap to diffusers is not explained; no pass mark is set for Z-Image.
    - Unexplained: the BF16 chain and the `SD_ROUND_OUT=1` experiment should match and differ by 1.1 dB (likely the algorithm the tuner
      picked; not proved).
    - `sd_gemm_wmma128` faults on the VAE's conv shape (K 1152, cs_m 1, cs_n = HW): not used, not investigated.
    - Not yet: the memory policy for the pipeline (it stays loaded for the server's life). Its image job is in (2026-12-07, ▶ Next 4).

18. **FLUX.2 klein 4B, klein 9B and dev (served; jobs).**
    - **Served.** Klein 4B (`flux2-klein-4b`, four steps, no guidance, 1024 x 1024 by default). Klein 9B: NVFP4 (`flux2-klein-9b-nvfp4`, from `/models/FLUX.2-klein-9b-nvfp4/`) and BF16 (`flux2-klein-9b`, from `/models/FLUX.2-klein-9b/`, run windowed by the server). The 9B pair's text encoder is Qwen3-8B (`/models/Qwen3-8B`); the VAE is ComfyUI's, under `--zimage`. Dev (`flux2-dev`): FP8 transformer (`diffusion_models/flux2_dev_fp8mixed.safetensors`), the Mistral-Small-3.1 text encoder on the engine (`flux2::dev_mistral_stack`), guidance 4 and 50 steps by default. All are aux records found in `--models-dir` (the 9B pair also needs `Qwen3-8B/`), loaded by their first request, and unloaded (LRU, `make_room`) when another model needs the room. The flags (`--flux2 DIR`, `--flux2-9b-nvfp4 FILE`, `--flux2-9b FILE`, `--flux2-dev FILE`, `--flux2-dev-text FILE`, `--flux2-dev-tokenizer FILE`, `--flux2-vae FILE`) give the same models at other paths. Dev's tokenizer and prompt are checked (`tests/tokenizer_hf_verify`, `tests/flux2_prompt_verify`). The memory policy counts dev as 71.4 GB.
    - **Image jobs (2026-12-05; `30c68be`, `6fe8fd7`).** All four names run as image jobs by stage: the text stage (5% of a run), one sampler step a round (90%), the decode (5%). The server answers between rounds, with no callback. The C API is `f2_job_*` (`src/flux2_api.h`, klein) and `f2dev_job_*` (`src/flux2_dev_api.h`, dev); the Perl class is `ROCm::Inference::Flux2::Job`. A synchronous request for a FLUX.2 model is refused (503) while the device is busy.
    - **Checked on the GPU** (2026-12-05 and 12-07): each job's PNG equals its synchronous request's (klein 4B at 256 px, dev, klein 9B NVFP4 and BF16).
    - **Edit (klein 4B, 2026-12-14/15; `3521fc9`, `6f7bd73`, `2f508a9`, `2390e1d`, `04881fd`, `72ffb5e`).** A reference picture is encoded on the device (`zimage::VaeEncode`: FLUX.2's encoder in 15 stages, then the 2 x 2 patchify and the batch-norm; the latent 1.6e-5 from diffusers' float32 encoder), prepared as `Flux2KleinPipeline` does (over 1024 x 1024 pixels LANCZOS-resized to that area, sides floored to 16, centre-cropped: `flux2::edit_reference_pixels`, the same pixels on four pictures), and its tokens follow the noise's with RoPE time 10 (`flux2::Options::refs`). The velocity is the noise rows' only. Checked against diffusers (`tools/flux2_edit_oracle.py`, a 300 x 200 picture at 288 x 192, four steps): the base pass with the reference RMS 0.9% (`tests/flux2_edit_verify.cpp`); the C API (`f2_generate_edit_steps`, and `f2_job_begin_edit` run in pieces) gives the 8-bit image at RMS 7.8 levels (bar 10; the klein text-to-image check on the same model measures 8.3), and the pieces give the whole edit's bytes (`tests/flux2_edit_api_verify.cpp`). Perl: `Flux2->edit_job` (`t/78-flux2.t`, 25 tests). Server: `POST /v1/images/edits` and `POST /v1/images/jobs` with `image` (`t/79-flux2-edit-server.t`, 18 tests; the job's bytes equal the synchronous edit's). `size` is the output's pixel budget with the picture's shape kept (64 to 1024 a side); without it the output is the picture's own edit size (diffusers' default, at most 1024 x 1024 pixels). Timing, warm, four steps: a 1024 x 1024 picture at 1024 x 1024 runs 46 to 51 s (its reference doubles the tokens: 4096 noise and 4096 reference; text to image at 1024 is 22 to 25 s sampling), and the 300 x 200 picture at 1248 x 832 26 s. The longest piece is 0.5 s warm (1.8 to 3.1 s on the first run, which loads the kernels).
      - **Klein 9B NVFP4 edit (2026-12-15).** Served at `/v1/images/edits` and `/v1/images/jobs` (`flux2-klein-9b-nvfp4`; `t/80-flux2-9b-edit-server.t`, 17 tests). Checked with `tools/flux2_edit_oracle.py --variant klein9b-nvfp4` (the same 300 x 200 picture, four steps) against `tests/flux2_edit_verify` with Qwen3-8B's text stack: the VAE encoder 1.6e-5; the velocity with the reference RMS 0.57% (bar 1%); the sampler's latents 5.04% (bar 5%: over by 0.04 points since the schedule fix `fe877af`; 4.83% with the one-ulp schedule before it); the edited image 3.2% (bar 5%). (The four-step bars are 10% from 2026-12-16; see the bullet below. Against the 5% bar the latents stage failed by 0.04 points.) The oracle's own floor, measured with `tools/flux2_edit_oracle.py --perturb 1e-6` (the start noise changed by 1e-6 relative; the perturbed run against the reference): the 9B NVFP4 latents 0.27%, image 0.18%; the 4B latents 1.1%, image 0.71%, velocity at step 0 0.46% (the oracle rounds BF16 linear inputs, so a 1e-6 change flips some roundings). The 9B NVFP4 engine's latents are 19 times the oracle's floor, but the engine is itself sensitive to the start noise: with the 1e-6 perturbed noise the engine gives latents 7.06% and image 5.51% (both over the bar), against 5.04% and 3.21%. Its own floor (engine on the perturbed noise against the engine on the reference noise): latents 3.3%, image 2.9%, velocity at step 0 0.49% (the oracle's velocity moves 0.01%). So the image check, not only the latents, sits inside the engine's own sensitivity, and the cause is the BF16 attention, not a defect. A 1e-6 change to the start noise moves the first step's stages the same way in the engine and in the oracle when the oracle uses the engine's attention roundings (`tools/flux2_edit_oracle.py --attn-variants qkvpt --probe 0:FILE --taps`, `FLUX2_EDIT_TAPS` in the verify): double block 0 image 2.5e-5 (engine 3.0e-5), last double block image 7.9e-4 (8.2e-4), last single block 4.0e-3 (4.2e-3), velocity 4.5e-3 (4.9e-3). The plain f32 attention moves 3.3e-6 at the last double block and 1e-4 in the velocity. The sampler with the engine's attention roundings (`tools/flux2_edit_oracle.py --sampler-attn qkvpt`, `/data/flux2-edit-ref/klein9b-nvfp4-qkvpt`): the engine's latents 2.14% and image 1.6% against it (both pass, the velocity at step 0 0.50%). Against the same reference with the 1e-6 perturbed noise (`klein9b-nvfp4-qkvpt-p1e-6`) the engine gives latents 7.0% and image 9.4%, and the reference itself moves 7.3% and 9.7% under that change: the engine sits at the reference's own sensitivity. So four-step latents and image gates on one noise cannot be tighter than about 10%; the per-step velocity (0.5% at step 0) is the stable check. A bar set from the floors does not fit both paths: twice the 4B floor (2.2%) would fail the 4B's 2.6%. The image passes, and the native BF16 latents are 14% against float32. The C API (`tests/flux2_edit_api_verify`, Qwen3-8B as the text encoder) gives RMS 3.3 levels (bar 10). The 9B folder has no scheduler config: the 4B's is assumed, as for the BF16 file.
      - **Klein 9B BF16 edit: refused (400) on 2026-12-15, still outside the bar then; served 2026-12-17 (see the split bullet).** The sampler's sigmas were one float32 ulp off diffusers' at steps 2 and 3: `klein_schedule` shifted them in double, diffusers in float32. The schedule now matches the oracle bit for bit (`tests/flux2_generate_verify`: sigmas and timesteps exact), and the edit's sampler step agrees with a fresh pass to 1e-7 at every step (it was 1.2% at step 2). The 4B edit is unchanged within noise (latents 2.6%, image 1.6%; before the change 2.6% and 1.6%). The 9B BF16 edit against the float32 oracle (`/data/flux2-edit-ref/klein9b-f32`, 288 x 192, four steps): velocity at step 0 1.02%; latents after each step 0.07%, 0.36%, 3.1%, 17.8%; image 8.7% (bar 5%). The native-BF16 oracle pipeline (`klein9b-native`) gives image 2.7% against float32, which sets the spread the bar is judged against; the engine is 3.3 times that. The velocity errors at the sampler's states (steps 1 to 3: 2.0%, 9.5%, 15.8%) grow faster than the first step's, and the op causing that growth is not located. The oracle writes each step's velocity (`velocity{i}.f32`, `latents{i+1}.f32`), and `tests/flux2_edit_verify` prints the per-step latents error.
      - Four-step bars (2026-12-16): the latents and image checks in `tests/flux2_edit_verify` are 10%. Both are checked against f32: the NVFP4 (`klein9b-nvfp4`: latents 5.04%, image 3.21%; with the 1e-6 perturbed noise, `klein9b-nvfp4-p1e-6`, 7.06% and 5.51%) and the 4B (`a`: latents 2.58%, image 1.59%; `a-p1e-6`: 4.30%, 2.57%). The 9B BF16 edit stays refused: its image (8.7% against f32) would pass the new bar, but the bar that decides it is the native-spread one (image 2.7%), not this. Against the four-step bars the BF16 edit fails the first step's velocity (1.02% against 1%) and the latents (17.8%); see the 2026-12-17 analysis below.
      - Klein 9B BF16 edit, located (2026-12-17; no code change). Against f32 (`klein9b-f32`, `tests/flux2_edit_verify`): the first step's velocity 1.02% (bar 1%), the latents 17.8% (bar 10%), the image 8.7% (bar 10%). Against f32 with the engine's attention roundings (`oracle9b_qkvpt`, `tools/flux2_edit_oracle.py --sampler-attn qkvpt`; the same arithmetic as the engine's BF16 attention): the transformer's velocity at the oracle's latents is 0.8%, 1.1%, 0.7%, 1.1% at steps 0 to 3, the latents 9.9%, the image 9.5%. So the attention is not the cause. The error grows through the network with no single op: the stage taps of the first pass (`FLUX2_EDIT_TAPS` against `--probe 0:FILE --taps`) rise from 4e-4 at the timestep embedding to 8e-4 after double block 0, 2.4e-3 after the last double block, 4e-3 to 8e-3 in the single blocks, and 8e-3 at the velocity. The decoder is exact: the engine's latents, decoded by the oracle's float32 VAE, match the engine's image to 5e-7. The last Euler step (dt 0.70) turns a 1% velocity error into a 10% latents error. Correction (2026-12-17, later): the 6.4% image floor above is not the sampler's. A 1e-6 change to the start noise flips BF16 roundings in the BF16 oracle, and that moves the image by 6.4%; the pure float32 sampler moves 4e-5 (`oracle9b_pure_p1e6` against `oracle9b_pure`). `klein9b-f32` is pure float32 (bit-identical to the `--float-linears` run; the oracle's docstring describes the BF16 rounding, which is its default, not this reference). Against pure float32, the BF16 roundings give: the linear inputs alone 0.74% velocity, 6.0% latents, 2.8% image (`oracle9b_lin`); the attention's on top 15% latents, 2.4% image (`oracle9b_qkvpt`); the engine 1.02%, 17.8%, 8.7%. So the image has no noise floor under exact float32, and the BF16 roundings are the whole error. Option (c) was chosen (the user, 2026-12-17). Its route: split the BF16 linears' inputs into two BF16 parts, two products as the NVFP4 path does (about 2x the linear time, not measured), and the attention's Q, K, V and probabilities the same way (more products). The speed cost to the served BF16 models is not measured: the decision is whether to build it and what slowdown the BF16 models may take.
      - Klein 9B BF16 split (2026-12-17; now the default for the all-BF16 models, see the end). Two parts: `sddev::linear_bf16_split`, each BF16 linear's input in two BF16 parts (hi and lo) and two products. The attention part: `sddev::attention_split` (the kernel `sd_flash_attn_split`): K and V in two parts each, P in two parts, S = Qh Kh + Qh Kl, O = Ph Vh + Ph Vl + Pl Vh; Q stays one BF16 part. Gates against f32 (`tests/flux2_edit_verify`, the 288 x 192 reference; first-step velocity 1%, latents 10%, image 10%): default 1.02%, 17.8%, 8.7% (fails, fails, passes); linears split 0.80%, 13.1%, 4.0% (passes, fails, passes); both splits 0.40%, 7.3%, 6.0% (all pass). Measured again 2026-12-21 on this code and on `987ffbb` (identical): 0.80%, 11%, 7.8% (the latents fail the 10% bar); the 0.40/7.3/6.0 above is not reproduced. With `FLUX2_BF16_SPLIT=0`: 0.90%, 18.9%, 10.1%. Pure f32 attention with the linears split: 0.011%, 0.30%, 0.07% (a bound, not a kept path). Speed, one transformer pass at 1024 px (`tests/flux2_step_time 64 64`: the klein 9B BF16 file, 4096 latent tokens, a 26-token prompt, median of three): default 12.0 s; linears split 22.9 s (1.91x); both splits 24.0 s (1.99x). The linears' second product doubles their GEMM time (about 10.9 s more); the attention split adds about 1.1 s. Left out: Q's low part in S. Keeping it in registers spills 223 VGPRs (measured), and I judged reloading it per key block latency-bound (not measured); without it S carries Q's own BF16 rounding. The split kernel spills 110 VGPRs (the flash kernel spilled 46 before this). Decided by the user (2026-12-17): the served default for the all-BF16 models, klein 4B and klein 9B's BF16 file, which roughly doubles their step (23.8 s against 12.0 s a pass at 1024 px). The flag is set per model at load (`load` in `src/flux2_dit.cpp`): a model with any FP8 or NVFP4 linear keeps the one-part products, so dev and the NVFP4 file keep their results (the NVFP4 DiT check's output is unchanged, checked line for line). `FLUX2_BF16_SPLIT=0` gives the one-part products for comparison. Checks after the change: the klein 9B edit gates pass (0.40%, 7.3%, 6.0%); the klein 4B DiT check passes, but its oracle rounds the BF16 inputs, so its x_embedder moved from 1e-7 to 1.7e-3 and the output velocity from 8.6e-3 to 9.1e-3 (relative RMS); `t/78-flux2.t` passes (its edit subtests need a picture). Served 2026-12-17: `flux2-klein-9b` (the BF16 file, windowed) edits at `/v1/images/edits` and `/v1/images/jobs` (`%FLUX2_EDIT` in `bin/rocm-inference-server`). `t/83-flux2-9b-bf16-edit-server.t` 18 of 18: the edit is the picture's edit size (288 x 192), the job's bytes equal the synchronous edit's, and a 256 x 256 size gives 304 x 208; the picture for the prompt is a red minifigure with a HELLO sign (`ROCM_INFERENCE_TEST_OUT_DIR` keeps the PNG). `t/80` (NVFP4) 18 of 18 and `t/79` (klein 4B) 19 of 19 pass again; their BF16 refusal is now a 503 (not served). Web::Route and Minijinja come from the repository (`perl/Web-Route`, `perl-minijinja-xs`, on `PERL5LIB`), not from the system.
      - Reference choice (2026-12-16, two noises: the seed-0 noise A and the 1e-6 perturbed noise B; `tests/flux2_edit_verify` on each reference). 4B latents against f32: 2.58% (A), 4.30% (B); against the attention-matched reference (`a-qkvpt`): 9.39% (A), 1.76% (B). 4B image against f32: 1.59%, 2.57%; matched: 5.68%, 1.15%. The matched reference's own floor under B is 5.9% (latents) and 3.9% (image). The 9B NVFP4 against f32: latents 5.04%, 7.06%, image 3.21%, 5.51%; matched: latents 2.14%, 7.02%, image 1.6%, 9.43%. The matched reference does not give a smaller gap on these two noises: the spread across noises is as large as the difference between references, and the 4B means are lower against f32. The four-step bars (10%) hold on all four pairs. Decided (2026-12-16): f32 for both. The attention-matched references stay as a diagnostic (`--sampler-attn`).
      - Dev refuses an edit (400): the server's gate excludes it. Its transformer with the reference tokens is checked (2026-12-16): `tools/flux2_bfl_transformer_oracle.py --refs-h 4 --refs-w 4` (one double and one single block, an 8 x 8 noise grid, guidance 4, `/data/flux2-dev-ref/dit-edit-1-1`) against `tests/flux2_dit_verify`: every stage and the velocity pass, RMS 1.3e-3 to 4.3e-3 (bar 1e-2). The dev no-reference check (10) and the 4B check (13) still pass. The engine's dev edit path is in (2026-12-16): `f2dev_generate_edit` and `f2dev_job_begin_edit` (the klein edit's shape: the reference's VAE encode in pieces, then the sampler with the reference tokens). `tests/flux2_dev_edit_api_verify` (256 px, 2 steps) passes four plumbing checks: the whole edit runs, the pieces give its bytes, a grey reference changes the output, and the plain job gives `f2dev_generate`'s bytes. These are not accuracy checks: no dev edit sampler oracle exists. Not done, by the user's decision (2026-12-16): the full-depth sampler check (the 32B transformer does not fit a float32 CPU oracle: 128 GB against 124 GB of RAM), and the server gate (`%FLUX2_EDIT` still excludes dev, so its edit answers 400). The edit does not need a quantised dev (the FP8 file is 35.5 GB and runs). A quantised dev is NVFP4, not ROCmFP4: the engine already reads NVFP4 linears (klein 9B), so the writer is the only new code (2026-12-16). `tools/flux2_nvfp4_convert.cpp` (`convert`, `check`) writes `/data/flux2-dev-nvfp4/flux2_dev_nvfp4.safetensors` (22.8 GB): the 128 FP8 linears become NVFP4 in the BFL layout (the blocked scales, the high nibble first, `weight_scale_2` = amax / (6 * 448)); the 43 BF16 linears, the BF16 and F32 tensors are copied. `check` decodes the 128 linears against the FP8 weights: mean relative error 0.094, max 0.095, the same band as klein's file against its BF16 weights (0.095; the reader's validation), and all 299 copied tensors match. The engine loads it: `flux2_dev_run` at 256 px, 4 steps, seed 0 gives the FP8's fox, 15.7 RMS levels from the FP8 image. The noise floor at the same settings (the seed noise against the noise scaled by 1 + 1e-6, `dev_floor` in the scratch) is 0.5 for FP8 and 0.4 for NVFP4, so the 15.7 is the 4-bit weights, not the sampler. `tests/flux2_dit_verify` on the 1+1 dump: the block-0 attention (BF16 in both files) 3.5e-3, the feed-forward (NVFP4) 6.4e-2 against FP8's 4.2e-3, velocity 2.4e-2 against 2.0e-3. The NVFP4 sampler is 2.5x slower at this size (7.0 s a step against 2.75 s): `linear_fp4_mx` (`src/sd_device.cpp:726`) splits the activations into two BF16 parts for the WMMA kernel (a second product, about a quarter of its time); the rest was the 4-bit decode (see the speed bullet below). Full depth (2026-12-16; 1024 px, 50 steps, guidance 4, seed 0, the FP8 default `/data/flux2-dev-default/fox_1024_50.png` as the reference): the NVFP4 image is 8.25 RMS levels from it (max 198), against the FP8 floor at the same settings of 0.21 (max 5) (FP8 with the noise scaled by 1 + 1e-6, `/data/flux2-dev-nvfp4/floor1024_fp8_b.raw`). Both images are good: the same fox and pose, the same fur; the background differs (FP8 an abstract blue wash, NVFP4 snowy trees), so the 4-bit weights change the composition, not only the texture. The NVFP4 sampler is 46.0 s a step against FP8's 21.65 (2.1x; `fox_1024_50_nvfp4.png`, 2300 s in all). Decided by the user (2026-12-16): dev keeps the original's results, so this background change rules NVFP4 out as dev's default. Open: the server's memory figure for dev (71.4 GB counts the FP8 file; the NVFP4 set is about 58.7 GB with the text encoder). The edit's accuracy check against f32 is still missing for both files.
      - NVFP4 linear speed (2026-12-16). `qi_linear_fp4_wmma` (`src/sd_gpu.hip`) decoded each weight in its own E2M1 `switch` and E4M3 scale multiply, 32 inputs a thread per k tile: about 45% of the kernel's time on dev's six linear shapes; the second (lo) product was about 24%. The decode now takes each block scale once per tile and the E2M1 magnitude from a nibble table. Its output is bit-identical to the old kernel (0 of 680 million values differ on those shapes; `flux2_nvfp4_verify` passes; the dev stage log is unchanged; the 256 px fox PNG is byte-identical), and the kernel is 1.67x faster on those shapes. Dev at 1024 px: 28 s a step (was 46.0 s; FP8 21.65 s). The lo product stays: dropping it changes the activations' precision, which is the user's call.
      - Open.
      - Dev at its 50-step default (1024 x 1024, guidance 4, seed 0; the server's defaults) run on the engine by `flux2_dev_run` (2026-12-16; the same generate the server's job path steps through, but not over HTTP): 1082.4 s in all (open 71 s, text 3.6 s, 50 steps 1075 s at 21.65 s a step, decode 3.8 s); the PNG at `/data/flux2-dev-default/fox_1024_50.png` is a red fox in snow. The server path over HTTP is not run. At 256 px, 50 steps take 145.9 s (2.92 s a step, 2026-12-07); the 1305.7 s run of 2026-12-05 predates the FP8 matrix-unit linears (`cdde1c0`) and the BF16 flash attention (`c4876a4`).
      - **Dev's memory and its job start (2026-12-22).** A Turbo job through aicli stalled the server: 100 GB locked (dev's transformer, its text encoder locked for good since `ca4fb54`, the LoRA, about 25 GB of other models), no free block over 64 kB, compaction failing about 420 times a second, the page cache reclaimed in a loop; the text stage took 494 s inside the job's POST, so the server answered nothing meanwhile and aicli's 60 s start timeout failed the job, whose picture was made after all. Fixed: the text encoder is registered by the text stage and released after it (`SafeTensors::release_device`: unregister, munlock, MAP_FIXED remap; checked on the VAE: VmLck 328 MB to 0 and back, the GPU reads the same values before and after); the job starts on a thread (`f2dev_job_start`: the LoRA's load and the text stage; the server polls it, stage `preparing`; a cancel waits for the thread in the background). aicli: a start not answered in time is looked for in the service's job list (model, seed, made since the start) and followed (t/142). Run through aicli after the build (`ffc8e8d`, 2026-12-22): the Turbo job's POST answered in 209 ms, the text stage 15.5 s (the encoder registered, then released), 27 s a step, 251 s in all; 65 GB locked during the sampler (was 100), memory pressure about 0; the server answered meanwhile. A plain 50-step run after it (same prompt, seed and expand) gives the same picture as before the change (user-verified): the LoRA is not carried into a plain run, and the release does not change the text rows. The prompt expansion is out of the job's POST too (2026-12-22): the job waits (stage `expanding`) while its chat runs as a job of the expander's queue, `alone` (nothing else runs on the model meanwhile, so the caption is a single run's); `expand_seed` (a number, or `random`, reported in the job's options; 0 by default) picks the caption, the cache keys on it. Checked: the queued path and `chat()` give the same 327-character caption as the server's log for the cat prompt (seed 0), a local server answered the POST in 35 ms and `/v1/models` in 0.17 s during the expansion, and the klein 4B picture was byte-identical; seeds 7 and random gave other captions; aicli's `expand_seed` argument is sent, names the seed and the caption in its result (t/142). The next two dev runs through aicli had slow text stages (1182 s, then 432.7 s; the 50 steps their usual 22 s each). The main cause was outside the server: a local test server of the agent's own (klein 4B and the 4B chat model, about 20 GB locked) had been left running in the agent's container since 11:39; stopped at 12:42, after which MemAvailable went from 19 to 51 GB. A second cause, in the server, was fixed in `2d2e22e`: the job now starts right after its expansion, often while the chat model answers the next turn, so `make_room` could not unload that model and dev loaded short of its 74 GB anyway; dev's load now waits (up to 300 s, stage loading) for the busy model to be idle. Seen working on the second run: it waited 5 s, then unloaded the 4B (MemAvailable 78.9 GB). A redo with nothing of the agent's running (14:18, user-verified): the same picture (the same expansion seed, its caption from the cache), 1141.8 s in all, 50 steps in 1139 s; its text stage came from the cache, so a fresh one with nothing beside it is still to be seen. Turbo LoRA after it (14:41, user-checked): the same caption from the cache, 8 steps at about 26 s each, 215.9 s in all.
      - **Dev's text conditioning fixed (2026-12-21, `315ae90`).** The third text tap was layer 30's stream through the final RMSNorm; diffusers (40-layer encoder: hidden_states[30] is not the last entry) and ComfyUI (llama.py, explicit taps raw, final_layer_norm_intermediate False) both take it raw. The oracle (`tools/flux2_dev_text_oracle.py`) had the same assumption, so `flux2_mistral_verify` passed. That was the cause of dev's poor pictures (50 steps and Turbo alike); after the fix the user confirms a good picture through aicli. Checked against the public diffusers copy (`diffusers/FLUX.2-dev-bnb-4bit`, configs in `/data/flux2-dev-cfg`): the scheduler config (klein's, as assumed), the tokenizer (byte-identical to Mistral-Small-3.1's), the chat template and system message (the same rendering), the guidance (x1000) and the empirical mu all match. The oracle's dumps are made again (2026-12-22, `text-b` and `text-b64`, the raw third tap): `flux2_mistral_verify` ALL PASS (layer 30: RMS 2.21e-2 against the float64 noise 2.09e-2). The Turbo LoRA is applied as the file says (stage checks above).
      - **Flux_2-Turbo LoRA (2026-12-20, step 1 of 4).** `/comfyui/loras/Flux_2-Turbo-LoRA_comfyui.safetensors`: 170 modules, rank 256, BF16, no alpha (scale 1). `src/flux2_lora.{h,cpp}` maps each module to a dev tensor (122 whole-weight targets, 48 q/k/v row slices into the 16 fused qkv tensors); `tests/flux2_lora_plan_verify` checks it on the real files (OK). Step 2 (2026-12-20): the delta on the device, `flux2::lora_delta` (`sddev::linear_bf16` twice and `sddev::add`; no new kernel), checked by `tests/flux2_lora_delta_verify` against float64 (`to_q`: 1.4e-4 relative RMS; `single_blocks.0.linear2`: 5.1e-4; bar 1e-3). `DiT Options::lora` attaches the adapters to the layers (`attach_lora`: a diffusers q/k/v on its fused slice, `linear1` split into q, k, v, gate and value, the rest whole); `apply` adds the delta after each product. Step 3 (2026-12-20): the dev stage check with the LoRA against a float32 reference with the LoRA merged in (`tools/flux2_bfl_transformer_oracle.py --lora`, merged in the BFL layout before the diffusers conversion; `flux2_dit_verify REF WEIGHTS window LORA`). Depth 1 + 1 (`/data/flux2-dev-lora-ref/dit-1-1`, the LoRA moves the timestep embedding by 1.3%: every stage passes at the no-LoRA baseline's size) and depth 8 + 2 (`dit-8-2`, all eight double blocks: ALL PASS, output RMS 2.1e-3; the no-LoRA baseline at that depth gives the same 2.1e-3). The LoRA is applied as the file says. Step 4 (2026-12-20, partly run): the text stack is windowed in the dev API (`dev_mistral_stack(..., true)`, the text file not registered whole); the LoRA's tensors are windowed per block in the DiT (`lwin`, `lora_names`; the stage check at depth 1 + 1 still passes). The probe with the transformer whole and the LoRA windowed fails at single block 18 of the first step (`LoRA tensors (4) do not register`), after the text stage; without the LoRA the same probe runs. The transformer windowed (experiment, not committed) also fails in the pipeline without a message. Resolved 2026-12-20 by the host setting `amdgpu.no_system_mem_limit=1` (the SVM resident-limit refusal, ROCm/TheRock#9267): with the transformer whole and the LoRA windowed, the 256 px Turbo probe (8 steps, guidance 2.5, seed 0) completes in 45.1 s (5.64 s a step) and writes /data/flux2-turbo-out/probe-turbo.png; the 1024 px run (same prompt, seed 0, 8 steps, guidance 2.5, LoRA) gives a clear red fox in snow: 193.4 s (24.2 s a step, with the text stage and decode), /data/flux2-turbo-out/turbo-1024.png. The Turbo path works end to end. Server route (c5aea78): `--flux2-dev-lora` (optional; default the --zimage tree's loras/) and a `flux2-dev` request's `"turbo": true` on both routes (8 steps, guidance 2.5; refused without the LoRA or with steps/guidance). The Perl path gives the same 256 px image as the C probe. Image built (build-watch: done, exit 0, 15:31). Not yet run through the running server: that is the next check after serve.sh takes the new image. Earlier: the recipe: `flux2::DevRecipe` (sigmas, LoRA) through `DevGen`/`dev_generate`; `f2dev_lora_load` and `f2dev_generate_turbo_noise` (8 steps, guidance 2.5, fal's sigmas). `flux2_dev_run` takes the LoRA as an optional 12th argument. The run is blocked before the sampler: `f2dev_open` registers the transformer (35.5 GB) and the text encoder (35.6 GB) whole and then the VAE fails (`the VAE's registration failed`), also without the LoRA. Open decision: the dev pipeline's residency (whole registration of the transformer, or windowed as the stage check runs it). Next: the recipe (8 steps, guidance 2.5, the Turbo sigma list from the fal model card, not on disk).
      - The pre-tokenizer regex (open, minor): the FLUX.2 folder's tokenizer.json (public diffusers copy) is the same file as the one used, the one Mistral's Hub discussion #84 calls wrong; `tekken.json`'s fixes it. They differ on 29 of 331 stress prompts and none of the 12 FLUX prompts; FLUX.2 ships this one, so it stays. The chat template is settled (2026-12-21: FLUX.2's own `chat_template.jinja` renders the same text).
      - Klein's float path for bit-level parity with diffusers is tabled (see Tabled).
      - The klein 9B's stage bar for the BF16 file must be the measured floor, not 1e-2: the engine's image attention at the first double block is 6.3e-4 from float64 (the float32 oracle 4.6e-5). The 9B's tokenizer folder is not local (the oracle used Qwen3-8B's own).
      - The default memory margin with a chat model loaded beside the three klein models: not measured (`--models-margin 90` was).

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
    - Decode: 55 ms a token (2026-12-18; 77 before, and a 294-token page takes about 17 s now, 23 s before). The checkpoint's tensors
      are 8-byte aligned: 139 of the 252 decoder linears and the embedding start 8 bytes past a 16-byte boundary, so they missed the
      16-byte GEMV and took the scalar one (about 41 ms a token). `qi21_gemv1_bf16u` reads such rows 16 bytes a lane, with the
      skew's head and tail as 2-byte reads, split over four slices of the input when the rows are few
      (`tests/ocr_gemv_skew_verify`: RMS relative 1e-7 at every skew 0 to 7 and the four shapes). Its sums run in another order from
      the aligned kernel's, so the misaligned products changed bits: the test page's transcription is still the oracle's (LM, picture,
      C API and server checks pass), and the last row's logits stay at 2.04e-6 relative with the largest difference against
      transformers 4.82e-5 → 4.99e-5. The attention row kernel's loops are unrolled for their loads (9.3 → 6.5 ms a token; its adds
      keep their order). What is left: the gate and up products at about 145 GB/s (the LM head's kernel reaches about 200 GB/s), the
      q, k, v, o and down products (~16 ms), and attention (6.5 ms). Closed 2026-12-18 at 55 ms: the user chose no requantised weight path
      (the 40 ms that needed the weight bytes halved is dropped). The chunked one-row attention and the one-row products are dead ends
      (see Tried).
    - JPEG decodes with libjpeg-turbo (as PIL does). The describe answers on two showcase photos are close to transformers' but not
      identical: the JPEG pixel rows differ from the oracle's in 0.24% of values (up to 2 levels, the resize's arithmetic). Every JPEG
      consumer uses libjpeg now; not re-checked there.

21. **A download script to recreate `/models`: `tools/models/rebuild-models.pl` (2026-12-17).** It rebuilds what the server serves under
    `MODELS_DIR` from its manifest's sources, with `rocm-convert`, and writes only under `--stage` (default `/data/models-rebuild`), never
    `/models`. Commands: `list` (the manifest against `MODELS_DIR`), `fetch` (resumable curl; the size checked, and the hub's SHA-256 where
    the tree gives one; a gated repository (401 or 403) is reported as gated and left out), `build` (`rocm-convert --mmproj` for a tower,
    `rocm-convert [opts] DIR OUT [TYPE]` for a `convert` entry, a copy for a `local` one), `compare` (size; `--sha`; `tests/mmproj_verify.py`
    for towers). The tower source reads the visual tensors by byte range, as `tools/mmproj/fetch_vision.py` did, which it replaces (the
    Python file is removed). Tested (2026-12-17): the Qwen3.5-4B-Base tower is byte-identical to `/models/Qwen3.5-4B-ROCMFP4.mmproj.gguf`
    (SHA-256 equal; `mmproj_verify` passes); an interrupted fetch of `unsloth/Qwen3-0.6B-GGUF` resumes and matches by SHA-256; a wrong
    SHA-256 is refused and its part removed; the 0.8B tower is a local copy (equal); the 35B-A3B, 27B and Flash-Next towers rebuild byte-identical too (SHA-256 equal to `/models`, `mmproj_verify` passes). Open: the chat GGUFs have `none` sources (the bases are
    in their GGUF metadata; the conversion recipe is not recorded, and the ROCmFP4 chat files are not the default recipe, so they cannot be
    rebuilt byte for byte); the embeddinggemma file is not ggml-org's; the directories are listed, not built; `GLM-5.3-Flash-FAST` (deleted
    2026-12-05) is left out; the `convert` path has no entry yet, so it is untested. The first `fetch` of a big tower takes about a minute
    (the visual ranges are 0.67 to 0.92 GB of the shards, read from 2 to 3 of each repository's shards in a minute or two).
    - Inventory of `/mnt/data3/models` (= `/models`) on 2026-12-02, which the script must cover:
      - Chat GGUFs: `GLM-5.3-Flash-FAST`, `Qwen3.8-Flash-Next-Q4_0_ROCMFP4_FAST-PLE_Q8_0`, `Qwen3.8-27B-Q4_0_ROCMFP4_FAST`,
        `Qwen3.6-35B-A3B-ROCMFP4`, `Qwen3.5-4B-ROCMFP4`, `Qwen3.5-0.8B-UD-Q8_K_XL`, `Qwen3-0.6B-Q8_0`, `gemma-4-26B-A4B-it-Q4_0_ROCMFP4`,
        `embeddinggemma-300M-Q8_0`. Their source checkpoints and conversion options are not recorded in the repository: writing them down
        is the first step.
      - Vision towers (`NAME.mmproj.gguf` beside the chat GGUF; five of them, and Gemma's from the official checkpoint (item 26): four come from the tower source on Qwen/Qwen3.5-4B-Base,
        Qwen/Qwen3.6-35B-A3B, Qwen/Qwen3.8-27B and Qwen/Qwen3.8-Flash-Next, then `rocm-convert --mmproj`; the 0.8B's is a copy of
        `/data/vision-ref/q35-0.8b-mmproj.gguf`.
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

22. **Live speech recognition (Nemotron speech streaming, `nvidia/nemotron-speech-streaming-en-0.6b`, English).** Words appear as they are spoken, and a revision tier corrects the words already shown. Served with `--nemotron FILE.gguf` (run.sh: `NEMOTRON_FILE`); the aicli web mic streams into the message box.

   Decisions. English first. The NVIDIA Open Model License is accepted. The transport is our own HTTP stream with SSE, not LiveKit. The right context is R=1 (160 ms lookahead), the default for now (2026-12-09). The revision window is 32 s (400 encoder frames): on the joined 63.5 s long-form, merged WER is 4.6% at 32 s against 5.9% at 13 s. The plug-in interface (2026-12-07): open a stream with its model, feed PCM, poll events; a model is its converter arch, host model, device path and tokenizer. The 40-locale successor (`nvidia/nemotron-3.5-asr-streaming-0.6b`) needs a converter arch and a host model, nothing above them, and comes after the English path works.

   The successor (2026-12-09, en-US first; the GGUF is `/data/nemotron-asr/nemotron-3.5-asr-streaming-0.6b.f32.gguf`): the same arch `nemotron_asr`, with the language prompt in the GGUF (`prompt_projector.*`, `nemotron_asr.n_prompts`, `default_prompt`, `prompt_locales`/`prompt_ids`; the English GGUF has none). The host reads the vocabulary (13088, blank 13087), the left context (`sliding_window` - 1 = 56) and the prompt table from the GGUF; the device encoder takes the left context too. `nemotron_session_set_prompt` sets a session's language, and `POST /v1/audio/streams` takes `language` (2026-12-10): a locale the model takes (`auto` is the default, and the successor's), refused with 400 and the list otherwise (the English model takes en or auto, and its streams have no language); the stream's look-ahead defaults to 3 on the successor (its checkpoint's) and stays 1 on the English model. Checked: `t/78-nemotron-stream.t` (42 tests) and `t/79-nemotron-server.t` (124) pass on the successor, and the English model passes both (38, 118); a live en-US stream of clip00 at R=3 gives the oracle's text. Checked on clip00: the offline encoder and the fused features (`fused.npy`) agree with the oracle to about 1e-6 relative, the offline transcript equals HF's, the device and host encoders agree on clips 00, 02 and the joined long-form, and each streamed chunk's mel and encoder match at R=0, 3, 6 and 13. The streamed text: HF's `TextIteratorStreamer` dropped a letter ("midle" for "middle"); its token ids decode to "middle" and our session emits the same 45 ids. The oracle now takes each stream's text from the decode of its ids (`stream_r<R>.json` "text"; the streamer's pieces stay as "streamer_text"). All ten L0 clips' en-US references are regenerated (right contexts 0, 3, 6, 13), and `tests/nemotron_stream_verify <gguf> <clip> <oracle dir> en-US` passes on clip00 at R=0, 3, 6 and 13. The 10-clip L0 WER on the regenerated references: pooled 5.3% offline, 5.3% at R=0, 5.3% at R=3, 5.9% at R=6, 5.3% at R=13 (152 words; the streamer's own text had given 7.9%, 7.9%, 8.6%, 7.9%). The 30B transcribe model is a later item (Tabled).

   Built and checked. L0: the reference and the licence (ten LibriSpeech clips, `tools/`). L1: the converter (`nemotron_asr`) and the host model. L2: the session in the C API, the Perl stream class, and `/v1/audio/streams` (PCM pieces, SSE events, `revise` 0 or 2 to 60 s). L3: the device encoder, the default with a GPU; no launch over 50 ms. L4: the revision tier (a revision every 2 s of audio, on the device's offline pass). L5: word events (`word`, `word_removed`, tentative and final). On the ten clips, R=1 against R=0: live WER 8.6% against 7.0%, merged 7.2% at both, churn 5.0% against 6.2%. The live endpoint runs on the served image; the web mic is in aicli (`cb8c01a`, send on mic stop `6bf2b77`), and the user tested it on 2026-12-09.

   Open.
   - **Fallback recognizer for the legacy path** (`/voice`, and the web mic without live streams): FLM through `AI_ASR_FILE_URL` (decided 2026-12-09; aicli `acd05dd`). The live streams stay on `AI_ASR_URL`. Not yet run against a live FLM: the host needs the `flm` service up and `AI_ASR_FILE_URL` in the broker's `.env`. `run.sh` is unchanged (a `--whisper` on the server was not chosen).
   - **Revision stall (measured 2026-12-10, in-process, 55 s of clips at real-time pace).** A revision re-encodes the whole trailing window every 2 s of audio, so its cost grows with the window. Words shown after their audio (mean / p95) and the output done after the audio: no revision 0.22 s / 0.33 s, done 0.08 s; 8 s 0.62 s / 2.3 s, done 0.5 s; 16 s 0.76 s / 2.7 s, done 1.1 s; 32 s 2.4 to 2.8 s / 6.8 to 7.8 s, done 9.4 s (the server falls behind as speech runs on). The web mic's window is now 8 s (aicli `ff40e60`). Word error rate on the ten clips (152 words, look-ahead 3): none 5.3%, 8 s 4.6%, 16 s 4.6%, 32 s 5.3%; one word is the difference between most of these, so the choice is tentative. Look-ahead 0 without revision shows words 0.05 s after their audio (the successor's accuracy at 0 is not measured here). The device encoder is the one in use (NEMOTRON_DEVICE=cpu finished 8 s behind on a 10 s clip). Open: the browser → aicli hops (each request a new connection; the page polls every 250 ms) are not measured.
   - **Web mic limits.** The box is read-only while the mic is on, and tentative words are not greyed there. The served English model takes en or auto; the account's speech language goes with each stream (aicli `05eb53f`, 2026-12-10), so another language is refused there with a message. On the successor the mic's language is conditioned. Stopping waits up to 20 s for the last words.
   - **The 40-locale successor:** en-US is served live (`language`). The other 39 locales are not checked on any clip. The web mic sends the account's speech language with each stream (aicli `05eb53f`, 2026-12-10), and a served successor takes it.
   - Minor: the idle sweep of streams runs only when a stream opens; resampling is linear for rates that are not whole multiples of 16 kHz.
   - **Later:** the CLI's live input (see Tabled). `/voice` in the CLI still records the whole file before it sends.
23. **Job and queue persistence across restarts (all job kinds; planned, not started).** Image, audio, 3D, OCR, transcription and
    MiniMax jobs, and the device queue, are in memory today: a restart of `rocm-inference` (or of the aicli broker) drops them. Planned
    in Perl, all of it: `bin/rocm-inference-server` and the broker code (the XS and engine stay C++/HIP and hold no queue state).
    - The server writes each job record under `--jobs DIR/<kind>/<account>/<id>.json` (model, kind, options, prompt, input path, the
      submission time and status), as the 3D jobs already do under `--jobs DIR/3d`. On start it reloads the queued jobs in their order,
      with their original submission time, so the 30 minute limit (`--image-queue-wait`) keeps counting from submission. A job that was
      running becomes `interrupted`, since its sampler state is lost.
    - Per account: the store is keyed by the account, one directory each; a record is served only to its own account (`img_of` checks it
      today). The owner written to disk is the verified JWT `acct` claim (the account's uuid) once the harness login reaches this server
      (item 15 i); until then it is the `X-Remote-User` header that nginx sets, and only as good as the proxy.
    - Federation: rocm-inference and aicli keep separate account namespaces, not federated yet. The broker stores each server job id with
      the account that submitted it, and resumes only its own jobs; a 404 from the server means the job is gone. Changes to `aicli.git`
      need the user's approval first.
    - Open decisions: the `--jobs` setting in the deployment (without it nothing is written), whether audio jobs persist (they do under
      this plan), the account key (the `acct` uuid or the header string), retention of finished jobs (`IMG_KEEP` 32 today), and whether a
      restart re-runs a `failed` job.

24. **Picture turns in aicli (closed 2026-12-19: not reproduced on Gemma; the loop was measured on qwen4 on 2026-12-18).** The server log of 2026-12-19 has five picture turns, all on gemma-4-26B-A4B-it-Q4_0_ROCMFP4: each ended after at most two requests (one tool round, then `stop`), so no cap is needed for now. Reopen if qwen4 serves picture turns again and the loop comes back.
    The earlier note follows. A turn with a picture leaves out the `image`, `ocr` and `convert` tools
    (aicli a2d1033, 6c8424b, 3aa7539, 090a965) and the note says the picture is shown as it is. `generate_image` attaches its PNG to the
    next message (6f9a545), so the model needs no `image` call. Measured 2026-12-18 (server log): the picture turns still end in
    `tool_calls`, in a loop of about six requests, each about 1,000 tokens longer; the tool is not in the server log. `search` and
    `fetch` are the likely loop tools (not confirmed in the aicli transcript). Open: a cap of about three tool rounds on a picture turn,
    then `tool_choice: none` for the answer. A follow-up tool stays allowed inside the cap. Check: a picture request ends in `stop`, with
    the picture at its original bytes (1324x1949 at 217147 bytes for the test picture).
25. **Vision model choice (open: which reader serves picture turns).** qwen4 (`qwen4-35b-a3b`) reads pictures with its own tower
    (`qwen4-35b-a3b.mmproj.gguf`, projection 2048, the model's width; it loads with no warning, 2026-12-18). All 25 picture requests since
    2026-12-18 20:30 went to it. The user asked whether qwen4 is good enough at vision. Candidates on disk with a tower: Qwen3.8-27B
    (`Qwen3.8-27B-Q4_0_ROCMFP4_FAST`), Qwen3.6-35B-A3B, Qwen3.8-Flash-Next, Qwen3.5-4B (the current fallback) and Qwen3.5-0.8B. The 27B's
    tower has no picture request in the server log yet, so it is unverified. Third-party rankings put Qwen3.8 27B at the top of
    open-weight vision (Roboflow, 69.5%); they disagree with each other, so the test is on our own pictures. Open: the same picture and
    question on qwen4, the 27B, the 35B-A3B and the 4B (`AI_VISION_MODEL` for each run, no code change); compare the answers and the
    prefill time in the log; then set the wrapper (`AI_MODEL` for the chat, `AI_VISION_MODEL` for pictures, no `AI_VISION=1`), and
    redeploy with `./serve.sh` on the host.
26. **Gemma 4 vision (started 2026-12-18; served 2026-12-19).** The engine has the whole path: the tower is read from the
    official checkpoint (`/workspace1/gemma-4-26B-A4B-it`, its safetensors shard) and from the mmproj GGUF
    (`rocm-convert --mmproj`, arch `gemma4_vision`, all 356 tensors bit for bit: `build/gemma4_mmproj_check`). The host
    reference passes its 30 stages against transformers (`build/gemma4_vision_verify`), the device tower passes the same
    (`GEMMA4_VERIFY_DEVICE=1`, about 0.8 s per picture), and the preprocessing matches the processor (1 level of 255 at most).
    The image block is attended whole (`attention_opts.img_span`), and `build/gemma4_image_verify` matches the transformers
    text reference (16 of 16 greedy tokens). The Perl route is in: `image_prompt_gemma` expands `<|image|>` into the image
    block and calls `set_mm` (no M-RoPE). The server serves it: `gemma-4-26B-A4B-it-Q4_0_ROCMFP4` takes pictures with
    `NAME.mmproj.gguf` in /models (copied 2026-12-19, the user's approval), and the 2026-12-19 log shows a three-picture request
    through its tower.
    Resolution (2026-12-19): the 348 x 512 pictures and the 1324 x 1949 ones (217 to 282 KB each) both went through the Gemma
    path; the high-resolution set answered and ended `stop` (the user's check: the model finds it is a step-up). Gemma's processor
    scales every picture to its soft-token budget, so pixels above that budget add nothing; the upload path does not shrink
    (`upload_pictures`, 20 MB cap), and no shrink of uploads is needed for these sizes.
    Closed (2026-12-19): the answer quality on the user's pictures (the high-resolution set gets a correct reply).
    Open (low priority): the greedy text on the BF16 vase picture diverges from transformers after "motifs"; the processor's own
    rows differ by 6e-4, and 1238 random one-level pixel flips move the soft tokens by up to 1.8, so the pixel rounding decides it,
    not the tower.

## Audio, vision and image: what is open per feature

| Feature | Open |
|---|---|
| **Speech output** (`/v1/audio/speech`, Qwen3-TTS 0.6B) | Pieces do not share prosody (decided: kept); a streamed WAV's header is not a finished file; the sampled frames are not torch's (its generator); one request at a time per talker |
| **Speech input** (`/v1/audio/transcriptions`, Whisper tiny) | The cut between windows is a pause, not a timestamp; languages other than English are checked only on the token table (plus one French clip); the GPU path (the host runs it: about 0.4 s for the encoder per window) |
| **Speech input, large-v3-turbo** (not started: [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)) | Only Whisper tiny is served today. Open: converting the large-v3-turbo weights (not checked yet), checking its encoder and decoder against the reference, and its speed (not measured) |
| **Speech recognition, VibeVoice-ASR** (not started: [microsoft/VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR)) | No VibeVoice path in the engine yet. Open: its weights' format and conversion (not checked), its architecture against a reference, and its speed (not measured) |
| **Speech input, live** (item 22: [Nemotron speech streaming, `nvidia/nemotron-speech-streaming-en-0.6b`](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)) | English only. Served; the web mic streams into the message box. Open: FLM as the legacy fallback (`AI_ASR_FILE_URL`, not yet run against a live FLM), the revision stall (about 1 s a revision at the 32 s window), the web mic's limits (item 22). The CLI's live input is later (Tabled). The checkpoint is on this host at `/data/hf/nemotron-speech-streaming-en-0.6b` |
| **Speech model, s2-pro** (not started: [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro)) | No path in the engine yet. Open: its weights' format and conversion (not checked), its architecture against a reference, and its speed (not measured) |
| **Text to audio, AudioLDM 2** | An audio job since 2026-12-07 (▶ Next 5); one clip on the device at a time (39.9 s for 5 s at 100 steps); only that setting is checked against diffusers; the T5 tokenizer is the engine's own unigram Viterbi, not SentencePiece |
| **Vision** (`image_url` in chat) | The tower runs on the GPU (`vision_encode_device`, `src/vision_gpu.cpp`); the host reference is kept for checks (`build/vision_gpu_verify`). Attention is the tensor-core kernel `attn_wmma_d64` (relative error 1e-3 on the output; threshold 2e-3). Warm: 4096 patches 1.2 s; 47524 patches (a 12 MP photo at native size) 81 s, 70 s of it attention; the linears are FP32 (about 1.3 TFLOPS). The 4B is checked only against the host reference, not transformers; the store does not share image sequences. On the deployed service (2026-12-01) no served model lists `vision`, and the data-URL form and a vision answer are not checked there |
| **Vision: picture turns, model choice, Gemma 4** | Items 24, 25 and 26 (the open parts); qwen4 is the reader now |
| **sd-turbo** | One image at a time; the seeded noise is not torch's; only the one-step sampler |
| **MiniMax-H3-Image** | Item 7 |
| **Z-Image-Turbo, Qwen-Image, TRELLIS.2** | Items 17, 16, 15 |
| **OCR** (`POST /v1/ocr`, Nanonets-OCR2-3B) | Decode 55 ms a token (2026-12-18, from 77; item 20); the pixels within one 8-bit level of torch's; a cap of 8192 patches |
| **FLUX.2 klein 4B and 9B, dev** (`/v1/images/generations`, `/v1/images/jobs`) | Served and on the jobs path; the open part is item 18 and ▶ Next 4 |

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
- **Qwen3.6-35B:** the full regression's perplexity baselines are not recorded (Open items 5, retired). The MoE decode streams its experts at about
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
- Qwen4-35B-A3B (2026-12-06): `qsa_attn_part` is arithmetic-bound (3.2 s of a 32k prefill). Its two products on the matrix units would change the rounding (fp16 operands; split precision keeps fp32-level error).
- Qwen4 decode fusions, not built. Their upper bounds (the trace's kernel time plus its gap, the consumer's added cost counted as zero): `swiglu` into `moe_combine` 2.5% of a token; `deltanet_norm` into `deltanet_rule` 1.0%; `hc_norm` into the hyper-connection down matvec 3.9%; `hc_mix` into the up matvec 2.6%. A fused `hc_norm` and `hc_mix` per token removes 34% of their bytes.
- Qwen4 measured ceilings (2026-12-06, a scratch benchmark not kept): streaming read 242.9 GB/s, FP32 FMA 18.6 TFLOP/s, fp16 WMMA 50.8 TFLOP/s. Decode moves 2.3 GB a token at about 61 tok/s (140 GB/s, 58% of streaming).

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

- 2026-12-18: Z-Image-Turbo's 1024 check has a pass mark of 27 dB PSNR against the diffusers reference (`tests/zimage_1024_verify`,
  nine steps; the run is 27.45 dB today). The gap to diffusers is not traced; a higher mark is a fidelity goal for later.
- 2026-12-18: the Qwen-Image 1 VAE is not worth optimizing for now (the user, after the measurement in item 16: the middle attention is
  2.3% of the 5.55 s decode at 1024, the convolutions 93%; the convolutions are the target if it is ever worked on).
- 2026-12-15: float64 stays on the oracles only (`--float64` in `tools/flux2_bfl_transformer_oracle.py`, the conditioning floor: the
  float32 oracle is 2.4% from float64 at the BF16 9B's output). The engine has no float64 path. One can be built if it is ever needed
  (a host reference like `src/zimage_dit.cpp`, or double kernels for a check), but it is to be steered away from: it cannot be served in a
  usable fashion here, a host path must hold the 9B model in double (about 72 GB), and FP64 on the GPU is far slower than FP32 (its rate
  is not measured here). The user's call.
- 2026-12-13: qwen4-35b-a3b with thinking off and tools offered rarely calls a tool (1 of 8 seeds for a weather question, against 8 of 8
  at `low`; its template matches the checkpoint's encoder byte for byte): the model's behaviour, accepted ("acceptable"); `low` is the
  setting for tool use. The date is no longer in aicli's system prompt (the `datetime` tool gives it; aicli `76357ec` drops the old line
  from stored sessions).
- 2026-12-09: the 30B transcribe model (`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`, offline, for the file route) is a later item (Tabled). The 40-locale streaming successor comes first.
- 2026-12-09: speech output stays Qwen3-TTS (`/v1/audio/speech`); no non-model fallback voice (the user: "the Qwen3-TTS voice is nice, keep it that way").
- 2026-12-09: live speech: R=1 (160 ms lookahead) is the default right context, for now. The CLI's live input is later (Tabled). The legacy `/voice` fallback is FLM through `AI_ASR_FILE_URL` on the broker (aicli `acd05dd`); `run.sh` is unchanged.
- 2026-12-07: Qwen4-35B-A3B is finished. The points open at its bring-up are accepted as they stand: the numerics (the logits at 2,314 tokens miss the approved bar by 0.0007; MoE gating, DeltaNet sigmoid gate and layer-2 PLE table are unchecked, with no PyTorch reference, so the fork's graph is the oracle); speculative decoding (the draft head runs only with `--draft` or `ROCM_DRAFT`, one draft is the best measured, the adaptive floor is one for Qwen4 since 2026-12-07 (the other qwen4exp models keep two), and expert sharing across verify tokens stays off; the server sets one draft a pass for this model, by a host rule, 2026-12-07); and the MTP head stays dense attention. The record is under "Finished: Qwen4-35B-A3B".

- 2026-12-07: a chat request during a qwen-image or FLUX.2 job is slowed, not held (the image takes the GPU; there is no queue): normal, the user's call.
- 2026-12-07: the deployed service check passed (the user's live run; Open items 1 is retired).
- 2026-12-07: `make regress-full` is retired (Open items 5; the user's call).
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
- 2026-12-18: the OCR decode closes at 55 ms a token (item 20); no requantised weight path for the OCR model (the user's decision).
- 2026-11-30: the OCR decode stays at 77 ms a token (item 20; superseded 2026-12-18).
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

## Future support models

Models to support later, named by the user. None is started: each needs its architecture, its chat template and its licence
checked, and a reference (an oracle) before a device path is served.

- **TranslateGemma 27B** (`google/translategemma-27b-it`, added 2026-12-15): a translation model from Google's Gemma line. Not
  checked yet: the architecture (it is named as a Gemma model), the chat template, the licence terms of the weights, and the
  size against the memory budget (27 B parameters: about 54 GB in BF16, by arithmetic).
- **MedGemma** (added 2026-12-15, no link given): Google's medical models in the Gemma line. The variant and its size are not
  chosen; the user has to name the one to support.

## Tabled

- FLUX.2 dev speed (2026-12-16, "let's table this"). The served FP8 path is unchanged at 21.65 s a step at 1024 px. NVFP4 is at 28 s a step after the decode fix (`09fcf58`), and it is not dev's default: dev keeps the original's results. If picked up again: the edit's accuracy check against f32 for both dev files, and whether the NVFP4 path's second product (activation precision) changes, which is the user's decision.
- The CLI's live input (2026-12-09, "later"): `/voice` records the whole file before it sends. The web mic streams (item 22).
- NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`, 2026-12-09, "later"): an offline speech LLM
  (34B total, 4.3B active, 40 languages, up to one hour; the card says it is not a streaming service), for the file route (`/voice`,
  the `transcribe` tool, `AI_ASR_FILE_URL`). It needs the audio encoder (32 layers, 1280 wide, RoPE, QK norm, 8x subsampling, 30 s
  chunks), the audio projector, the `nemotron3p5` prompt format, and the NemotronH backbone (the engine runs `nemotron_h_moe`; its
  Mamba-2 shape check is unverified). BF16 is about 67 GB, past the 58 GB of file mmap tested on 2026-12-03, so FP8 (about 34 GB) or
  NVFP4 (about 18 GB) is the first target. Not downloaded; OpenMDW-1.1.
- GLM-5.3-Flash speed work (see above).
- GLM-5.3-Flash's CPU KV store and CPU measurement (dropped 2026-12-06). The open points were: the memory check counts the 171 GB file and
  the KV for the context (the CPU pass pages the file, so the count is wrong for this mode); the GPU pass refuses a store, and its
  divergence restart is unverified (its KDA state is not rewound); DeepSeek's store is not started; a 10k-token prompt at every 512
  tokens is about 2.9 GB of snapshots (`--store-max` or a larger disk first).
- qwen-image-1's speed (the DiT pass; dropped 2026-12-06, ▶ Next 1).
- Older architectures: gpt-oss, deepseek2, glm4, phi3, gemma2 / gemma3, Mistral.
- The ROCmFP4_FAST WMMA kernel work ("move on, table this for now", 2026-11-04).
- A CPAN release of ROCm::Inference, Minijinja and Web::Route (the Docker image builds them from source).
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
- Qwen4 MTP verify, expert sharing (2026-12-06): `QMATVEC_EXPERT_SHARED=1` reads each expert once across a verify's tokens. Bit-identical (`expert_share_verify` 48 of 48) but slower: arch 1 draft 59.4 against 62.5, 3 drafts 43.0 against 46.1; code 1 draft 64.1 against 67.7. The owner kernel takes 241 VGPRs against 154 for the per-entry kernel (5 waves a SIMD against 9); capping it at two entries failed the verifier (23 of 24 rocmfp4 cases). Off.
- Qwen4 adaptive draft floor of two (2026-12-07): the rule kept two drafts on nearly every pass and lost to one draft on both prompts (prose 57.1 tok/s adaptive against 62.0 at one draft; code 62.7 against 67.6, with a first code run of 36.1 under GPU contention). The floor is one for Qwen4.
- Qwen4 `qsa_attn_part` (2026-12-06, 8K): removing the query loads saved 44 ms, the value multiply-adds 206 ms and the score multiply-adds 261 ms, of 663 ms, so the kernel is arithmetic-bound, not memory-bound. Sharing one selection across each group of 8 rows saved 12%. A chunk past its row's count now returns early (bit-identical, within the ~8% run-to-run noise, no measured gain). Chunk-major launch order cut DRAM fetch by 14% with no change in time.
- Qwen4 decode (2026-12-06): 16-byte loads for the quads (no change); the input staged in LDS for the plain matvecs (ROCmFP4 171 to 165 GB/s); the decode arithmetic removed (+3%, so not ALU-bound).
- FLUX.2 klein 9B NVFP4 with a 256-token tile for the narrow inputs (2026-12-07): faster per linear (the first layer at 4608 tokens 131 to 140 ms against 170), but slower in the full step, 15.1 to 15.5 s a step against 13.3 to 13.6 on the 128-token tile. Reverted; the cause is not measured.
- FLUX.2 dev on the int8 path (2026-12-16; ROCmFP4's iu8 matmul at dev's shapes, the Q8_0 activations quantized inside the timing): 0.96 to 1.83x the FP8 linear's time and about the NVFP4 kernel's. This chip's int8 WMMA peak (53.5 TOPS) is the same as its BF16 one (54 TFLOPS), so int8 has no matrix advantage here, and the int8 path would change dev's results. Not a speed route for dev.
