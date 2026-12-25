# Project Plan: rocm-hip (Strix Halo, gfx1151)

State as of 2026-12-22. This file holds open work only: the next steps, the open items with what is known about them, the leads, the
decisions that still matter, and the measured dead ends. Finished work is in git (the commits name what was checked) and in
ARCHITECTURE.md (how it is built). The file before the 2026-12-22 pruning is at `31df996`, before the 2026-12-07 pruning at `6acecb0`.
Item numbers are kept from those files, because code comments cite them; numbers of closed items are not reused.

How the work runs: each open item is a package with its check. The main session briefs it, reviews the commit, reruns the check on
`main`, commits, pushes, and (AGENTS.md) touches `.build-trigger` when the image needs a build. Timing packages run alone on the
machine, and the agent's own test servers are stopped (by PID) before the user tests.

## ▶ Next

Refreshed 2026-12-24. Each item names its open part only.

1. **Decision open: klein 9B's (and 4B's) fast matrix products.** Their linears need FP32 outputs (two-part BF16), where the same-bits rule keeps
   hipBLASLt's first candidate at about 5.5 TFLOPS: 24 of a 27 s pass at 1024 x 1024 (attention 1.6 s; `build/flux2_step_time 64 64 1 whole` with
   `SD_TIME=1`). The best candidate per shape gives 11.1 s a pass (`SD_BLT_CALIBRATE=1`), with the same error against float64 (real weights, 4122
   tokens: 9.6e-6 both for 4096 x 4096, 4.3e-5 and 4.4e-5 for in 16384). It would be chosen by a fixed table (as `src/blt_calib.h`), not by timing, so a
   seed keeps giving one picture; but that picture differs in rounding from today's. The edit gates (458 tokens) do not reach these products
   (T >= 1024): a float32 check at 1024 x 1024 is part of the work.
2. **The GGUF lock window: not worth building now** (looked at 2026-12-24). A GGUF's pages are locked only after the read-ahead, unlike
   the safetensors reader's (`weights_lock_ahead`). In the log's 89 loads the part after the read is 2.2 s in the median. The worst, 422 s
   (a 9B with 13.7 GB available, 2026-12-23), is a load `room_for` now refuses or holds back; the worst since that is 10.0 s, and the
   four since `go_small` reads without compaction are 0.6 to 2.1 s. Its cost: `make_room` runs again after the read and would count the
   model twice (locked pages leave MemAvailable), so it would unload other models for nothing unless the server learns what is locked.
   Take it up if a `load` line shows many seconds after a `read-ahead` line again with enough memory available.
3. **Vision** (items 25, 26): compare the picture readers on our pictures (qwen4, Qwen3.8-27B, Qwen3.6-35B-A3B, Gemma 4 26B, the 4B) and
   set the wrapper's `AI_VISION_MODEL`; Gemma 4's greedy text divergence on the vase picture (low priority).
4. **Live speech** (item 22): the browser checks (`tools/ui-check/live-mic.js`, the per-recording socket, the "N s behind" line) and the
   `/voice` fallback against a live FLM. Both need the user's browser or host.

## Status in brief

- **Engine:** qwen2, qwen3, qwen3moe, qwen35 / qwen35moe, qwen4exp (Qwen3.8-Flash-Next, Qwen4-35B-A3B with QSA sparse attention and an
  MTP draft head), gemma4 (with its vision tower), gemma-embedding, nemotron_h_moe, llama and glm5-next (experts paged from disk, the
  CPU pass with a block store), from zero-copy GGUF mappings on the UMA.
- **Images, audio, 3D:** sd-turbo; Z-Image-Turbo (17); Qwen-Image 2.1 and 1 (16); FLUX.2 klein 4B, klein 9B (NVFP4 and BF16) and dev
  with the Turbo LoRA (18); MiniMax-H3-Image (7); AudioLDM 2; Qwen3-TTS; Whisper tiny; Nemotron live speech (22); vision towers for
  chat models; TRELLIS.2 image to 3D with BiRefNet (15); Nanonets-OCR2-3B (20). All image and audio models run as jobs
  (`/v1/images/jobs`, `/v1/audio/jobs`), by stage, the server answering between rounds.
- **Prompt expansion** (`--expander`, Qwen3.5-4B): a job's expansion runs out of its request, alone on the expander's queue, seeded by
  `expand_seed` (0 by default, a number or `random`); the captions are cached per prompt and seed.
- **Surfaces:** the C API (`libinference.so`), the Perl XS module ROCm::Inference, `rocm-inference-server` (OpenAI-compatible; one
  process for every model kind, LRU eviction under the memory check), `bin/rocm-convert`, and the AI harness (`./aicli.git`) with a
  tool per generator.
- **Deployment:** the image is built from GitHub `main` (`.build-trigger`, `build-watch.log`). Last build 2026-12-22 21:12 (exit 0)
  from `845257e`; aicli last deployed 2026-12-23 10:33 (`5722ebb`).
- **Tests:** the rocm-hip suite (`prove -I lib -I blib/arch`, 44 files, 1571 tests) passed on 2026-12-07; later runs are per area and
  named in the commits. `make regress` (quick tier) last passed 2026-11-16. aicli: `t/142`, `t/146`, `t/162` pass (2026-12-22); the
  full aicli suite has failures that fail the same at HEAD (t/60, 90, 95, 117, 124, 127, 134, 160, 186, 192, 194, 198, 201), and t/100,
  t/166 and t/102 do not run in this container. `t/13-load-steps.t` check 17 (io_uring with 20 ms pieces: progress 0.000 after the
  step that takes the piece) fails the same without the huge-page watch (2026-12-22, Qwen3-0.6B); `t/65-readahead.t` passes.

## Open items

6. **ComfyUI backend: the component API and the node package.** On hold until the engine supports the models; see "ComfyUI".

7. **MiniMax-H3-Image** (served as `minimax-h3-image`, a job; the exact path is the default, the fast linears an option). Open:
   - Fidelity against the released pipeline: the timestep convention (t = 1 - sigma) and the PDD heads' role. The engine's arithmetic is
     checked (the reference chain matches); whether the released model is reproduced is not. The step where the exact and fast images
     start to differ is not measured (`build/mm_pipe_verify` with `MM_FAST` 0 or 1 renders one).
   - FP8 as a weight type: not measured (no FP8 weight writer). DiT drift from block 30 against the fp32 chain: not chased.
   - The 27B expander (the card's PE is a Qwen3.8-27B fine-tune, NVFP4 safetensors that `rocm-convert` does not read): not run.
   - The released edit mode (`edit.py`, reference images): not started.
   - The first 504 of 2026-12-02 (10:13Z) is unexplained (the later ones were nginx's `proxy_send_timeout`, fixed).
   - Cost: a 1024 request renders on the 2048 x 2048 canvas, as the release does; a new prompt loads the text encoder (about 18 s) and
     opens the DiT (about 20 s; 66 GB pinned while open, released after 300 s idle).

8. **Alpamayo 2 (Edge and Super).** OpenMDW-1.1 weights (gated), Apache-2.0 code; clones attached read only and untracked at
   `/work/rocm-hip/alpamayo2` (Super, `5977692`) and `/work/rocm-hip/alpamayo2-edge` (Edge, `02f55a7`); pushes are refused. Super is a
   Qwen3-VL-style backbone (64 layers, hidden 5120), an action expert (64 layers, width 1536) and flow matching (10 Euler steps), BF16
   71.6 GB. Done (2026-12-01, `tests/alpamayo_*_verify.cpp`): the expert on the device, the vision tower, layer 0 with the final norm,
   the M-RoPE positions. Open:
   - The other 63 backbone layers (about 60 GB; `/data` had about 27 GB free), so the expert's real cache and the reasoning decode
     before a trajectory are not run. The free-running sampler is not a gate (1e-4 of start noise moves the reference's action by 5%).
   - Decision needed: the multi-camera input API. The card's benchmarks need a gated dataset.
   - Edge: only the weight headers are read.

9. **Concurrency (`--parallel`) and the shared device.** The default is `--parallel 2`; the device is shared by time
   (`ROCm::Inference::Share`), loads run in steps on io_uring, the image models run in pieces (ARCHITECTURE.md section 11). Open:
   - Speculative decoding under `--parallel` (not started; three stages: per-sequence draft-head state with a batched forward checked
     bit for bit against the sequential path; verify rows against `forward_verify`; per-sequence rollback and the loop's drafts per
     job). Blocked in the engine: `forward_seqs` refuses a model with a draft head. Qwen3.5-4B: one sequence 15.8 ms a step, two 23.7 ms;
     a batched forward of 1 to 4 rows costs about 15 ms fixed plus 1.1 to 2.2 ms a row; the verify pass's cost is not measured.
   - Pieces not done: sd-turbo and AudioLDM 2 take a whole step a turn, and so do the text stages (dev's Mistral stack not measured
     beside a chat). A fresh process's first image still has slow first allocations (about 1 to 2 s over the first decode); small gain.
   - Memory: a busy model is never unloaded; FLUX.2 dev's load waits up to 300 s for it to be idle (2026-12-22); the other aux loads do
     not wait. Not measured: a third model while two run.
   - A model paged from disk holds the device for its whole step. A request to an idle small model more than 2 s after its last waits up
     to one large step (0.69 s for the 27B). Fairness and queue limits per user. The rest of a load (0.3 s for the 27B) runs on the
     server's thread. A cold Qwen4-35B read ran at 1.3 GB/s against the 27B's 6.6 GB/s from the same disk: not understood.
   - Watch on the deployment: the store's resume (the `kv` line), `--store-max` 32 or more; the 10 identical resends in opencode's log.

10. **Server identity and logging.** With `--parallel`, the done line's store counters are the model's over the request, so another
    job's blocks can show in them. Identity: the user (nginx `X-Remote-User`; the harness's login token later, item 15 i), the client
    address (`X-Real-IP`), the conversation id (`X-LLamaCPP-Id-slot`).

11. **Flash (Qwen3.8-Flash-Next) measurements, in a deployment window** (122.8 GB file): the own MTP block as draft head
    (`build/mtp_verify F F 128`; if worse than the sidecar's, check `nextn.hc_head_norm`); PLE rows in parallel (`PLE_THREADS`,
    `MADV_RANDOM`; 30k-token prompts were 400 to 480 tok/s); `events_test MODEL DRAFT`; YaRN beyond 262,144 positions (not started; the
    16 GB KV budget caps it at about 600k at F16). The fork's qwen4exp is behind upstream's (`recurrent_layers` as indices): the user's
    to port.

12. **Watch or table:** Qwen3.8-2.4T-A95B (tabled); the memory measurement of the deployment's GPU pins (tabled).

13. **The Perl suite on the 122B.** `t/10` and `t/15` failed with `hipHostRegister failed (-3)` on an in-process 122B load (a process
    held about 29 GiB registered in this container then; the source was not found). The 122B file was deleted 2026-12-02; to rerun,
    convert Qwen3.5-122B-A10B as `q4_0_rocmfp4_fast` (settings at the top of `/data/rocm-work/q35-122b/convert.log`) and set
    `ROCM_INFERENCE_TEST_MODEL`.

14. **`--parallel 2` and a second big model (122B).** Loading one 122B-sized file and then another under `--parallel 2`
    (`--models-max 1`) failed at the second's registration (`invalid argument (-3)`); `--parallel 1` passes. Not found: what
    `--parallel 2` changes at load time. The host rule keeps such models at `parallel` 1. Needs the 122B file again (item 13).

15. **TRELLIS.2 (image to 3D): served** (ARCHITECTURE.md section 12; the vase at 512 about 131 s for an STL, 200 s textured). Open:
    - (b) the 1536 cascade the ComfyUI workflow runs; (c) the normal-map and AO bakes; (d) UnwrapMesh's "pec" segmenter; (f) the
      simplification stops below its target (667k for 700k); (g) the unwrap (74 s, single-threaded xatlas) and the host sorts.
    - (e) printing: the rules are the user's (Decisions, 2026-11-26); not checked on a model with a designed cavity (a whistle).
    - (i) access by the harness's login: waits on the user (when this project joins `./aicli.git`, or its RS256 JWT is accepted here:
      `auth_request` to `/auth/verify`, `X-User`, `X-Account`; files under `/scratch/<acct>/` and `/rocm-files/<acct>/`). Until then:
      random job ids, jobs per `X-Remote-User`.
    - The TRELLIS input is `/data/trellis2/vase/vase_input.png` with its oracle in `/data/trellis2/oracle_dino_vase`; the old
      `oracle_dino` dump matches no image on disk. The oracle's GPU run fails in torch's SDPA here (CPU dumps).

16. **Qwen-Image 2.1 and 1 (served).** Open:
    - 2.1: the decoder's convolutions (1.36 s at 1024; an implicit-GEMM convolution would save most of the BF16 patches); the flash
      attention's registers (Open leads); the ComfyUI workflow's 25 steps with `simple` and CFG 1 (its sigmas not checked: the workflow
      JSON is not on disk).
    - 1: the job's poll, take and cancel are still written out in each pipe (the starter is shared, `src/image_job.h`); the synchronous
      route answers 200 and sends a failure as the body. Its speed and its VAE are not pursued (the user's decisions).

17. **Z-Image-Turbo (served).** 23.6 s warm at 1024 over HTTP; 27.45 dB against diffusers (pass mark 27 dB). Open: the gap to
    diffusers (not traced); flash attention 0.43 s a step and the FP32-to-BF16 conversion of its output; the linear plans calibrated for
    1024 x 1024 only; the BF16 chain and `SD_ROUND_OUT=1` differ by 1.1 dB (likely the tuner's pick, not proved); `sd_gemm_wmma128` faults
    on the VAE's conv shape (not used); the pipeline stays loaded for the server's life (no memory policy).

18. **FLUX.2 klein 4B, klein 9B and dev (served; jobs).** What is served and how is in ARCHITECTURE.md; dev keeps the original's results
    (FP8, bit-identical speed work only). Open:
    - **Dev's edit:** served and checked (ARCHITECTURE.md). Not checked: an edit with a LoRA (the server refuses it).
    - **Dev after the 2026-12-22 fixes** (text encoder released after the text stage, the job started on a thread, the expansion out
      of the request, the load waiting for a busy model): verified through aicli for a plain 50-step run (1141.8 s, the same picture
      for the same seeds) and Turbo (215.9 s), both with cached text rows. A fresh
      text stage through aicli: 12.5 s (2026-12-24, after 132 s that morning: the encoder's pages reclaimed before their lock, then a
      failed compaction for each fault).
    - Dev's NVFP4 file (`/data/flux2-dev-nvfp4/`, not served; 28 s a step): the server's memory figure counts the FP8 set (74 GB with
      the largest LoRA; the NVFP4 set is about 58.7 GB with the text encoder).
    - The klein 9B BF16 edit runs through aicli (2026-12-24, 512 x 512 from one picture: 76.2 s, 17 to 23 s a step; dev 11 s). The
      two-part products are about 2x of it. Its blocks' registration on each step was 3.1 s of 16.7 s; the file is registered whole since
      2026-12-25 (the same bits).
    - The klein 9B's stage bar for the BF16 file should be the measured floor, not 1e-2 (the first double block's image attention is
      6.3e-4 from float64). The 9B's tokenizer folder is not local (the oracle used Qwen3-8B's).
    - The default memory margin with a chat model beside the three klein models: not measured.
    - The pre-tokenizer regex (minor): FLUX.2 ships the tokenizer.json that Mistral's discussion #84 calls wrong (`tekken.json` fixes
      it; they differ on 29 of 331 stress prompts and none of the 12 FLUX prompts); it stays as shipped.

19. **CAD and PCB design (investigated 2026-11-26, not started).** A working object (a whistle) is CAD, not a generated mesh: a model
    writes CAD code (CadQuery, build123d, OpenSCAD) that a kernel runs into STEP or STL; for boards, circuit code (SKiDL, atopile) into
    KiCad. The user agrees. Open-weight CAD models: cadrille (Apache-2.0, Qwen2-VL-2B), CAD-Recode (CC BY-NC), CAD-Coder (MIT); for
    meshes BlenderLLM, LL3M, blender-mcp (needs a sandbox). Options: (a) `cad` and `blender` tools in aicli (the user's to approve) with
    the local chat models writing the code; (b) cadrille on the engine; (c) CAD-Recode.

20. **OCR (Nanonets-OCR2-3B): served** at `POST /v1/ocr` and `/v1/ocr/jobs`; decode closed at 55 ms a token (the user's decision).
    Open: JPEG pixel rows differ from the oracle's in 0.24% of values (up to 2 levels, the resize), so the describe answers are close but
    not identical; not re-checked since libjpeg is used everywhere.

21. **`tools/models/rebuild-models.pl`** (rebuilds `/models` from its manifest under `--stage`). Open: the chat GGUFs have `none`
    sources (their conversion recipes are not recorded, and the ROCmFP4 chat files are not the default recipe); the embeddinggemma file is
    not ggml-org's; the directories are listed, not built; the `convert` path has no entry, so it is untested. `combined-test/` and
    `qwen3tts-talker-f32.gguf` are cleanup candidates (the user decides).

22. **Live speech recognition (Nemotron streaming; English, and the 40-locale successor's en-US).** Served (`--nemotron`), the web mic
    streams into aicli's message box. Decisions: R=1 for English, R=3 for the successor; the web mic's revision window 8 s; the
    transport is our own HTTP stream with SSE. Open:
    - The legacy `/voice` fallback: FLM through `AI_ASR_FILE_URL` (aicli `acd05dd`): not run against a live FLM (the host's `flm` service
      and the broker's `.env`).
    - Browser checks not run here: `tools/ui-check/live-mic.js`, the per-recording socket and its cancel, the "transcribing, N s
      behind" line, a real mic during a chat's prefill (measured in-process: the last words 1.5 s after the audio during an 18.6k-token
      prefill).
    - The browser to aicli hops are not measured. Look-ahead 0 would show words about 0.2 s sooner without revision (accuracy not
      measured).
    - Web mic limits: the box is read-only while the mic is on, tentative words are not greyed, stopping waits up to 20 s.
    - The successor's other 39 locales are not checked on any clip.
    - Minor: the idle sweep of streams runs only when a stream opens; resampling is linear for rates that are not multiples of 16 kHz.

23. **Jobs over a restart: the image and audio jobs are kept** (`--jobs`, 2026-12-25; ARCHITECTURE.md section 13; aicli 14406b6 goes on asking
    while the server is away). Open: a job starts again from step 1 (a 1024 x 1024 dev picture loses up to 12 minutes): the latents and the
    step saved every few steps would let it go on, an engine change (`f2dev_job`), if it proves to matter; a restart of aicli itself still
    ends its jobs; the OCR jobs are in memory only; the account key is `X-Remote-User` until item 15 i lands.

25. **Vision model choice.** qwen4 (`qwen4-35b-a3b`) reads pictures with its own tower, and Gemma 4 26B with its own (item 26); aicli's
    fallback is Qwen3.5-4B. The user asked whether qwen4 is good enough. Open: the same pictures and questions on qwen4, the 27B, the
    35B-A3B, Gemma 4 and the 4B (`AI_VISION_MODEL` per run, no code change), the answers and prefill times compared, then the wrapper
    set (`AI_MODEL`, `AI_VISION_MODEL`). The 27B's tower has no picture request in the log yet. (Item 24, the tool-round loop on picture
    turns, closed 2026-12-19: not seen on Gemma; reopen if it comes back on qwen4, with a cap of about three tool rounds.)

26. **Gemma 4 vision: served** (`NAME.mmproj.gguf`; the tower's 30 stages and the 16 greedy tokens match transformers). Open (low
    priority): on the BF16 vase picture the greedy text diverges from transformers after "motifs"; the processor's rows differ by 6e-4
    and one-level pixel flips move the soft tokens by up to 1.8, so the pixel rounding decides it, not the tower.

27. **MedGemma 2 26B-A4B (served from 2026-12-22 as `medgemma-2-26B-A4B-it-Q4_0_ROCMFP4`; the user accepted its terms).** A fine-tune of Gemma 4 26B-A4B (ARCHITECTURE.md section 16):
    `/data/medgemma/medgemma-2-26B-A4B-it-Q4_0_ROCMFP4.gguf` (14.6 GB) and its `.mmproj.gguf` (2.3 GB, the 1120 soft-token budget).
    Checked: the tower against transformers at 1120 (30 of 30 stages on the device), the template against transformers (5 cases),
    a text and a picture answer through a local server (1089 soft tokens, the picture described correctly). Open:
    - Both files are in `/models` (copied 2026-12-22 17:18, byte-checked); the server's rescan finds it, and lists it with the
      capability `medical` (by its name). aicli (14168ee): the `ask_medical` tool sends a medical question (and a picture) to it from
      any chat model, and aicli's model list is asked again after 60 s, so a model copied in later is offered without a restart.
      Tried through aicli (2026-12-22, the user: "perfect"): Qwen3.5-4B called ask_medical for a glucose question (30 s with the
      load) instead of a web search, and switched the chat to MedGemma itself on request (its models and model tools); MedGemma
      then answered from the history (10,978 tokens prefilled at 246 tok/s, Gemma's fp32 prefill: 45 s to the first token).
    - ask_medical asks with thinking off (AI_MEDICAL_THINKING) and is not offered when the chat model is itself medical (aicli
      a later commit, 2026-12-22). Not tried yet: a picture through ask_medical.
    - No greedy text check against transformers (the BF16 model on the CPU needs about 52 GB, more than was free beside the server);
      the engine's gemma4 path is the one checked for Gemma 4 26B.
    - A `null` tool-call argument renders as `[]` (transformers: `null`): a Perl undef reaches Minijinja as undefined, not none. A fix
      in perl-minijinja-xs (undef inside lists and hashes as none) changes every model's templates, so it needs its own check.

28. **TranslateGemma 27B (arch `gemma3`; served from 2026-12-22 as `translategemma-27b-it-Q4_0_ROCMFP4`; ARCHITECTURE.md
    section 16).** Converted from the user's download in `/data4/translategemma-27b-it` (15.9 GB, in `/models`); the text path passes
    against llama.cpp (21 tokens) and translates (en->nl, cs->de, nl->en, en->ja, 2 to 5 s a sentence). The model list gives it the
    capability `translation`; a request with TranslateGemma's own items (`source_lang_code`, `target_lang_code`) uses its template,
    plain messages render as Gemma turns (`plain_turns`: it then answers more chattily, with options). aicli's `translate` tool
    (fbf20e7, deployed 2026-12-22 20:37) sends a text in that form (languages as codes or English names; no source: the template's
    instruction in a plain turn), offered beside a chat model that is not one itself. Its pictures of text go through the SigLIP tower (NAME.mmproj.gguf,
    2026-12-22; every stage against transformers, a sign translated into Dutch, German and French). aicli's `translate` also takes a picture
    (`image`) or a document (`file`, in parts), and `read_document` reads Word, OpenDocument, PowerPoint, Excel, RTF and PDF (0aeebab,
    deployed 2026-12-22 22:03). Open: trying them through aicli (a real .doc: catdoc is in the aicli image, untested here). The long-prompt check passes
    (2026-12-22): 2492 tokens against llama.cpp's logits (`REF_DUMP_ONLY=result_output`, `gemma4_verify`'s logits-only mode), cos
    0.9965, the same top token, the reference's top 5 all in ours.
    TranslateGemma 4B (2026-12-23): converted from `/data4/translategemma-4b-it` with its tower, passes the same checks (llama.cpp
    46 and 2492 tokens, the tower against transformers, the sign), 68 tok/s against the 27B's 13; aicli's `translate` takes the
    smallest translation model by default (c9e228d). Both 4B files are in `/models` (2026-12-23 09:32, byte-checked); tried through
    aicli's `translate` by the user (2026-12-23): works. The page's model list is asked again on a page load when older than
    `AI_MODELS_MAX_AGE` (aicli 5722ebb), so a model copied in later shows without a restart. Still open: a real .doc through aicli.

29. **OpenSCAD through aicli (2026-12-23; the general part of item 19 (a)).** aicli's `openscad` tool (e539ba2, deployed 13:41) renders a
    `.scad` to an STL, checks it (errors with lines, size, volume, bodies, cavities) and makes a four-view picture. The fine-tune
    `prithivMLmods/OpenSCAD-Code-Qwen3.5-Preview` is converted (source in `/data4`, GGUF and mmproj in `/models` as
    `OpenSCAD-Code-Qwen3.5-9B-Q4_0_ROCMFP4`); not checked against a reference. Comparison (a box with a lid, a screw-cap jar, a maze
    puzzle; `/data/openscad-test/bench`): the 27B with thinking unlimited wrote no file in 20 min (box, jar: 15-16k tokens thinking);
    the 9B at `low` made one STL with both parts for the box and looped in its answer on the jar and the maze (10 min each, no file).
    At `low`, after a restart (15 min a job): qwen4 made the box and lid right in 57 s; the 27B rendered both right in shape
    but ran out of time while laying the lid flat; Qwen3.6-35B's lid (407 s) has its lip 2.2 mm off centre and pointing down. The jar and the maze: only qwen4 wrote STLs, and neither works: the jar's thread is a
    sliver (a profile in r and z twisted by `linear_extrude`), the sleeve has 2.3 mm of clearance (0.3 asked) and its nub at
    mid-height. Qwen3.6-35B called a tool `think` that is not there and was stopped. So: qwen4 for simple parts; no model here does
    threads or mating parts unaided. With BOSL2 in the aicli image and the tool `openscad_fit` (the same day), qwen4 at `low` made the box and
    lid (250 s) and the jar with its screw cap (227 s; the thread holds, but the neck's wall is 1 mm, which it did not say). The maze
    (2026-12-24, stopped at 40 tool turns after 889 s): the maze is right (72 of 72 cells reached) but its grooves lack the corners, so
    the nub is stopped in 47 of 72 cells; the sleeve has no nub (drawn before the bore, which cuts it off) and lost its lowest 5 mm.
    Since then `openscad_fit` also says how far part 2 can turn (a missing nub shows), and the description says that what sticks into
    a hole is added after the hole is cut. The maze again with those (2026-12-24, qwen4 at `low`, stopped at 1200 s, unfinished; more than a
    third of it pictures prefilled again on each turn, fixed 2026-12-25, and 4 min a loop in its own program): the nub is there and runs through all 71 passages, corners too (only
    skins under 0.1 mm in the way, from facets that do not match), but the entrance stops 1.75 mm below the top, so it cannot get in;
    the horizontal grooves are 4 mm deep (2 asked). It read `openscad_fit`'s overlap (the sleeve's bore is 3 mm shorter than the core)
    as the nub's. It also asked `ask_medical` for PLA's bed temperature (23 s and a model swap): the description now says medical questions about people alone.
    A fourth run (2026-12-25, 1200 s, qwen4 at `low`): worse, no part rendered. It looked at no picture, so the picture reuse made no
    difference; it searched the disk for OpenSCAD instead of using the `openscad` tool, debugged its own solver, and then argued with
    itself about which end of the sleeve is closed until the time was up (its nub was again cut away with the bore). The runs differ
    more by luck than by the tools: qwen4 is for simple parts, and the maze is not worth more runs with it.
    Open: the other models with the tools, a print.


## Audio, vision and image: what is open per feature

| Feature | Open |
|---|---|
| **Speech output** (Qwen3-TTS 0.6B) | Pieces do not share prosody (kept); a streamed WAV's header is not a finished file; the sampled frames are not torch's; one request at a time per talker |
| **Speech input** (Whisper tiny) | The cut between windows is a pause, not a timestamp; languages other than English checked only on the token table (plus one French clip); the encoder runs on the host (about 0.4 s a window) |
| **Speech input, large-v3-turbo; VibeVoice-ASR; s2-pro** | Not started: conversion, a reference check and the speed for each |
| **Speech input, live** (Nemotron) | Item 22 |
| **Text to audio, AudioLDM 2** | One clip at a time (39.9 s for 5 s at 100 steps); only that setting is checked against diffusers; the T5 tokenizer is the engine's own unigram Viterbi |
| **Vision** (`image_url` in chat) | The 4B's tower is checked only against the host reference, not transformers; a 12 MP photo at native size takes 81 s (70 s attention, FP32 linears) |
| **sd-turbo** | One image at a time; the seeded noise is not torch's; only the one-step sampler |
| **MiniMax, Z-Image, Qwen-Image, TRELLIS.2, FLUX.2, OCR** | Items 7, 17, 16, 15, 18, 20 |

## Per-model gaps

- **GLM-5.3-Flash (glm5-next):** the GGUF was deleted 2026-12-05 (re-conversion needs `/hf`). CPU work and speed work tabled. The MTP
  block is not bound as a draft head; sparse MLA prefill is not on WMMA; no batched sequences; its vision track is not started.
- **Qwen4-35B-A3B:** finished 2026-12-07 (the user accepted its numerics and speculative decoding as they stand: Decisions). Decode
  62.7 tok/s at 2k. Under `--parallel 2` its MTP head is off (item 9).
- **Qwen3.8-Flash-Next:** item 11.
- **Qwen3.5 (0.8B, 4B):** the 4B's vision is not checked against transformers. Pictures are not capped (the user's decision); the vision
  attention's launch passes 50 ms near 85 MP (an estimate).
- **Qwen3.6-35B:** the MoE decode streams experts at about 125 GB/s against about 200 for dense layers; its Q4_0 forward_verify drifts to
  cos 0.989 at layer 21 (the suite's bar is 0.985).
- **Qwen3.8-27B:** compute-bound on `matmul_wmma_q4_0_rocmfp4_fast` (about 26 of 59 TOPS); the epilogue fix is tabled.
- **Qwen3 family:** prefill against token-by-token decode is a bound, not exact (up to 0.4 logits on Qwen3-0.6B); exact only with
  `QMATVEC_NO_WMMA=1`.
- **Gemma-4 26B:** prefill is fp32 (about 3x slower; the user's decision).
- **Nemotron-3:** the reply format is not checked against its template (no chat GGUF here).
- **Llama 3.x:** no 3.1 files here; its built-in tools are not parsed. **Mistral:** untested (tabled).
- **Qwen2.5-0.5B:** no quantized KV cache (2 x 64 cannot satisfy `n_kv * D % 256 == 0`).
- **DeepSeek-V4:** not implemented (KV compressors, hash routing, grouped output projection); would use the expert pager.

## Open leads (speed and quality; not scheduled)

Speed:
- Long-context prefill attention at about 25% of the FP16 WMMA peak (`build/attn_bench` at position 31,744: D 256 17 TFLOPS, D 128 12,
  D 64 13); registers are the lever. Share of a 32k prefill in attention: Qwen3-0.6B 84%, Gemma-4-26B 67%, Llama-3.2-1B 63%,
  Qwen3.6-35B 35%, Qwen3.5-4B 28%, Nemotron-Nano 25%, Qwen3.8-27B 20%.
- MTP draft cost 2.7 ms, mostly the head's LM head (a shortlist from the main model's top logits, or an int8 copy).
- Decode leftovers on Flash (each under 5%): `moe_router`, `hc_norm`, `deltanet_rule`, `hc_mix`, about 930 launches with 1.7 us gaps.
- Prefill: `deltanet_conv` at about 100 GB/s; the quantizing producers compute both Q8_0 and Q8_K; attn_k and attn_v as two launches.
- Small F16 matrices (1024 to 2048 rows) are latency-bound at 55 to 76 GB/s; BF16 FFN down (K 17408) is the slowest shape (23 TFLOPS).
- hipBLASLt's FP32-output plans: the tuner's first candidate is about 5.5 TFLOPS on the DiT shapes; any other FP32-output large product
  is worth checking (`sd_gemm_bench`).
- Qwen-Image 2.1's decoder: an implicit-GEMM convolution (item 16); Qwen-Image 1's VAE still takes the FP32 route.
- Z-Image's MLP-down activation layout is ours to lay out (hipBLASLt runs these now).
- `sd_flash_attn` (Qwen-Image 2.1 and FLUX.2): Q in 64 registers, 46 VGPRs spill, about 12 to 14 TFLOPS; a kernel under the limit is
  worth about 0.5 s a step at 1024 (see Tried for what did not help).
- Qwen4: `qsa_attn_part` is arithmetic-bound (3.2 s of a 32k prefill; its products on the matrix units would change the rounding).
  Decode fusions not built, upper bounds: `swiglu` into `moe_combine` 2.5%, `deltanet_norm` into `deltanet_rule` 1.0%, `hc_norm` into
  the down matvec 3.9%, `hc_mix` into the up matvec 2.6%. Ceilings: streaming read 242.9 GB/s, FP32 FMA 18.6 TFLOP/s, fp16 WMMA 50.8;
  decode moves 2.3 GB a token at about 61 tok/s (58% of streaming).
- Qwen-Image 2.1's ConvRot narrow shapes (4096 → 1024 at 5 TFLOPS; 12288 → 4096 at about 10 in one launch against 14 in two: not
  explained); one BF16 part would halve the products at a precision cost (not tried).

Speech:
- Matvec kernels at 175 to 206 GB/s (predictor stack about 905 us against a floor of about 760); the codec's host stages (36 ms of a
  142 ms piece) could overlap the device; kernel 7's residual loop is 63% of the codec. Whisper's encoder allocates a score vector per
  query and head (low value: only tiny is here).

Quality and correctness:
- K-quants dot Q8_K activations (one scale per 256); ggml's GPU backend uses Q8_1 (per 32): about 1% better perplexity at Q2_K.
- The Q8_0 predictor reads `float4` from dynamic shared memory (16-byte alignment assumed). Its draws differ from BF16's in about 1 of 43
  cases; BF16 stays the default.
- One forward_verify run on the 35B hit a GPU fault in `matvec_q8_id_q5_K`, never reproduced; close after a few clean runs.
- The XS module lacks `inference_prefill_logits`, `model_name` and `set_seed`.
- Raw completions: several prompts with `--parallel 2` are refused; chat's `logprobs` are not implemented.
- GLM's chat template key order: Perl's hash order differs from Python's, so tool definitions may render differently (keep the JSON
  parser's key order).

## ComfyUI

`/comfyui` holds the user's model library. In use: Z-Image-Turbo (17), Qwen-Image 1 and 2.1 (16), FLUX.2 with the Turbo LoRA (18),
BiRefNet and DINOv3 (15). References: diffusers 0.43.0 in `/data/zimage-lib2`, `/data/zimage-ref`. Not planned or not started: the SD1.5
family (needs a config-driven UNet), MoGe-2, Pixal3D, the Qwen-Image InstantX ControlNet Union (Qwen-Image 1 only), the Lightning LoRAs,
`full_encoder_small_decoder` (probably a narrower FLUX.2 decoder; not checked), the TRELLIS int8 ConvRot files. `text_encoders/.cache`
holds about 0.6 GB of `.incomplete` downloads (the user's library; not deleted).

Decisions (2026-11-20): the component API and node package are on hold until the engine supports the models. Ours would be the step set
ComfyUI's nodes call (encode text, sample, decode). The image models stay BF16 (or F32); FP8 sources stay FP8.

## Decisions by the user

- 2026-12-22: a job's prompt expansion runs alone on the expander's queue so a caption stays the same; `expand_seed` sets it (a number or
  `random`), 0 by default. A dev job's start (LoRA, text stage) runs off the server's loop so chat is never blocked.
- 2026-12-18: Z-Image-Turbo's 1024 pass mark is 27 dB against diffusers. The Qwen-Image 1 VAE is not worth optimizing. The OCR decode
  closes at 55 ms a token, with no requantised weight path.
- 2026-12-17: the two-part BF16 products are the default for the all-BF16 FLUX.2 models (klein 4B, klein 9B BF16): about 2x a step;
  option (c) chosen for the 9B BF16 edit's accuracy.
- 2026-12-16: dev keeps the original's results: FP8 stays the default, the NVFP4 lo product stays, dev speed work must be
  bit-identical, and dev speed is tabled. The edit checks use f32 references (the attention-matched ones stay a diagnostic). The
  full-depth float32 dev reference, then ruled out for its size, runs since 2026-12-24 with its blocks streamed.
- 2026-12-15: float64 stays on the oracles only; the engine has no float64 path.
- 2026-12-14: an idle conversation's KV is not offloaded to make room (an idle model is evicted whole).
- 2026-12-13: qwen4 with thinking off rarely calls tools (1 of 8 against 8 of 8 at `low`): the model's behaviour, accepted; `low` for
  tool use. The date is not in aicli's system prompt (the `datetime` tool gives it).
- 2026-12-09: speech output stays Qwen3-TTS, no fallback voice. Live speech: R=1 default; the CLI's live input later; the `/voice`
  fallback is FLM through `AI_ASR_FILE_URL`. The 30B transcribe model is later (Tabled); the 40-locale successor first.
- 2026-12-07: Qwen4-35B-A3B finished, its open points accepted as they stand (the logits at 2,314 tokens miss the approved bar by
  0.0007; MoE gating, the DeltaNet gate and the layer-2 PLE table unchecked, the fork's graph the oracle; one draft a pass by a host
  rule; expert sharing off; the MTP head dense). A chat request during an image job is slowed, not held. `make regress-full` retired.
- 2026-12-06: GLM-5.3-Flash's CPU work dropped; qwen-image-1's speed not pursued; the Qwen4 verifier's bars are the minimum over the
  fork's perturbation floors.
- 2026-12-04: aicli's vision fallback is Qwen3.5-4B; pictures are not capped (`max_pixels` only when given).
- 2026-12-03: MiniMax-H3-Image's default is the exact path. Models are found in `--models-dir` and loaded on their first request (LRU);
  run.sh passes no FLUX.2 flags.
- 2026-12-02: new scripts are Perl; Python only for the PyTorch oracles.
- 2026-11-30: the FLUX.2 klein float path is tabled. aicli's `generate_image` lists the FLUX.2 models in its description by hand. The
  container's time zone comes from the host (`TZ`).
- 2026-11-29: the OCR's temporal positions follow transformers 5.5.1; pictures are rotated by their EXIF orientation (the oracle's
  checks on such photos use the rotated picture).
- 2026-11-26: 3D printing: hollow prints with walls of at least 2 mm; a solid request stays solid; a model's own hollows are kept; the
  STL is a closed solid by default.
- 2026-11-25: TRELLIS.2 without RemeshMesh.
- 2026-11-22: hipBLASLt as a dependency; BF16 outputs for the DiT's large linears.
- 2026-11-16: the speech pieces keep their own prosody; ffmpeg is in the image; the Q8_0 predictor is an option (BF16 default);
  Gemma-4's prefill keeps fp32; request logs roll over each hour; KV snapshots during prefill for the CPU-only models (done for GLM).
- 2026-11-15: audio closed as functionally complete; the talker's and codec's device paths are the default.
- 2026-11-14: the image models load from the original checkpoints, not GGUF; the DiT's BF16 stays the default (mixed Q8_0 an option).
- 2026-11-12: GLM-5.3's speed work is tabled.
- 2026-11-07: a conversation's KV persists; one conversation's cache is not cleared by another's.
- 2026-11-04: the older architectures (gpt-oss, deepseek2, glm4, phi3, gemma2 / gemma3, Mistral) are tabled.

## Future support models

Named by the user; none started. Each needs its architecture, chat template and licence checked, and an oracle before a device path is
served.

- **TranslateGemma 27B** (`google/translategemma-27b-it`): architecture, template, licence and size (about 54 GB in BF16) not checked.
- **MedGemma:** MedGemma 2 26B-A4B is item 27.

## Tabled

- FLUX.2 dev speed (2026-12-16): FP8 at 21.65 s a step at 1024 px (about 22.8 s through the server); NVFP4 28 s a step and not dev's
  default.
- The CLI's live input (2026-12-09): `/voice` records the whole file before it sends.
- NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (offline speech LLM, for the file route): needs its audio encoder, projector, prompt format and
  the NemotronH backbone; BF16 about 67 GB, so FP8 or NVFP4 first. Not downloaded.
- GLM-5.3-Flash's speed work, CPU KV store and CPU measurement.
- qwen-image-1's speed.
- Older architectures: gpt-oss, deepseek2, glm4, phi3, gemma2 / gemma3, Mistral.
- The ROCmFP4_FAST WMMA kernel work (2026-11-04).
- A CPAN release of ROCm::Inference, Minijinja and Web::Route (the Docker image builds them from source).
- The FLUX.2 klein float path for bit-level parity with diffusers (the bf16 noise floor is the current state).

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
- Ways to read a file in before its registration (2026-12-14, the cold 27B): `MAP_POPULATE` or `MAP_LOCKED | MAP_NORESERVE` 6.2 s and
  4 KB folios (populated before `MADV_HUGEPAGE` can be set; the load after 0.57 s); `readahead(2)` looped in 2 MB steps 2.05 s but 4 KB
  folios (load 1.12 s); one `posix_fadvise(WILLNEED)`, `readahead(2)` or `MADV_WILLNEED` call reads 0.0144% (load 3.4 s). The way kept:
  `MADV_HUGEPAGE` then `MADV_POPULATE_READ` in 16 MB pieces on io_uring (2.07 s, 2 MB folios, load 0.3 s).
- A child `dd` reading the files into `/dev/null` as the read-ahead (2026-12-14, bacef18), and the read on the server's thread: replaced
  by io_uring (a chat stream beside a cold 27B read: 170 and 28 to 58 tok/s against 198).
- One pool of locked, registered regions for all weights and KV caches, files read into it with `O_DIRECT` (the user's idea, investigated
  2026-12-24, not built): 35.5 GB read at 7.1 GB/s, the same as the mapped file's single-page read, so what it saves is the lock,
  registration and release (about 3.7 s of a 35.5 GB load). Its 2 MB pages have to be reserved at boot: on the running machine they were
  not there after 90 s (and that test cost the live server an out-of-memory kill: never run it beside the server). A small-page pool
  takes 7.2 s per 35.5 GB to allocate. It would have to keep unloaded models itself (the page cache does it now), and every loader has to
  change. Worth another look if fragmentation comes back, or if 2 MB pages prove to speed up the GPU (not measured).
- FLUX.2 dev's text encoder kept registered and locked for the server's life (`ca4fb54`, reverted 2026-12-22): 100 GB locked with the
  transformer and the LoRA, compaction failing about 420 times a second, a text stage of 494 s. It is registered for the text stage and
  released after it.
