# Project Plan: rocm-hip (Strix Halo, gfx1151)

State as of 2026-12-30. This file holds open work only: the next steps, the open items with what is known about them, the leads, the
decisions that still matter, and the measured dead ends. Finished work is in git (the commits name what was checked) and in
ARCHITECTURE.md (how it is built). The file before the 2026-12-30 pruning is at `70dafae`, before 2026-12-26's at `792a043`, before
2026-12-22's at `31df996`, before 2026-12-07's at `6acecb0`.
Item numbers are kept from those files, because code comments cite them; numbers of closed items are not reused.

How the work runs: each open item is a package with its check. The main session briefs it, reviews the commit, reruns the check on
`main`, commits, pushes, and (AGENTS.md) touches `.build-trigger` when the image needs a build. Timing packages run alone on the
machine, and the agent's own test servers are stopped (by PID) before the user tests.

## ▶ Next

1. **Direct3D detail stage** (item 15 k): the user said to build it. The reference dumps are made and the port is planned; no engine
   code yet. Next is the loader and the embedders.
2. **NVIDIA PhysicsNeMo** (item 30): find out what it holds and what fits the engine.
3. **Vision model** (item 25): the user's choice of aicli's default; qwen4 is proposed.
4. **Live speech** (item 22): the browser checks and the `/voice` fallback against a live FLM. Both need the user's browser or host.
5. **Jobs over a restart** (item 23): a job goes on at its step instead of starting again, if the lost minutes prove to matter.
6. **A key for the inference server** (aicli's security list, step 3): port 8000 has no login, so the host's firewall must keep it inside
   (the user checks this) until the server or its nginx asks for a key.
7. **The wait for a model in its parts** (asked for 2027-01-01; the page side is in `aicli.git/PLAN.md`, "Open: web interface"). Here: the
   `prompt_progress` chunks get a `cached` count, and a model stays `loading` until it is loaded (`model_entry` says `unloaded` after the file read).
8. **The reason of a long prefill in the log** (asked for 2027-01-01, to investigate). Today `done` says `reused 3072, prefilled 224849` and not why. The
   engine knows more (`plan_prompt`, `store_lookup` in `src/inference.cpp`) and drops it: the length of the common prefix with each live
   sequence, how far the store's blocks reach, and the deepest snapshot at or before that. To log when much is prefilled: the cause, one of
   no earlier prompt known / the text differs from token N / the text is the same but the sequence was taken by another conversation, or its
   blocks or snapshot were evicted / cancelled; and where token N is: the system prompt, which tool, or which message (from the rendered
   prompt), by name and number, no text of the chat. Open: how to hand it up (an event with a cause code, beside `inference_last_prompt_stats`), the
   tokens of a conversation whose sequence is gone (only the store's hashes are left), and a counter per cause in `/metrics`. Test: one case
   of each cause. The case that started it is in `aicli.git/PLAN.md`, "Open: web interface".
9. **Tool calls the model writes a little wrong** (the user, 2027-01-02: qwen4 often gives `bash` as raw text; to build). The tag form is read
   (`_parse_tool_call`, `tool_stream_feed`), but only when it is complete. Lost today: the text right inside `<function=bash>` with no `<parameter=...>`,
   JSON inside the function tag, and a parameter that is not closed, all of which become `{}` with no word; and raw text in `<tool_call>`, which goes to
   `invalid_tool_calls`, which the server never sends or logs. To do: repair it where it is clear, with the tool's schema: an object of JSON
   with the tool's own names is the arguments; raw text is the one required parameter when the tool has just one, of type string (`bash`, `perl`); an
   unclosed parameter ends at `</function>` of a reply that ended by itself (never of one cut by the token limit: half a command must not run).
   Else the call goes out as it is, and a log line says what was wrong (kind, tool, sizes; no text). Both paths must agree, streamed and whole.
   aicli's side is in `aicli.git/PLAN.md`. Tests: `t/16-reply.t`, each form, streamed in pieces of every size.

`/data` and `/models` are one disk with 11 GB free (2026-12-30): a new checkpoint needs room made first.

## Status in brief

- **Engine:** qwen2, qwen3, qwen3moe, qwen35 / qwen35moe, qwen4exp (Qwen3.8-Flash-Next, Qwen4-35B-A3B with QSA sparse attention and an
  MTP draft head), gemma4 (with its vision tower), gemma-embedding, nemotron_h_moe, llama and glm5-next (experts paged from disk, the
  CPU pass with a block store), from zero-copy GGUF mappings on the UMA.
- **Images, audio, 3D:** sd-turbo; Z-Image-Turbo (17); Qwen-Image 2.1 and 1 (16); FLUX.2 klein 4B, klein 9B (NVFP4 and BF16) and dev
  (18); MiniMax-H3-Image (7); AudioLDM 2; Qwen3-TTS; Whisper tiny; Nemotron live speech (22); vision towers for
  chat models; TRELLIS.2 image to 3D with BiRefNet (15); Nanonets-OCR2-3B (20). All image and audio models run as jobs
  (`/v1/images/jobs`, `/v1/audio/jobs`), by stage, the server answering between rounds.
- **Prompt expansion** (`--expander`, Qwen3.5-4B): a job's expansion runs out of its request, alone on the expander's queue, seeded by
  `expand_seed` (0 by default, a number or `random`); the captions are cached per prompt and seed.
- **Surfaces:** the C API (`libinference.so`), the Perl XS module ROCm::Inference, `rocm-inference-server` (OpenAI-compatible; one
  process for every model kind, LRU eviction under the memory check), `bin/rocm-convert`, and the AI harness (`./aicli.git`) with a
  tool per generator.
- **Deployment:** the image is built from GitHub `main` (`.build-trigger`, `build-watch.log`). Last build 2027-01-01 16:53 (exit 0),
  with the GPU share (`POST /v1/gpu/share`) and the OCR barrier fix; aicli last deployed 2027-01-01 17:52, with the GPU share slider and
  step 4 of its security list (nginx and the cookie). Its open security steps, and Cloudflare Tunnel and Access in front (step 5,
  planned, not built), are in `aicli.git/PLAN.md`.
- **Tests:** the whole rocm-hip suite (`prove -I lib -I blib/arch`, 72 files, 1751 tests) and the whole aicli suite passed on 2027-01-01.

## Reference code (not needed for building: download when needed)

The engine, its tests and the image use none of these repositories. They are only for reading how a model works, and for making
reference dumps again (`tools/*_oracle.py`, `tools/alpamayo2/`); the dumps themselves are on `/data`. Clone one into the repository's
root under the name given (all are git-ignored), and delete it when done.

| Directory | Repository, commit | For |
|---|---|---|
| `alpamayo2/` | github.com/aardbeiplantje/alpamayo2, `5977692` | Item 8, Super. `tools/alpamayo2/expert_ref.py` reads its `src/alpamayo2_super` (`ALP_REPO` names another place) |
| `alpamayo2-edge/` | github.com/aardbeiplantje/alpamayo2-edge, `02f55a7` | Item 8, Edge |
| `TRELLIS.2/` | github.com/microsoft/TRELLIS.2, `75fbf01` | Item 15: the `tools/trellis_*_oracle.py`, `c2s`, `mesh` and `sdec` oracles import it from this path |
| `cubvh/` | github.com/JeffreyXiang/cubvh, `ce92267` (branch `trellis.2`, with its submodule) + `cubvh-hip-port.patch` | TRELLIS.2's reference on this GPU |
| `flexgemm/` | github.com/JeffreyXiang/FlexGEMM, `6dd94a8` + `flexgemm-hip-port.patch` | TRELLIS.2's reference: the sparse convolution |
| `cumesh-ssh/` | github.com/aardbeiplantje/CuMesh, `12289e1` + `cumesh-hip-port.patch` | TRELLIS.2's reference: the mesh steps |
| `MiniMax-H3-Image/` | github.com/MiniMax-AI/MiniMax-H3-Image, `4085090` | Item 7 |

The patches are our HIP ports of the CUDA code, which exist nowhere else: `tools/patches/`. After
`git checkout <commit>`, run `git apply ../tools/patches/<name>`. The cubvh port compiles for gfx1151 but was never run on the GPU.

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

8. **Alpamayo 2 (Edge and Super).** OpenMDW-1.1 weights (gated), Apache-2.0 code (downloaded when needed: "Reference code"). Super is a
   Qwen3-VL-style backbone (64 layers, hidden 5120), an action expert (64 layers, width 1536) and flow matching (10 Euler steps), BF16
   71.6 GB. Done (2026-12-01, `tests/alpamayo_*_verify.cpp`): the expert on the device, the vision tower, layer 0 with the final norm,
   the M-RoPE positions. The weights and dumps so far are in `/data/alpamayo2-super` (12 GB). Open:
   - The other 63 backbone layers (about 60 GB, more than `/data` has free), so the expert's real cache and the reasoning decode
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

13. **122B-sized models.** Two failures are open, both at the registration (`hipHostRegister`, -3): `t/10` and `t/15` on an in-process
    122B load, and a second such file under `--parallel 2` with `--models-max 1` (`--parallel 1` passes, so the host rule keeps these
    models at 1). No 122B file is here any more; to rerun, convert Qwen3.5-122B-A10B as `q4_0_rocmfp4_fast` (settings at the top of
    `/data/rocm-work/q35-122b/convert.log`) and set `ROCM_INFERENCE_TEST_MODEL`. (Item 14 is merged into this one.)

15. **TRELLIS.2 (image to 3D): served** (ARCHITECTURE.md section 12; the vase at 512 about 131 s for an STL, 200 s textured). Open:
    - (b) the 1536 cascade the ComfyUI workflow runs; (c) the normal-map and AO bakes; (d) UnwrapMesh's "pec" segmenter; (f) the
      simplification stops below its target (667k for 700k); (g) the unwrap (74 s, single-threaded xatlas) and the host sorts.
    - (j) TRELLIS.2 Turbo: done, served as the default (ARCHITECTURE.md section 12).
    - (k) **Direct3D-V3 1.1 as a detail stage after TRELLIS.2 (being built, not served):** MIT; it refines a coarse mesh by a picture (512,
      then 1024). The PyTorch reference runs here in `/data/direct3d` (24 GB; `port.diff`). Measured 2026-12-28 on Turbo meshes at 1024
      with the colour photo: 905 s (panda, 70,775 tokens), 888 (backpack), 421 (vase), up to 13.5 GiB. Crisper on the side the photo
      shows, no open edges; the sides it does not show get smoother (the panda's tail loses its fur), the vase gets thin scratches. A
      clay picture (klein 9B, 134 s more) is no clear win and klein's "short" normal map is unusable, so the colour photo is the input.
      Not tried: a real normal map (what the authors recommend), 1536, fewer steps.
      Stages, each checked against the reference before the next:
      1. Reference dumps: done. `/data/direct3d/ref_math/panda` (`D3D_ATTN=math`) is the oracle: all 15 steps at 512, and at 1024 the
         first step with block 0 and the embedders. `/data/direct3d/ref` ran with the port's own attention: not an oracle.
      2. The shape DiT in HIP (22 blocks, width 1536, 16 heads of 96, windowed self-attention), planned in
         `/data/direct3d/port-stage2.md`, in this order: the loader and embedders (`src/direct3d_dit.{h,cpp}`, 664 tensors); the kernels for
         head size 96; block 0 with the windows; the full DiT and the pixel decoder. Independent of these: the ViT-H+ encoder and the
         x0-prediction sampler. Bars: embedders relative RMS 2e-3; block 0 and the DiT's output relative RMS 1e-2, max abs 0.04.
      3. The sampler's run at 512 and 1024; final tokens against the reference.
      4. Decoder and sparse marching cubes (the engine's `trellis_sdec`, `trellis_mesh`, `trellis_simplify` if they fit), then the
         2,000,000-triangle output the reference gives.
      5. Pipeline and API: an optional `detail` stage on the 3D job, picture input, weights pinned with `weights_pin`; peak about 14 GiB.
      6. aicli and the harness only with the user's word.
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
    - Dev's edit with a LoRA is not checked (the server refuses it).
    - Dev's NVFP4 file (28 s a step, never served) was deleted 2026-12-27; `flux2_nvfp4_convert convert` makes it again from the FP8 file.
    - The two-part products under 1024 tokens (small pictures and their edits) still take the other kernels (`linear_bf16_split`): not
      looked at.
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

20. **OCR (Nanonets-OCR2-3B): served** at `POST /v1/ocr` and `/v1/ocr/jobs` (`OCR_DIR`, by default `Nanonets-OCR2-3B` in the models directory);
    aicli's `ocr` tool reads with it (Tesseract when the server has no OCR model, or with `engine` `tesseract`); decode closed at 55 ms a token
    (the user's decision).
    Open: JPEG pixel rows differ from the oracle's in 0.24% of values (up to 2 levels, the resize), so the describe answers are close but
    not identical; not re-checked since libjpeg is used everywhere.
    **Other OCR models (the user asked for DeepSeek-OCR, 2026-12-31; from the cards):** olmOCR-bench as each card gives it
    (different harnesses): DeepSeek-OCR 75.4 (in Chandra's table), Surya 2.5 83.7, Chandra 2 85.8 (Dutch 88.6% in its own language test);
    Nanonets-OCR2 has no figure on its card. To do, in this order:
    (a) Surya 2.5 (0.7B) is served beside Nanonets, which stays the default (ARCHITECTURE.md section 15). Open: **Chandra 2 (4B)** as a
    third (`qwen3_5` with its vision tower, as Surya): it read about as well (cookbook page 1 word wrong, on its side 12, A4 page 0) and is
    larger; it thinks before it answers with its chat template: turn that off or drop it. OCRia-1 (4B) is another candidate.
    (b) **DeepSeek-OCR** (MIT, 6.7 GB BF16; DeepSeek-OCR-2, Apache-2.0, has the same decoder): new engine work: the vision side is SAM ViT-B
    then CLIP-L with a 16x compressor, the decoder a 12-layer DeepSeek-V2 MoE (hidden 1280, 64 experts, 6 a token, no MLA). Its strength is
    few picture tokens a page (speed), not accuracy: only if (a) does not do, or for speed.

21. **`tools/models/rebuild-models.pl`** (rebuilds `/models` from its manifest under `--stage`). Open: the chat GGUFs have `none`
    sources (their conversion recipes are not recorded, and the ROCmFP4 chat files are not the default recipe); the embeddinggemma file is
    not ggml-org's; the directories are listed, not built; the `convert` path has no entry, so it is untested. `combined-test/` and
    `qwen3tts-talker-f32.gguf` are cleanup candidates (the user decides).

22. **Live speech recognition (Nemotron streaming; English, and the 40-locale successor's en-US).** Served (`--nemotron`), the web mic
    streams into aicli's message box. Decisions: R=1 for English, R=3 for the successor; the web mic's revision window 8 s; the
    transport is our own HTTP stream with SSE. Open:
    - The legacy `/voice` fallback: FLM through `AI_ASR_FILE_URL` (aicli `acd05dd`): not run against a live FLM (the host's `flm` service
      and the broker's `.env`).
    - Browser checks not run here: `aicli.git/tools/ui-check/live-mic.js`, the per-recording socket and its cancel, the "transcribing, N s
      behind" line, a real mic during a chat's prefill (measured in-process: the last words 1.5 s after the audio during an 18.6k-token
      prefill).
    - The browser to aicli hops are not measured. Look-ahead 0 would show words about 0.2 s sooner without revision (accuracy not
      measured).
    - Web mic limits: the box is read-only while the mic is on, tentative words are not greyed, stopping waits up to 20 s.
    - The successor's other 39 locales are not checked on any clip.
    - Minor: the idle sweep of streams runs only when a stream opens; resampling is linear for rates that are not multiples of 16 kHz.

23. **Jobs over a restart: the image and audio jobs are kept** (ARCHITECTURE.md section 13). Open: a job starts again from step 1 (a
    1024 x 1024 dev picture loses up to 12 minutes): the latents and the step saved every few steps would let it go on, an engine change
    (`f2dev_job`); a restart of aicli itself still ends its jobs; the OCR jobs are in memory only; the account key is `X-Remote-User`
    until item 15 i lands.

25. **Vision model choice: measured, the user's decision open.** 14 questions on 8 pictures (a page of notes, a card, a table, a chart, shapes to
    count, an OpenSCAD four-view render, two generated pictures with faults, two photos), temperature 0, one run each on the live server
    (2026-12-26), read by hand. Right answers with thinking off / low, and the median seconds an answer: qwen4 13 / 13 (7.2 / 7.4 s),
    Qwen3.8-27B 13 / 14 (32 / 38 s), Qwen3.5-4B 11 / 11 (7.7 / 13 s), Gemma 4 26B 10 / 12 (3.0 / 15 s), Qwen3.6-35B-A3B 10 / 11 (7.1 / 15 s;
    one answer looped to the token limit). Gemma gives a picture about 280 tokens where the Qwens give a 1024 x 1024 one about 1050. No
    model saw that the signs in a picture were doubled, only that their text was garbled. Proposed: qwen4 as the vision model (aicli's
    setting, or `AI_VISION_MODEL`); it is 42 GB and takes about 45 s to load, the 4B 3 GB.

26. **Gemma 4 vision: served** (`NAME.mmproj.gguf`; the tower's 30 stages and the 16 greedy tokens match transformers). Open (low
    priority): on the BF16 vase picture the greedy text diverges from transformers after "motifs"; the processor's rows differ by 6e-4
    and one-level pixel flips move the soft tokens by up to 1.8, so the pixel rounding decides it, not the tower.

27. **MedGemma 2 26B-A4B: served**, asked through aicli's `ask_medical` (ARCHITECTURE.md section 16). Open:
    - A picture through `ask_medical` is not tried.
    - No greedy text check against transformers (the BF16 model on the CPU needs about 52 GB); the gemma4 path is the one checked.
    - A `null` tool-call argument renders as `[]` (transformers: `null`): a Perl undef reaches Minijinja as undefined, not none. A fix
      in perl-minijinja-xs (undef inside lists and hashes as none) changes every model's templates, so it needs its own check.

28. **TranslateGemma: served.** Open: a real `.doc` through aicli (catdoc is in its image, untested).

29. **OpenSCAD through aicli** (the general part of item 19 (a)): the tools `openscad` and `openscad_fit`, BOSL2 in the image, and the
    fine-tune `OpenSCAD-Code-Qwen3.5-9B-Q4_0_ROCMFP4` (not checked against a reference). Measured 2026-12-23 to 25
    (`/data/openscad-bench`): use qwen4 at `low`. It makes simple parts (a box and lid in 57 s, a jar with a screw cap in 227 s with
    the tools); the 27B is right but too slow, Qwen3.6-35B places parts wrong, the 9B loops. No model here makes the maze puzzle's mating
    parts: four runs, none usable, differing more by luck than by the tools. Not worth more runs with qwen4.
    Open: the other models with the tools, a print.
30. **NVIDIA PhysicsNeMo (requested 2026-12-28, not started).** The user asked for it on the to-do list. Open: what it contains (models,
    checkpoints, licences) and which of them fit the engine's rules (gfx1151, zero copy, a device path checked against a reference).

31. **Health monitoring in the server** (the user's idea, 2026-12-31, after the machine reset itself at 12:47 with no log left; `/var/log` on
    the host is a tmpfs). The sampler, the API, the volume (ARCHITECTURE.md section 18) and the aicli panel are in (2026-12-31). Open: a `/health`
    command and a tool for the model, a look on a real phone. The text below is the plan.
    - **Measured (5 reads a second):** all sources below together take under 1 ms a round and 0.6% of one core (in Perl). The GPU driver's
      `gpu_metrics` (v3.0, 264 bytes) has a new value at every read (0.6 ms): temperatures, power of the socket, clocks, activity,
      and by the driver's header the throttle counters; which field is which is still to be checked. `power1_average` and
      `freq1_input` are also new each time; `gpu_busy_percent` changed in 6 of 60 reads (idle), the temperatures in 11 to 18 of 60.
      An SSD's temperature takes 12 ms (a command to the drive): every 10 s only. A sync to `/data` takes 5.4 ms. CPU energy (RAPL) is not readable here.
    - **Sampler:** one C++ thread in `libinference` (`src/health.cpp`), not Perl: the server's loop stands still during a picture's step
      or a model load. It keeps the last 10 minutes in a ring in memory. A record: time, CPU and GPU temperature, power, GPU load and clock, CPU load, free memory,
      GTT, throttling, and what the server does (model and phase, set by the server), so a crash can be tied to the work.
      A driver that hangs can hold a read: the thread notes the time of each read, and the gap shows.
    - **Disk:** `/health` in the container, a docker volume of its own (`run.sh`; `HEALTH_DIR` for a host folder). A text line per sample, synced
      each time while the GPU works, once a second when idle. About 50 MB a day (estimate): 7 days whole, then
      minimum, mean and maximum per 10 s for 90 days (about 120 MB). A start after a crash (another boot ID, no clean stop) logs the last 10 s before it.
      The volume's disk full: it says so and goes on in memory.
    - **API:** C and XS: `health_start`, `health_stop`, `health_now`, `health_since`. HTTP, all `light`: `GET /v1/health/now`, `GET /v1/health/history?since=&step=`,
      `GET /v1/health/crashes`; the same figures in `/metrics` and `/v1/status`. `GET /health` stays as it is. An answer can wait for a
      picture's step; the samples do not, so `since` fills the gap.
    - **aicli:** a health panel from the menu: the figures now, and lines for temperature, power, GPU and CPU load and memory over 10 minutes, a day, a week; the
      models that ran below them; a mark at each crash. The page's server asks once for all pages, once a second while a panel is open, not at all otherwise. A `/health` command and a tool
      for the model can follow.
    - **Kernel messages** (the GPU driver's resets, memory errors) in the same volume: not done (the user's decision, 2027-01-01).
    - **Stages, each with its check:** (1) sampler, file, C API: the samples keep their 200 ms during a picture and a model load, a killed process loses at most one line, tokens a second
      unchanged; (2) XS, HTTP, volume, `temps.pl` out: deploy; (3) the aicli panel, at 360 and 1280 px in both themes: deploy.
    - **Decided (2026-12-31):** every login sees the machine's figures, the model names only the role `aicli-operator`.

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
- hipBLASLt's FP32-output plans: the tuner's first candidate is about 5.5 TFLOPS on the DiT shapes. The FLUX.2 two-part products name a
  faster one (`blt::kSplitAlgo`); any other FP32-output large product is worth the same (`SD_BLT_CALIBRATE=1`, `sd_gemm_bench`).
  Its products with in = 16384 would be faster split in two (not tried).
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
family (needs a config-driven UNet), MoGe-2, the Qwen-Image InstantX ControlNet Union (Qwen-Image 1 only), the Lightning LoRAs,
Qwen-Image-Edit 2509 (the same tensors and shapes as Qwen-Image 1 behind the prefix `model.diffusion_model.`), Lotus depth,
`full_encoder_small_decoder` (probably a narrower FLUX.2 decoder; not checked), the TRELLIS int8 ConvRot files, and Pixal3D (one view
and multi-view, int8 ConvRot): TRELLIS.2's blocks, with a `proj_linear` (2048 to 1536) added beside each cross-attention (headers
compared 2026-12-27).

Decisions (2026-11-20): the component API and node package are on hold until the engine supports the models. Ours would be the step set
ComfyUI's nodes call (encode text, sample, decode). The image models stay BF16 (or F32); FP8 sources stay FP8.

## Decisions by the user

- 2026-12-28: the Direct3D detail stage is to be built, with the colour photo as its picture.
- 2026-12-28: a yes-or-no question left unanswered counts as yes (AGENTS.md).
- 2026-12-25: the FLUX.2 klein 4B and 9B BF16 models take hipBLASLt's fast kernel by name, although their pictures then differ in
  rounding from the earlier ones. The image and audio jobs are kept over a restart, in `/mnt/data3/rocm-jobs`.
- 2026-12-24: dev runs its 28 steps without the Turbo LoRA by default (the user dislikes its doubled shapes).
- 2026-12-22: a job's prompt expansion runs alone on the expander's queue so a caption stays the same; `expand_seed` sets it (a number or
  `random`), 0 by default. A dev job's start (LoRA, text stage) runs off the server's loop so chat is never blocked.
- 2026-12-18: Z-Image-Turbo's 1024 pass mark is 27 dB against diffusers. The Qwen-Image 1 VAE is not worth optimizing. The OCR decode
  closes at 55 ms a token, with no requantised weight path.
- 2026-12-17: the two-part BF16 products are the default for the all-BF16 FLUX.2 models (klein 4B, klein 9B BF16), for the edit's
  accuracy.
- 2026-12-16: dev keeps the original's results: FP8 stays the default, the NVFP4 lo product stays, dev speed work must be
  bit-identical, and dev speed is tabled. The edit checks use f32 references (the attention-matched ones stay a diagnostic)..
- 2026-12-15: float64 stays on the oracles only; the engine has no float64 path.
- 2026-12-14: an idle conversation's KV is not offloaded to make room (an idle model is evicted whole).
- 2026-12-13: qwen4 with thinking off rarely calls tools (1 of 8 against 8 of 8 at `low`): the model's behaviour, accepted; `low` for
  tool use. The date is not in aicli's system prompt (the `datetime` tool gives it).
- 2026-12-09: speech output stays Qwen3-TTS, no fallback voice. Live speech: R=1 default; the CLI's live input later; the `/voice`
  fallback is FLM through `AI_ASR_FILE_URL`. The 30B transcribe model is later (Tabled); the 40-locale successor first.
- 2026-12-07: Qwen4-35B-A3B finished, its open points accepted as they stand (the logits at 2,314 tokens miss the approved bar by
  0.0007; MoE gating, the DeltaNet gate and the layer-2 PLE table unchecked, the fork's graph the oracle; one draft a pass by a host
  rule; expert sharing off; the MTP head dense). A chat request during an image job is slowed, not held. `make regress-full` retired.
- 2026-12-06: the Qwen4 verifier's bars are the minimum over the fork's perturbation floors.
- 2026-12-04: aicli's vision fallback is Qwen3.5-4B; pictures are not capped (`max_pixels` only when given).
- 2026-12-03: MiniMax-H3-Image's default is the exact path.
- 2026-12-02: new scripts are Perl (AGENTS.md).
- 2026-11-29: the OCR's temporal positions follow transformers 5.5.1; pictures are rotated by their EXIF orientation (the oracle's
  checks on such photos use the rotated picture).
- 2026-11-26: 3D printing: hollow prints with walls of at least 2 mm; a solid request stays solid; a model's own hollows are kept; the
  STL is a closed solid by default.
- 2026-11-25: TRELLIS.2 without RemeshMesh.
- 2026-11-16: the speech pieces keep their own prosody; ffmpeg is in the image; the Q8_0 predictor is an option (BF16 default);
  Gemma-4's prefill keeps fp32; request logs roll over each hour; KV snapshots during prefill for the CPU-only models (done for GLM).
- 2026-11-14: the image models load from the original checkpoints, not GGUF; the DiT's BF16 stays the default (mixed Q8_0 an option).

## Tabled

- Qwen3.8-2.4T-A95B; the memory measurement of the deployment's GPU pins.
- FLUX.2 dev speed (2026-12-16): FP8 at 21.65 s a step at 1024 px (about 22.8 s through the server); NVFP4 28 s a step and not dev's
  default.
- The CLI's live input (2026-12-09): `/voice` records the whole file before it sends.
- NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (offline speech LLM, for the file route): needs its audio encoder, projector, prompt format and
  the NemotronH backbone; BF16 about 67 GB, so FP8 or NVFP4 first. Not downloaded.
- GLM-5.3-Flash's speed work, CPU KV store and CPU measurement.
- Older architectures: gpt-oss, deepseek2, glm4, phi3, gemma2 / gemma3, Mistral.
- The ROCmFP4_FAST WMMA kernel work (2026-11-04).
- A CPAN release of ROCm::Inference, Minijinja and Web::Route (the Docker image builds them from source).
- The FLUX.2 klein float path for bit-level parity with diffusers (the bf16 noise floor is the current state).

## Tried and rejected (measured; do not repeat without a new idea)

- Closing the GGUF lock window (2026-12-24, not built): a GGUF's pages are locked only after the read-ahead, but over 89 logged loads
  that part takes 2.2 s in the median, and `room_for` now refuses the load that took 422 s. `make_room` would count the model twice
  unless the server learned what is locked. Take it up if a `load` line shows many seconds after a `read-ahead` line with memory free.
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
