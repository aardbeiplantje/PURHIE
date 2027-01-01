# --- Configuration ---
ROCM_PATH ?= /opt/rocm
HIPCC     := $(ROCM_PATH)/bin/hipcc
CLANG     := $(wildcard $(ROCM_PATH)/core-*/lib/llvm/bin/clang++) $(ROCM_PATH)/lib/llvm/bin/clang++
CLANG     := $(firstword $(CLANG))

ARCH      := gfx1151

# Directories
SRCDIR     := src
BUILDDIR   := build
OBJDIR     := $(BUILDDIR)/obj
BINDIR     := $(BUILDDIR)
CODIR      := $(BUILDDIR)/co
SRCDIR     := src
TESTSDIR   := tests

# Host C++ flags (no offloading)
CXXFLAGS  := -O3 -Wall -I$(ROCM_PATH)/include -I$(SRCDIR) -D__HIP_PLATFORM_AMD__ -D__HIP_ENABLE_AMD_HSA__
# the host float engines (qwen3tts, the codec, whisper, mel, audio): AVX-512 for the reductions and the convolutions
HOST_SIMD := -mavx2 -mfma -mf16c -mavx512f -mavx512vl -mavx512bw -mavx512dq

# Device/HIP kernel flags (with offloading)
HIPFLAGS  := -Xarch_device -mno-wavefrontsize64 -isystem $(ROCM_PATH)/include --rocm-path=$(ROCM_PATH) -O3 --offload-arch=$(ARCH) --genco -D__HIP_PLATFORM_AMD__ -D__HIP_ENABLE_AMD_HSA__

LDFLAGS   := -L$(ROCM_PATH)/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -lpthread -lz -ljpeg -Wl,-rpath,$(ROCM_PATH)/lib

# 16 jobs at once (the host's 16 cores) unless the command line gives its own -j
ifeq ($(filter -j%,$(MAKEFLAGS)),)
MAKEFLAGS += -j16
endif

# every header in src/: a library object is rebuilt when any of them changes
LIB_HDRS := $(wildcard $(SRCDIR)/*.h $(SRCDIR)/*.hpp $(SRCDIR)/*.inc $(SRCDIR)/third_party/*.h)

# `all` is the default goal; its rule is at the end of the file, after every variable it names is defined
.DEFAULT_GOAL := all

# Ensure build directories exist
$(shell mkdir -p $(OBJDIR) $(BINDIR) $(CODIR))

# --- Demos ---

# WMMA matmul (FP16): uses hipModuleLoadData + mmap zero-copy
WMMA_SRC  = $(SRCDIR)/wmma_kernel.hip
WMMA_CO   = $(CODIR)/wmma_kernel.co
WMMA_OBJ  = $(OBJDIR)/wmma_main.o
WMMA_TARGET = $(BINDIR)/wmma_matmul

# WMMA matmul (FP4 ROCmFP4): FP4 dequant via DP4A perm + WMMA FP16
WMMA_FP4_SRC  = $(SRCDIR)/wmma_kernel_fp4.hip
WMMA_FP4_CO   = $(CODIR)/wmma_kernel_fp4.co
WMMA_FP4_OBJ  = $(OBJDIR)/wmma_main_fp4.o
WMMA_FP4_TARGET = $(BINDIR)/wmma_matmul_fp4

# WMMA matmul (FP4 native): uses __builtin_amdgcn_wmma_f32_32x16x128_f4
WMMA_FP4_NATIVE_SRC  = $(SRCDIR)/wmma_kernel_fp4_native.hip
WMMA_FP4_NATIVE_CO   = $(CODIR)/wmma_kernel_fp4_native.co
WMMA_FP4_NATIVE_OBJ  = $(OBJDIR)/wmma_main_fp4_native.o
WMMA_FP4_NATIVE_TARGET = $(BINDIR)/wmma_matmul_fp4_native

# FP4 Matmul Benchmark
BENCH_TARGET = $(BINDIR)/wmma_bench
BENCH_HOST = $(OBJDIR)/wmma_bench_main.o
BENCH_LUT_CO = $(CODIR)/wmma_bench_fp4_lut.co

# Phase 1: GGUF mmap reader — no standalone demo binary

# Phase 3: KV cache manager + zero-copy self-test on hardware
KV_VERIFY    = $(BINDIR)/kv_verify

# Phase 3: FP16 WMMA GEMM verification harness (CPU reference vs GPU kernel)
GEMM_VERIFY  = $(BINDIR)/gemm_verify

# Phase 3: RMSNorm / RoPE / masked-softmax verification harnesses
LAYERNORM_VERIFY = $(BINDIR)/layernorm_verify
ROPE_VERIFY      = $(BINDIR)/rope_verify
SOFTMAX_VERIFY   = $(BINDIR)/softmax_verify

# Phase 3: FP16 activation x Codebook10-FP4 weight GEMM verification (the projection path)
ACTFP4_VERIFY    = $(BINDIR)/actfp4_verify

# Phase 9: Tokenizer verification
TOKENIZER_VERIFY = $(BINDIR)/tokenizer_verify
# GGUF tokenizer vs llama.cpp token ids (tests/data/*_tokenizer.tsv from tools/gen_tokenizer_ref.py)
TOKENIZER_GGUF_VERIFY = $(BINDIR)/tokenizer_gguf_verify
# tokenizer.json (Hugging Face) against the tokenizers library's ids (tests/data/mistral_small31_tokenizer.tsv from tools/gen_tokenizer_hf_ref.py)
TOKENIZER_HF_VERIFY = $(BINDIR)/tokenizer_hf_verify
SAMPLER_VERIFY = $(BINDIR)/sampler_verify
HEALTH_VERIFY = $(BINDIR)/health_verify
# Engine generation API on a real model; run from build/co
GENERATE_VERIFY = $(BINDIR)/generate_verify
EVENTS_TEST = $(BINDIR)/events_test
QWEN4EXP_VERIFY = $(BINDIR)/qwen4exp_verify
QSA_PARTIAL_VERIFY = $(BINDIR)/qsa_partial_verify  # the QSA sparse partial vs a host reference, and its time (tests/qsa_partial_verify.cpp)
EXPERT_SHARE_VERIFY = $(BINDIR)/expert_share_verify  # a verify pass's expert matvecs with each expert read once vs one kernel per entry, bitwise (tests/expert_share_verify.cpp)
HC_UP_FUSED_VERIFY = $(BINDIR)/hc_up_fused_verify  # the fused hc up projection (Q8_0 / ROCmFP4_FAST) vs hc_lowrank + matvec (tests/hc_up_fused_verify.cpp)
QSA_SELECT_VERIFY = $(BINDIR)/qsa_select_verify  # the QSA indexer's selection vs a host reference of its cut, with ties (tests/qsa_select_verify.cpp)
GLM5NEXT_VERIFY = $(BINDIR)/glm5next_verify
MTP_VERIFY = $(BINDIR)/mtp_verify
MTP_OWN_VERIFY = $(BINDIR)/mtp_own_verify
# Older end-to-end smoke test with per-step top-5 logits; run from build/co
E2E_TEST = $(BINDIR)/inference_e2e_test
# WMMA operand layout on the hardware (Phase 20 W1); self-contained
WMMA_LAYOUT_VERIFY = $(BINDIR)/wmma_layout_verify
# Cold-cache matvec bandwidth per tensor role; run from build/co
MATVEC_BENCH = $(BINDIR)/matvec_bench
DEQUANT_VERIFY   = $(BINDIR)/dequant_verify
EXPERT_CPU_BENCH = $(BINDIR)/expert_cpu_bench
IMAGE_VERIFY   = $(BINDIR)/image_verify  # an image file through the processor and the vision tower vs transformers (tests/image_verify.cpp)
MM_VERIFY      = $(BINDIR)/mm_verify  # an image chat through the engine vs transformers (tests/mm_verify.cpp; run from build/co)
MEL_VERIFY     = $(BINDIR)/mel_verify  # whisper's log-mel features vs transformers' WhisperFeatureExtractor (tests/mel_verify.cpp)
WHISPER_VERIFY = $(BINDIR)/whisper_verify  # whisper's encoder and greedy decoder vs transformers (tests/whisper_verify.cpp)
WHISPER_FALLBACK_VERIFY = $(BINDIR)/whisper_fallback_verify  # whisper's long-form temperature fallback and compression ratio (tests/whisper_fallback_verify.cpp)
NEMOTRON_VERIFY = $(BINDIR)/nemotron_verify  # Nemotron speech streaming's host encoder and decoder vs the oracle's dumps for one clip (tests/nemotron_verify.cpp)
NEMOTRON_STREAM_VERIFY = $(BINDIR)/nemotron_stream_verify  # Nemotron's live session fed 80 ms at a time vs the oracle's chunks and streamed text (tests/nemotron_stream_verify.cpp)
NEMOTRON_REVISE_MEASURE = $(BINDIR)/nemotron_revise_measure  # Nemotron's revision tier: live session plus offline revisions over a trailing window, on clips (tests/nemotron_revise_measure.cpp; tools/nemotron_revise.pl scores it)
NEMOTRON_OFFLINE_VERIFY = $(BINDIR)/nemotron_offline_verify  # the offline pass on the device vs the host reference (tests/nemotron_offline_verify.cpp)
NEMOTRON_FUSE_VERIFY = $(BINDIR)/nemotron_fuse_verify  # the 40-locale successor's host path (the prompt projector) vs the oracle's encoder and fused features (tests/nemotron_fuse_verify.cpp)
NEMOTRON_SESSION_REVISE_VERIFY = $(BINDIR)/nemotron_session_revise_verify  # the session's revision tier vs the measurement test's outputs (tests/nemotron_session_revise_verify.cpp)
CODEC_ENCODE_VERIFY = $(BINDIR)/codec_encode_verify  # the speech tokenizer encoder vs qwen-tts (tests/codec_encode_verify.cpp)
SD_IMAGE_VERIFY = $(BINDIR)/sd_image_verify  # the image engine end to end vs the reference image (tests/sd_image_verify.cpp)
SD_JOB_VERIFY = $(BINDIR)/sd_job_verify  # sd-turbo's stepwise generator (the server's image jobs): the bytes equal sd_generate's, the progress guards (tests/sd_job_verify.cpp; run from build/co)
SD_UNET_VERIFY = $(BINDIR)/sd_unet_verify  # the image engine's UNet, one prediction, vs the pipeline (tests/sd_unet_verify.cpp)
SD_VAE_VERIFY = $(BINDIR)/sd_vae_verify  # the image engine's VAE decoder vs diffusers (tests/sd_vae_verify.cpp)
SD_TEXT_VERIFY = $(BINDIR)/sd_text_verify  # the image engine's CLIP tokenizer and text encoder vs transformers (tests/sd_text_verify.cpp)
QWENIMAGE_VERIFY = $(BINDIR)/qwenimage_verify  # Qwen-Image's FP8 linear layers on the device vs a host reference (tests/qwenimage_verify.cpp; run from build/co)
ZIMAGE_1024_VERIFY = $(BINDIR)/zimage_1024_verify  # Z-Image-Turbo at 1024 x 1024 vs diffusers, and the time (tests/zimage_1024_verify.cpp; run from build/co)
QWENIMAGE21_PIPE_VERIFY = $(BINDIR)/qwenimage21_pipe_verify  # Qwen-Image 2.1 from the prompt to the image vs diffusers, stage by stage (tests/qwenimage21_pipe_verify.cpp; run from build/co)
ALP_LM_VERIFY = $(BINDIR)/alpamayo_lm_verify  # Alpamayo 2 Super's backbone layer 0 and the final norm on the device vs tools/alpamayo2/lm_layer_ref.py (tests/alpamayo_lm_verify.cpp; run from build/co)
ALP_VISION_VERIFY = $(BINDIR)/alpamayo_vision_verify  # Alpamayo 2 Super's vision tower on the device vs tools/alpamayo2/vision_ref.py (tests/alpamayo_vision_verify.cpp; run from build/co)
ALP_EXPERT_VERIFY = $(BINDIR)/alpamayo_expert_verify  # Alpamayo 2 Super's action expert on the device vs tools/alpamayo2/expert_ref.py (tests/alpamayo_expert_verify.cpp; run from build/co)
QWENIMAGE21_EDIT_VERIFY = $(BINDIR)/qwenimage21_edit_verify  # Qwen-Image 2.1's image edit vs diffusers, stage by stage (tests/qwenimage21_edit_verify.cpp; run from build/co)
QWENIMAGE_E2E_VERIFY = $(BINDIR)/qwenimage_e2e_verify  # Qwen-Image 1 end to end: the prompt to a 256 x 256 image (CFG 4) vs diffusers in fp32 (tests/qwenimage_e2e_verify.cpp; run from build/co)
OCR_VISION_VERIFY = $(BINDIR)/ocr_vision_verify  # Nanonets-OCR2-3B's vision tower (Qwen2.5-VL) against transformers: the OCR path's first stage (tests/ocr_vision_verify.cpp; run from build/co)
VISION_GPU_VERIFY = $(BINDIR)/vision_gpu_verify  # the Qwen3.5 vision tower on the device (vision_encode_device) vs the host reference, stage by stage (tests/vision_gpu_verify.cpp; run from build/co)
OCR_LM_VERIFY = $(BINDIR)/ocr_lm_verify  # Nanonets-OCR2-3B's language model (Qwen2, M-RoPE) against transformers: the OCR path's second stage (tests/ocr_lm_verify.cpp; run from build/co)
OCR_GEMV_SKEW_VERIFY = $(BINDIR)/ocr_gemv_skew_verify  # the one-row BF16 product on weight rows at every 2-byte skew from a 16-byte boundary, against float64 (tests/ocr_gemv_skew_verify.cpp; run from build/co)
OCR_PICTURE_VERIFY = $(BINDIR)/ocr_picture_verify  # the OCR path from the picture (processor, vision, language model) against transformers (tests/ocr_picture_verify.cpp; run from build/co)
OCR_API_VERIFY = $(BINDIR)/ocr_api_verify  # the OCR C API (src/qwen25vl_ocr.h) on the test picture (tests/ocr_api_verify.cpp; run from build/co)
ZIMAGE_PIPE_VERIFY = $(BINDIR)/zimage_pipe_verify  # Z-Image-Turbo from the prompt to the image vs the reference (tests/zimage_pipe_verify.cpp; run from build/co)
ZIMAGE_JOB_VERIFY = $(BINDIR)/zimage_job_verify  # Z-Image-Turbo's stepwise generator (the server's image jobs): the bytes equal the one-call run's, the progress guards (tests/zimage_job_verify.cpp; run from build/co)
SD_GEMM_BENCH = $(BINDIR)/sd_gemm_bench  # the BF16 linears at the Z-Image DiT shapes: time, TFLOPS, error (tests/sd_gemm_bench.cpp)
AUDIOLDM2_PIPELINE_VERIFY = $(BINDIR)/audioldm2_pipeline_verify  # the whole AudioLDM 2 pipeline against diffusers (ref_ocean.wav)
AUDIOLDM2_GEN_VERIFY = $(BINDIR)/audioldm2_gen_verify  # the AudioLDM 2 pipeline by stages (the server's audio jobs) equals the whole run (/data/audioldm2-stages)
AUDIOLDM2_VOCODER_VERIFY = $(BINDIR)/audioldm2_vocoder_verify  # the vocoder stage check (/data/audioldm2-stages)
AUDIOLDM2_VAE_VERIFY = $(BINDIR)/audioldm2_vae_verify  # the VAE decoder stage check (/data/audioldm2-stages)
AUDIOLDM2_UNET_VERIFY = $(BINDIR)/audioldm2_unet_verify  # the UNet stage check (/data/audioldm2-stages)
TRELLIS_SS_VERIFY = $(BINDIR)/trellis_ss_verify  # the TRELLIS.2 sparse-structure flow stage check (/data/trellis2/oracle_ss)
TRELLIS_SS_DEC_VERIFY = $(BINDIR)/trellis_ss_dec_verify  # the TRELLIS.2 sparse-structure decoder stage check (/data/trellis2)
TRELLIS_SLAT_VERIFY = $(BINDIR)/trellis_slat_verify  # the TRELLIS.2 shape-SLAT flow stage check (/data/trellis2/oracle_slat)
SPARSE_CONV_VERIFY = $(BINDIR)/sparse_conv_verify  # the engine sparse convolution against FlexGEMM (/data/trellis2/oracle_sparse)
C2S_VERIFY = $(BINDIR)/c2s_verify  # the engine channel-to-spatial upsampling against the python op (/data/trellis2/oracle_sparse)
SDEC_VERIFY = $(BINDIR)/sdec_verify  # the engine shape decoder sparse UNet against the python decoder (/data/trellis2/oracle_sparse)
MESH_VERIFY = $(BINDIR)/mesh_verify  # the engine mesh step (dual grid to mesh) against o-voxel (/data/trellis2/oracle_sparse)
SHAPE_VERIFY = $(BINDIR)/shape_verify  # the engine image-to-shape path (512) against the python pipeline (/data/trellis2/oracle_shape)
CASCADE_VERIFY = $(BINDIR)/cascade_verify  # the engine 1024 cascade against the python pipeline (/data/trellis2/oracle_cascade)
TEX_VERIFY = $(BINDIR)/tex_verify  # the engine texture path (512) against the python pipeline (/data/trellis2/oracle_tex)
TEXTURED_VERIFY = $(BINDIR)/textured_verify  # the end-to-end textured run (512) against the python shape and texture oracles
FILL_VERIFY = $(BINDIR)/fill_verify  # the hole filling of the mesh against CuMesh's fill_holes (/data/trellis2/oracle_fill)
TEX1024_VERIFY = $(BINDIR)/tex1024_verify  # the 1024 texture pass of the cascade against the python pipeline (/data/trellis2/oracle_tex1024)
BAKE_VERIFY = $(BINDIR)/bake_verify  # the UV unwrap, the baked texture and the GLB on the python mesh and texture (/data/trellis2/oracle_fill)
DINOV3_VERIFY = $(BINDIR)/dinov3_verify  # the image encoder (DINOv3 ViT-L/16, ComfyUI's local weights) against transformers (/data/trellis2/oracle_dino)
IMAGE_COND_VERIFY = $(BINDIR)/image_cond_verify  # the image conditioning (PNG, PIL-style Lanczos, normalisation, the encoder) against the python preprocessing (tests/image_cond_verify.cpp)
IMAGE_TO_GLB = $(BINDIR)/image_to_glb  # a real image to a textured GLB on the engine (512 or the 1024 cascade)
SOLID_VERIFY = $(BINDIR)/solid_verify  # the solid rebuild for 3D printing and the manifold simplification (tests/solid_verify.cpp)
SIMPLIFY_VERIFY = $(BINDIR)/simplify_verify  # the device mesh simplification against CuMesh's simplify (/data/trellis2/oracle_simplify)
FLASH_ATTN_BENCH = $(BINDIR)/flash_attn_bench  # the fused fp32 attention on random tokens: time and checksum (SD_ATTN_FLASH=0: the GEMM path)
LINEAR_F8_VERIFY = $(BINDIR)/linear_f8_verify  # the FP8 linear on the matrix units (linear_f8_mx) against the scalar kernel (linear_f8)
STL_VERIFY = $(BINDIR)/stl_verify  # the mesh-only exports (STL, GLB without texture) on a cube (tests/stl_verify.cpp)
IMAGE_ORIENT_VERIFY = $(BINDIR)/image_orient_verify  # the EXIF orientation in the image decoder (tests/image_orient_verify.cpp)
BIREFNET_VERIFY = $(BINDIR)/birefnet_verify  # BiRefNet (background removal) stage by stage against the python model's dumps
FLASH_ATTN_VERIFY = $(BINDIR)/flash_attn_verify  # the fused fp32 attention against a double-precision reference (sampled rows)
CHARTS_VERIFY = $(BINDIR)/charts_verify  # the device chart clustering against CuMesh's chart ids (/data/trellis2/oracle_fill)
UNWRAP_CHARTS_VERIFY = $(BINDIR)/unwrap_charts_verify  # the unwrap with CuMesh's charts against the xatlas default (/data/trellis2/oracle_fill)
TEXTURED_GLB_VERIFY = $(BINDIR)/textured_glb_verify  # the end-to-end textured output (512 or 1024 cascade) as a GLB
AUDIOLDM2_T5_VERIFY = $(BINDIR)/audioldm2_t5_verify  # the T5 encoder stage check (/data/audioldm2-stages)
AUDIOLDM2_CLAP_VERIFY = $(BINDIR)/audioldm2_clap_verify  # the CLAP text encoder stage check (/data/audioldm2-stages)
AUDIOLDM2_PROJECTION_VERIFY = $(BINDIR)/audioldm2_projection_verify  # the projection stage check (/data/audioldm2-stages)
AUDIOLDM2_GPT2_VERIFY = $(BINDIR)/audioldm2_gpt2_verify  # the GPT-2 stage check against the diffusers oracle (/data/audioldm2-stages)
WEIGHTS_LOCK_VERIFY = $(BINDIR)/weights_lock_verify  # a checkpoint's registration locks its pages as they are read in and gives every lock back (tests/weights_lock_verify.cpp FILE.safetensors)
ZIMAGE_BLOCK_DUMP = $(BINDIR)/zimage_block_dump  # one DiT call at 256 px with the per-block dump (ZI_DIT_DUMP); tests/zimage_block_dump.cpp
SPEAKER_VERIFY = $(BINDIR)/speaker_verify  # the TTS speaker encoder and the speaker mel vs qwen-tts (tests/speaker_verify.cpp)
AUDIO_VERIFY = $(BINDIR)/audio_verify  # the band-limited resampler and the WAV decode vs librosa's soxr_hq (tests/audio_verify.cpp)
AUDIO_FLAC_VERIFY = $(BINDIR)/audio_flac_verify  # the FLAC encoder on test signals (tests/audio_flac_verify.cpp; decoded with libsndfile in the check)
QWEN3TTS_VERIFY = $(BINDIR)/qwen3tts_verify  # the TTS talker and code predictor vs qwen-tts (tests/qwen3tts_verify.cpp)
QWEN3TTS_CODEC_VERIFY = $(BINDIR)/qwen3tts_codec_verify  # the TTS codec's decoder vs qwen-tts (tests/qwen3tts_codec_verify.cpp)
CODEC_AFTER_VERIFY = $(BINDIR)/codec_after_verify  # the codec's decode after a reference (the cached state) vs the whole sequence (tests/codec_after_verify.cpp)
TALKER_SAMPLE_VERIFY = $(BINDIR)/talker_sample_verify  # the code predictor's sampler on the device vs the host rule (tests/talker_sample_verify.cpp)
QWEN3TTS_SPEECH_VERIFY = $(BINDIR)/qwen3tts_speech_verify  # the TTS speech (sampling, codec, the cut) vs its checks (tests/qwen3tts_speech_verify.cpp)
MROPE_VERIFY    = $(BINDIR)/mrope_verify  # Qwen3.5's M-RoPE positions vs transformers (tests/mrope_verify.cpp)
VISION_VERIFY   = $(BINDIR)/vision_verify  # the vision tower vs transformers (tests/vision_verify.cpp; reference: /data/vision-ref)
G4V_VERIFY     = $(BINDIR)/gemma4_vision_verify  # Gemma 4's vision tower, host reference vs transformers (tests/gemma4_vision_verify.cpp; reference: /data/gemma4-ref/vase)
G4M_CHECK      = $(BINDIR)/gemma4_mmproj_check  # Gemma 4 vision mmproj GGUF vs its checkpoint, every tensor bit-exact (tests/gemma4_mmproj_check.cpp)
G3V_VERIFY     = $(BINDIR)/gemma3_vision_verify  # Gemma 3's vision tower on the device vs transformers (tests/gemma3_vision_verify.cpp; reference: /data/vision-ref/gemma3-big)
G4P_VERIFY     = $(BINDIR)/gemma4_preprocess_verify  # Gemma 4's image processor on the host vs the processor (tests/gemma4_preprocess_verify.cpp; reference: /data/gemma4-ref/vase-pre)
MATVEC_VERIFY    = $(BINDIR)/matvec_verify
# Phase 20 Step 3c: engine pieces vs the llama.cpp reference activations (ref_dump acts). Run from build/co.
FORWARD_VERIFY   = $(BINDIR)/forward_verify
# Prefill split invariance: a prompt cut anywhere gives the at-once bits (tests/regress.sh); run from build/co
SPLIT_VERIFY     = $(BINDIR)/split_verify
# Perplexity on a text as llama.cpp's llama-perplexity computes it (tests/regress.sh); run from build/co
PERPLEXITY       = $(BINDIR)/perplexity
# Long-context retrieval: a pass key hidden in a long text at several depths (tests/regress.sh); run from build/co
PASSKEY          = $(BINDIR)/passkey
GEMMA4_VERIFY    = $(BINDIR)/gemma4_verify
G4I_VERIFY     = $(BINDIR)/gemma4_image_verify  # Gemma 4 with a picture in the prompt vs transformers (tests/gemma4_image_verify.cpp)
SEQ_VERIFY       = $(BINDIR)/seq_verify
EMBED_VERIFY     = $(BINDIR)/embed_verify

# Phase 3: end-to-end attention block integration test (chains every Phase-3 kernel)
ATTN_VERIFY      = $(BINDIR)/attn_verify
# Decode attention (F16 / Q8_0 cache, per query head / per KV head) vs a CPU reference; no model. Run from build/co
ATTN_DECODE_VERIFY = $(BINDIR)/attn_decode_verify
ATTN_SPLIT_VERIFY = $(BINDIR)/attn_split_verify

# Phase 4: Model architecture kernels

# Phase 4: Inference engine library and demo
INFERENCE_LIB    = $(BUILDDIR)/libinference.a
INFERENCE_DEMO   = $(BINDIR)/inference_demo

# Phase 4: Qwen 3 model library and demo
QWEN_MODEL_LIB   = $(BUILDDIR)/libqwen.a
QWEN_DEMO        = $(BINDIR)/qwen_demo

# --- Build Rules ---

$(WMMA_TARGET): $(WMMA_OBJ) $(WMMA_CO)
	$(CLANG) $(WMMA_OBJ) $(LDFLAGS) -o $@

$(WMMA_FP4_TARGET): $(WMMA_FP4_OBJ) $(WMMA_FP4_CO)
	$(CLANG) $(WMMA_FP4_OBJ) $(LDFLAGS) -o $@

$(WMMA_FP4_NATIVE_TARGET): $(WMMA_FP4_NATIVE_OBJ) $(WMMA_FP4_NATIVE_CO)
	$(CLANG) $(WMMA_FP4_NATIVE_OBJ) $(LDFLAGS) -o $@

# Pattern rule: .hip -> .co (precompiled device code)
$(CODIR)/%.co: $(SRCDIR)/%.hip
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

# Kernels that quantize matvec inputs share the rounding rules in q8_device.h
$(CODIR)/matvec_q.co $(CODIR)/gpu_ops.co $(CODIR)/attention.co $(CODIR)/deltanet.co: $(SRCDIR)/q8_device.h
$(CODIR)/matvec_q.co: $(SRCDIR)/iq_grids.h
$(CODIR)/sd_gpu.co: $(SRCDIR)/trellis_solid_math.h

# Verify minimal test kernel
verify_minimal.co: $(SRCDIR)/verify_minimal.hip
	$(HIPCC) $(HIPFLAGS) -c $< -o $@
	cp $@ $(BINDIR)/

# Host C++ files (.cpp -> .o) -- compiled without device offloading
$(OBJDIR)/%.o: $(SRCDIR)/%.cpp
	$(CLANG) $(CXXFLAGS) -c $< -o $@

# Benchmark kernels -> .co files (same approach as wmma_matmul)
$(CODIR)/wmma_bench_fp4_dp4a.co: $(SRCDIR)/wmma_bench_fp4_dp4a.hip
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

$(CODIR)/wmma_bench_fp4_native.co: $(SRCDIR)/wmma_bench_fp4_native.hip
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

# DP4A hardware intrinsics kernel (uses __builtin_amdgcn_perm + sudot4)
$(CODIR)/wmma_bench_fp4_dp4a_hardware.co: $(SRCDIR)/wmma_bench_fp4_dp4a_hardware.hip
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

# Build the benchmark binary (links host .o, loads .co at runtime)
$(BENCH_TARGET): $(BENCH_HOST) $(CODIR)/wmma_bench_fp4_dp4a.co $(CODIR)/wmma_bench_fp4_dp4a_hardware.co $(CODIR)/wmma_bench_fp4_native.co $(BENCH_LUT_CO)
	$(CLANG) $(BENCH_HOST) $(LDFLAGS) -o $@

# Phase 3 verify: KV cache manager + zero-copy self-test (loads kv_cache_kernel.co at runtime)
$(KV_VERIFY): $(SRCDIR)/kv_cache.cpp $(TESTSDIR)/kv_verify.cpp $(SRCDIR)/kv_cache.h $(CODIR)/kv_cache_kernel.co
	$(CLANG) $(CXXFLAGS) -I. $(SRCDIR)/kv_cache.cpp $(TESTSDIR)/kv_verify.cpp $(LDFLAGS) -o $@

# Phase 3 verify: FP16 WMMA GEMM vs CPU reference over /dev/shm (loads fp16_gemm.co at runtime)
$(GEMM_VERIFY): $(TESTSDIR)/gemm_verify.cpp $(CODIR)/fp16_gemm.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/gemm_verify.cpp $(LDFLAGS) -o $@

# Phase 3 verify: RMSNorm kernel vs CPU reference (loads layernorm.co at runtime)
$(LAYERNORM_VERIFY): $(TESTSDIR)/layernorm_verify.cpp $(CODIR)/layernorm.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/layernorm_verify.cpp $(LDFLAGS) -o $@

# Phase 3 verify: RoPE rotate-half kernel vs CPU reference (loads rope_embedding.co at runtime)
$(ROPE_VERIFY): $(TESTSDIR)/rope_verify.cpp $(CODIR)/rope_embedding.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/rope_verify.cpp $(LDFLAGS) -o $@

# Phase 3 verify: masked row-softmax vs CPU reference (loads softmax_masked.co at runtime)
$(SOFTMAX_VERIFY): $(TESTSDIR)/softmax_verify.cpp $(CODIR)/softmax_masked.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/softmax_verify.cpp $(LDFLAGS) -o $@

# Phase 3 verify: Act x FP4 GEMM vs CPU reference over /dev/shm (loads gemm_act_fp4.co at runtime)
$(ACTFP4_VERIFY): $(TESTSDIR)/actfp4_verify.cpp $(CODIR)/gemm_act_fp4.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/actfp4_verify.cpp $(LDFLAGS) -o $@

# Phase 9: Tokenizer verification (no .co files needed)
$(EXPERT_CPU_BENCH): $(TESTSDIR)/expert_cpu_bench.cpp $(SRCDIR)/expert_cpu.cpp $(SRCDIR)/expert_cpu.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/expert_cpu_bench.cpp $(SRCDIR)/expert_cpu.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp -lpthread -o $@

$(MEL_VERIFY): $(TESTSDIR)/mel_verify.cpp $(SRCDIR)/mel.cpp $(SRCDIR)/mel.h
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/mel_verify.cpp $(SRCDIR)/mel.cpp -o $@

$(QWEN3TTS_SPEECH_VERIFY): $(TESTSDIR)/qwen3tts_speech_verify.cpp $(SRCDIR)/qwen3tts.cpp $(SRCDIR)/mel.cpp $(SRCDIR)/mel.h $(SRCDIR)/qwen3tts.h $(SRCDIR)/qwen3tts_speech.cpp $(SRCDIR)/qwen3tts_speech.h $(SRCDIR)/qwen3tts_codec.cpp $(SRCDIR)/qwen3tts_codec.h $(SRCDIR)/tokenizer.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/qwen3tts_speech_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -Wl,-rpath,/opt/rocm/lib -fopenmp -o $@

$(SD_IMAGE_VERIFY): $(TESTSDIR)/sd_image_verify.cpp $(SRCDIR)/sd.cpp $(SRCDIR)/sd.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/sd_image_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -lz -Wl,-rpath,/opt/rocm/lib -fopenmp -o $@

$(SD_JOB_VERIFY): $(TESTSDIR)/sd_job_verify.cpp $(SRCDIR)/sd.cpp $(SRCDIR)/sd.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/sd_job_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -lz -Wl,-rpath,/opt/rocm/lib -fopenmp -o $@

$(SD_UNET_VERIFY): $(TESTSDIR)/sd_unet_verify.cpp $(SRCDIR)/sd.cpp $(SRCDIR)/sd.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/sd_unet_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -lz -Wl,-rpath,/opt/rocm/lib -fopenmp -o $@

$(SD_VAE_VERIFY): $(TESTSDIR)/sd_vae_verify.cpp $(SRCDIR)/sd.cpp $(SRCDIR)/sd.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/sd_vae_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -lz -Wl,-rpath,/opt/rocm/lib -fopenmp -o $@

$(SD_TEXT_VERIFY): $(TESTSDIR)/sd_text_verify.cpp $(SRCDIR)/sd.cpp $(SRCDIR)/sd.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/sd_text_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -lz -Wl,-rpath,/opt/rocm/lib -fopenmp -o $@

$(SPEAKER_VERIFY): $(TESTSDIR)/speaker_verify.cpp $(SRCDIR)/qwen3tts.cpp $(SRCDIR)/qwen3tts.h $(SRCDIR)/mel.cpp $(SRCDIR)/mel.h $(SRCDIR)/tokenizer.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/speaker_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -Wl,-rpath,/opt/rocm/lib -fopenmp -o $@

$(CODEC_ENCODE_VERIFY): $(TESTSDIR)/codec_encode_verify.cpp $(SRCDIR)/qwen3tts_codec.cpp $(SRCDIR)/qwen3tts_codec.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/codec_encode_verify.cpp $(SRCDIR)/qwen3tts_codec.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o $(LDFLAGS) -o $@

$(CODEC_AFTER_VERIFY): $(TESTSDIR)/codec_after_verify.cpp $(SRCDIR)/qwen3tts_codec.cpp $(SRCDIR)/qwen3tts_codec.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/codec_after_verify.cpp $(SRCDIR)/qwen3tts_codec.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o $(LDFLAGS) -o $@

$(QWEN3TTS_CODEC_VERIFY): $(TESTSDIR)/qwen3tts_codec_verify.cpp $(SRCDIR)/qwen3tts_codec.cpp $(SRCDIR)/qwen3tts_codec.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/qwen3tts_codec_verify.cpp $(SRCDIR)/qwen3tts_codec.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o $(LDFLAGS) -o $@

$(TALKER_SAMPLE_VERIFY): $(TESTSDIR)/talker_sample_verify.cpp $(SRCDIR)/talker_gpu.hip
	$(HIPCC) -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ $(TESTSDIR)/talker_sample_verify.cpp -o $@

$(QWEN3TTS_VERIFY): $(TESTSDIR)/qwen3tts_verify.cpp $(SRCDIR)/qwen3tts.cpp $(SRCDIR)/mel.cpp $(SRCDIR)/mel.h $(SRCDIR)/qwen3tts.h $(SRCDIR)/tokenizer.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/qwen3tts_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -Wl,-rpath,/opt/rocm/lib -fopenmp -o $@

$(AUDIO_VERIFY): $(TESTSDIR)/audio_verify.cpp $(SRCDIR)/audio.cpp $(SRCDIR)/audio.h
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/audio_verify.cpp $(SRCDIR)/audio.cpp -o $@

$(AUDIO_FLAC_VERIFY): $(TESTSDIR)/audio_flac_verify.cpp $(SRCDIR)/audio.cpp $(SRCDIR)/audio.h
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/audio_flac_verify.cpp $(SRCDIR)/audio.cpp -o $@

$(WHISPER_VERIFY): $(TESTSDIR)/whisper_verify.cpp $(SRCDIR)/whisper.cpp $(SRCDIR)/whisper.h $(SRCDIR)/audio.cpp $(SRCDIR)/audio.h $(SRCDIR)/mel.cpp $(SRCDIR)/mel.h $(SRCDIR)/tokenizer.cpp $(SRCDIR)/tokenizer.h $(SRCDIR)/unicode_flags.inc $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/whisper_verify.cpp $(SRCDIR)/whisper.cpp $(SRCDIR)/audio.cpp $(SRCDIR)/mel.cpp $(SRCDIR)/tokenizer.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp -lz -o $@

$(WHISPER_FALLBACK_VERIFY): $(TESTSDIR)/whisper_fallback_verify.cpp $(SRCDIR)/whisper.cpp $(SRCDIR)/whisper.h $(SRCDIR)/audio.cpp $(SRCDIR)/audio.h $(SRCDIR)/mel.cpp $(SRCDIR)/mel.h $(SRCDIR)/tokenizer.cpp $(SRCDIR)/tokenizer.h $(SRCDIR)/unicode_flags.inc $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/whisper_fallback_verify.cpp $(SRCDIR)/whisper.cpp $(SRCDIR)/audio.cpp $(SRCDIR)/mel.cpp $(SRCDIR)/tokenizer.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp -lz -o $@

NEMOTRON_SRCS = $(SRCDIR)/nemotron_asr.cpp $(SRCDIR)/nemotron_gpu.cpp $(SRCDIR)/nemotron_gpu.hip $(SRCDIR)/nemotron_asr_internal.h $(SRCDIR)/nemotron_asr.h $(SRCDIR)/audio.cpp $(SRCDIR)/audio.h $(SRCDIR)/mel.cpp $(SRCDIR)/mel.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/sd_device.cpp $(SRCDIR)/sd_device.h $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o
NEMOTRON_LINK = $(SRCDIR)/nemotron_asr.cpp $(SRCDIR)/nemotron_gpu.cpp $(SRCDIR)/audio.cpp $(SRCDIR)/mel.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/sd_device.cpp $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o $(LDFLAGS) -fopenmp

$(NEMOTRON_VERIFY): $(TESTSDIR)/nemotron_verify.cpp $(NEMOTRON_SRCS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/nemotron_verify.cpp $(NEMOTRON_LINK) -o $@

$(NEMOTRON_STREAM_VERIFY): $(TESTSDIR)/nemotron_stream_verify.cpp $(NEMOTRON_SRCS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/nemotron_stream_verify.cpp $(NEMOTRON_LINK) -o $@

$(NEMOTRON_REVISE_MEASURE): $(TESTSDIR)/nemotron_revise_measure.cpp $(NEMOTRON_SRCS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/nemotron_revise_measure.cpp $(NEMOTRON_LINK) -o $@

$(NEMOTRON_SESSION_REVISE_VERIFY): $(TESTSDIR)/nemotron_session_revise_verify.cpp $(NEMOTRON_SRCS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/nemotron_session_revise_verify.cpp $(NEMOTRON_LINK) -o $@

$(NEMOTRON_OFFLINE_VERIFY): $(TESTSDIR)/nemotron_offline_verify.cpp $(NEMOTRON_SRCS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/nemotron_offline_verify.cpp $(NEMOTRON_LINK) -o $@

$(NEMOTRON_FUSE_VERIFY): $(TESTSDIR)/nemotron_fuse_verify.cpp $(NEMOTRON_SRCS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/nemotron_fuse_verify.cpp $(NEMOTRON_LINK) -o $@

$(IMAGE_VERIFY): $(TESTSDIR)/image_verify.cpp $(SRCDIR)/image.cpp $(SRCDIR)/image.h $(SRCDIR)/vision.cpp $(SRCDIR)/vision.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/third_party/stb_image.h
	$(CLANG) $(CXXFLAGS) -fopenmp -I. $(TESTSDIR)/image_verify.cpp $(SRCDIR)/image.cpp $(SRCDIR)/vision.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp -ljpeg -o $@

$(MM_VERIFY): $(TESTSDIR)/mm_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -fopenmp -I. $(TESTSDIR)/mm_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -fopenmp -o $@

$(MROPE_VERIFY): $(TESTSDIR)/mrope_verify.cpp $(SRCDIR)/mrope.cpp $(SRCDIR)/mrope.h
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mrope_verify.cpp $(SRCDIR)/mrope.cpp -o $@

$(G4M_CHECK): $(TESTSDIR)/gemma4_mmproj_check.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/safetensors_mmap.cpp
	$(CLANG) $(CXXFLAGS) -I$(SRCDIR) -I. $(TESTSDIR)/gemma4_mmproj_check.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/safetensors_mmap.cpp -o $@

$(G4P_VERIFY): $(TESTSDIR)/gemma4_preprocess_verify.cpp $(SRCDIR)/gemma4_preprocess.cpp $(SRCDIR)/gemma4_preprocess.h
	$(CLANG) $(CXXFLAGS) -fopenmp -I. $(TESTSDIR)/gemma4_preprocess_verify.cpp $(SRCDIR)/gemma4_preprocess.cpp -o $@

$(G3V_VERIFY): $(TESTSDIR)/gemma3_vision_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -fopenmp -I. $(TESTSDIR)/gemma3_vision_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(G4V_VERIFY): $(TESTSDIR)/gemma4_vision_verify.cpp $(SRCDIR)/gemma4_vision.cpp $(SRCDIR)/gemma4_vision.h $(SRCDIR)/safetensors_mmap.cpp $(SRCDIR)/safetensors_mmap.h $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/sd_device.cpp $(SRCDIR)/sd_device.h $(CODIR)/sd_gpu.co $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -fopenmp -I. $(TESTSDIR)/gemma4_vision_verify.cpp $(SRCDIR)/gemma4_vision.cpp $(SRCDIR)/safetensors_mmap.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/sd_device.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(VISION_VERIFY): $(TESTSDIR)/vision_verify.cpp $(SRCDIR)/vision.cpp $(SRCDIR)/vision.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp
	$(CLANG) $(CXXFLAGS) -fopenmp -I. $(TESTSDIR)/vision_verify.cpp $(SRCDIR)/vision.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp -o $@

$(DEQUANT_VERIFY): $(TESTSDIR)/dequant_verify.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/quant_types.h $(SRCDIR)/gguf_mmap.cpp
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/dequant_verify.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp -o $@

$(MATVEC_VERIFY): $(TESTSDIR)/matvec_verify.cpp $(SRCDIR)/qmatvec.cpp $(SRCDIR)/qmatvec.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/matvec_verify.cpp $(SRCDIR)/qmatvec.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/kernel_loader.cpp $(OBJDIR)/kernels_embed.o $(LDFLAGS) -o $@

$(TOKENIZER_VERIFY): $(TESTSDIR)/tokenizer_verify.cpp $(SRCDIR)/tokenizer.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/tokenizer.h $(SRCDIR)/unicode_flags.inc
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/tokenizer_verify.cpp $(SRCDIR)/tokenizer.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/quant_types.cpp $(LDFLAGS) -o $@

$(TOKENIZER_GGUF_VERIFY): $(TESTSDIR)/tokenizer_gguf_verify.cpp $(SRCDIR)/tokenizer.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/tokenizer.h $(SRCDIR)/unicode_flags.inc
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/tokenizer_gguf_verify.cpp $(SRCDIR)/tokenizer.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/quant_types.cpp $(LDFLAGS) -o $@

$(TOKENIZER_HF_VERIFY): $(TESTSDIR)/tokenizer_hf_verify.cpp $(SRCDIR)/tokenizer.cpp $(SRCDIR)/tokenizer_hf.cpp $(SRCDIR)/tokenizer.h $(SRCDIR)/unicode_flags.inc
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/tokenizer_hf_verify.cpp $(SRCDIR)/tokenizer.cpp $(SRCDIR)/tokenizer_hf.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/quant_types.cpp $(LDFLAGS) -o $@

$(SAMPLER_VERIFY): $(TESTSDIR)/sampler_verify.cpp $(SRCDIR)/sampler.cpp $(SRCDIR)/sampler.h
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/sampler_verify.cpp $(SRCDIR)/sampler.cpp -o $@

# health sampler checks: CPU only, no HIP link (tests/health_verify.cpp)
$(HEALTH_VERIFY): $(TESTSDIR)/health_verify.cpp $(SRCDIR)/health.cpp $(SRCDIR)/health.h $(SRCDIR)/inference.h
	$(CLANG) $(CXXFLAGS) -pthread -I. $(TESTSDIR)/health_verify.cpp $(SRCDIR)/health.cpp -pthread -o $@

.PHONY: health_verify
health_verify: $(HEALTH_VERIFY)
	$(HEALTH_VERIFY)

# Phase 3 verify: full attention block chain; loads layernorm/gemm_act_fp4/rope_embedding/kv_cache_store/fp16_gemm/softmax_masked .co files
$(ATTN_VERIFY): $(TESTSDIR)/attn_verify.cpp $(SRCDIR)/kv_cache.cpp $(SRCDIR)/kv_cache.h $(CODIR)/kv_cache_store.co $(CODIR)/gemm_act_fp4.co $(CODIR)/fp16_gemm.co $(CODIR)/layernorm.co $(CODIR)/rope_embedding.co $(CODIR)/softmax_masked.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/attn_verify.cpp $(SRCDIR)/kv_cache.cpp $(LDFLAGS) -o $@

# Phase 4: Inference engine static library
# its objects, one rule each (make -j builds them side by side)
INFERENCE_OBJS = $(OBJDIR)/health.o $(OBJDIR)/inference.o $(OBJDIR)/expert_pager.o $(OBJDIR)/gguf_mmap.o $(OBJDIR)/quant_types.o $(OBJDIR)/quantize.o $(OBJDIR)/quantize_iq.o $(OBJDIR)/kv_cache.o $(OBJDIR)/tokenizer.o $(OBJDIR)/tokenizer_hf.o $(OBJDIR)/sampler.o $(OBJDIR)/sha256.o $(OBJDIR)/model_stage.o
$(INFERENCE_LIB): $(SRCDIR)/inference.cpp $(SRCDIR)/inference.h $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/gguf_mmap.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/quant_types.h $(SRCDIR)/quantize.cpp $(SRCDIR)/quantize.h $(SRCDIR)/quantize_iq.cpp $(SRCDIR)/quantize_iq.h $(SRCDIR)/iq_grids.h $(SRCDIR)/iq_kgrids.h $(SRCDIR)/kv_cache.cpp $(SRCDIR)/kv_cache.h $(SRCDIR)/tokenizer.cpp $(SRCDIR)/tokenizer.h $(SRCDIR)/tokenizer_hf.cpp $(SRCDIR)/unicode_flags.inc $(SRCDIR)/sampler.cpp $(SRCDIR)/sampler.h $(SRCDIR)/qwen_model.h $(SRCDIR)/sha256.cpp $(SRCDIR)/sha256.h $(SRCDIR)/inference_internal.h $(SRCDIR)/model_stage.cpp $(SRCDIR)/model_stage.h $(SRCDIR)/expert_pager.cpp $(SRCDIR)/expert_pager.h $(INFERENCE_OBJS)
	rm -f $@
	ar rcs $@ $(OBJDIR)/health.o $(OBJDIR)/inference.o $(OBJDIR)/gguf_mmap.o $(OBJDIR)/quant_types.o $(OBJDIR)/quantize.o $(OBJDIR)/quantize_iq.o $(OBJDIR)/kv_cache.o $(OBJDIR)/tokenizer.o $(OBJDIR)/tokenizer_hf.o $(OBJDIR)/sampler.o $(OBJDIR)/sha256.o $(OBJDIR)/model_stage.o $(OBJDIR)/expert_pager.o

# The health sampler: CPU only (no HIP), so its own test builds without the device stack.
$(OBJDIR)/health.o: $(SRCDIR)/health.cpp $(SRCDIR)/health.h $(SRCDIR)/inference.h
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/health.cpp -o $(OBJDIR)/health.o

$(OBJDIR)/inference.o: $(SRCDIR)/inference.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/inference.cpp -o $(OBJDIR)/inference.o

$(OBJDIR)/expert_pager.o: $(SRCDIR)/expert_pager.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/expert_pager.cpp -o $(OBJDIR)/expert_pager.o

$(OBJDIR)/gguf_mmap.o: $(SRCDIR)/gguf_mmap.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/gguf_mmap.cpp -o $(OBJDIR)/gguf_mmap.o

$(OBJDIR)/quant_types.o: $(SRCDIR)/quant_types.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/quant_types.cpp -o $(OBJDIR)/quant_types.o

$(OBJDIR)/quantize.o: $(SRCDIR)/quantize.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -ffp-contract=off -I. -fPIC -c $(SRCDIR)/quantize.cpp -o $(OBJDIR)/quantize.o

$(OBJDIR)/quantize_iq.o: $(SRCDIR)/quantize_iq.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -ffp-contract=off -I. -fPIC -c $(SRCDIR)/quantize_iq.cpp -o $(OBJDIR)/quantize_iq.o

$(OBJDIR)/kv_cache.o: $(SRCDIR)/kv_cache.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/kv_cache.cpp -o $(OBJDIR)/kv_cache.o

$(OBJDIR)/tokenizer.o: $(SRCDIR)/tokenizer.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/tokenizer.cpp -o $(OBJDIR)/tokenizer.o

$(OBJDIR)/tokenizer_hf.o: $(SRCDIR)/tokenizer_hf.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/tokenizer_hf.cpp -o $(OBJDIR)/tokenizer_hf.o

$(OBJDIR)/sampler.o: $(SRCDIR)/sampler.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/sampler.cpp -o $(OBJDIR)/sampler.o

$(OBJDIR)/sha256.o: $(SRCDIR)/sha256.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/sha256.cpp -o $(OBJDIR)/sha256.o

$(OBJDIR)/model_stage.o: $(SRCDIR)/model_stage.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/model_stage.cpp -o $(OBJDIR)/model_stage.o

# Inference engine shared library (versioned): the whole engine (both archives, kernels embedded), exporting only
# the public C API (src/libinference.map: inference_*, tokenizer_*, sampler_*)
INFERENCE_SO    = $(BUILDDIR)/libinference.so.1
INFERENCE_SO_1  = $(BUILDDIR)/libinference.so.1.0
$(INFERENCE_SO_1): $(INFERENCE_LIB) $(QWEN_MODEL_LIB) $(SRCDIR)/libinference.map
	$(CLANG) -shared -Wl,-soname,libinference.so.1 -Wl,--version-script=$(SRCDIR)/libinference.map -o $@ \
		-Wl,--whole-archive $(INFERENCE_LIB) $(QWEN_MODEL_LIB) -Wl,--no-whole-archive $(LDFLAGS) -fopenmp -lz
$(INFERENCE_SO): $(INFERENCE_SO_1)
	ln -sf libinference.so.1.0 $@
	ln -sf libinference.so.1 $(BUILDDIR)/libinference.so

# The share of the GPU a process may use, changed while it runs (a preload for any ROCm program: src/gpu_share.cpp). Not
# linked with the HSA runtime on purpose
GPU_SHARE_SO = $(BUILDDIR)/libgpushare.so
$(GPU_SHARE_SO): $(SRCDIR)/gpu_share.cpp
	$(CLANG) -O2 -Wall -fPIC -shared -I/opt/rocm/include -Wl,-soname,libgpushare.so $< -ldl -lpthread -o $@
.PHONY: gpu_share
gpu_share: $(GPU_SHARE_SO)

# log-probabilities of the emitted tokens, against the reference of each position (run logprobs_verify <model>)
LOGPROBS_VERIFY = $(BINDIR)/logprobs_verify
$(LOGPROBS_VERIFY): $(TESTSDIR)/logprobs_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $< -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# KV block store across processes (run tests/store_verify.sh <model>)
STORE_VERIFY = $(BINDIR)/store_verify
$(STORE_VERIFY): $(TESTSDIR)/store_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $< -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# C smoke test of the shared library: plain C, linked against libinference.so only (rpath to build/)
CAPI_SMOKE = $(BINDIR)/capi_smoke
$(CAPI_SMOKE): $(TESTSDIR)/capi_smoke.c $(SRCDIR)/inference.h $(SRCDIR)/sampler.h $(SRCDIR)/tokenizer.h $(INFERENCE_SO)
	cc -std=c99 -Wall -Wextra -O2 -I$(SRCDIR) $< -L$(BUILDDIR) -linference -Wl,-rpath,$(abspath $(BUILDDIR)) -o $@

HEAD_Q8_VERIFY = $(BINDIR)/head_q8_verify
$(HEAD_Q8_VERIFY): $(TESTSDIR)/head_q8_verify.cpp $(SRCDIR)/inference.h $(INFERENCE_SO)
	$(CLANG) $(CXXFLAGS) $< -L$(BUILDDIR) -linference -Wl,-rpath,$(abspath $(BUILDDIR)) -o $@

# pkg-config file
PKGCONFIG = $(BUILDDIR)/rocm-inference.pc
$(PKGCONFIG): $(INFERENCE_SO)
	@echo "prefix=/usr/local" > $@
	@echo "exec_prefix=\$${prefix}" >> $@
	@echo "libdir=\$${exec_prefix}/lib" >> $@
	@echo "includedir=\$${prefix}/include/rocm_inference" >> $@
	@echo "" >> $@
	@echo "Name: rocm-inference" >> $@
	@echo "Description: Zero-copy ROCmFP4 inference engine for Strix Halo" >> $@
	@echo "Version: 1.0" >> $@
	@echo "Libs: -L\$${libdir} -linference" >> $@
	@echo "Cflags: -I\$${includedir}" >> $@

# Installation
PREFIX ?= /usr/local
INSTALL_LIBDIR = $(PREFIX)/lib
INSTALL_INCDIR = $(PREFIX)/include/rocm_inference
INSTALL_PKGCONFIGDIR = $(PREFIX)/lib/pkgconfig

install: $(INFERENCE_SO) $(INFERENCE_LIB) $(PKGCONFIG) $(GPU_SHARE_SO)
	install -d $(DESTDIR)$(INSTALL_LIBDIR) $(DESTDIR)$(INSTALL_INCDIR) $(DESTDIR)$(INSTALL_PKGCONFIGDIR)
	cp -f $(INFERENCE_SO_1) $(GPU_SHARE_SO) $(DESTDIR)$(INSTALL_LIBDIR)/
	ln -sf libinference.so.1.0 $(DESTDIR)$(INSTALL_LIBDIR)/libinference.so.1
	ln -sf libinference.so.1 $(DESTDIR)$(INSTALL_LIBDIR)/libinference.so
	cp -f $(SRCDIR)/inference.h $(SRCDIR)/sampler.h $(SRCDIR)/tokenizer.h $(SRCDIR)/vision.h $(SRCDIR)/image.h $(SRCDIR)/mrope.h $(SRCDIR)/whisper.h $(SRCDIR)/nemotron_asr.h $(SRCDIR)/mel.h $(SRCDIR)/audio.h $(SRCDIR)/qwen3tts.h $(SRCDIR)/qwen3tts_codec.h $(SRCDIR)/qwen3tts_speech.h $(SRCDIR)/sd.h $(SRCDIR)/minimax_pipe.h $(SRCDIR)/zimage_pipe.h $(SRCDIR)/audioldm2_api.h $(SRCDIR)/trellis2_api.h $(SRCDIR)/qwenimage21_pipe.h $(SRCDIR)/qwenimage1_pipe.h $(SRCDIR)/qwen25vl_ocr.h $(SRCDIR)/flux2_api.h $(SRCDIR)/flux2_dev_api.h $(SRCDIR)/gemma4_vision.h $(SRCDIR)/gemma3_vision.h $(SRCDIR)/gemma4_preprocess.h $(DESTDIR)$(INSTALL_INCDIR)/
	sed 's|^prefix=.*|prefix=$(PREFIX)|' $(PKGCONFIG) > $(DESTDIR)$(INSTALL_PKGCONFIGDIR)/rocm-inference.pc

uninstall:
	rm -f $(INSTALL_LIBDIR)/libgpushare.so $(INSTALL_LIBDIR)/libinference.so $(INSTALL_LIBDIR)/libinference.so.1 $(INSTALL_LIBDIR)/libinference.so.1.0
	rm -f $(INSTALL_INCDIR)/inference.h $(INSTALL_INCDIR)/sampler.h $(INSTALL_INCDIR)/tokenizer.h $(INSTALL_INCDIR)/vision.h $(INSTALL_INCDIR)/image.h $(INSTALL_INCDIR)/mrope.h $(INSTALL_INCDIR)/whisper.h $(INSTALL_INCDIR)/nemotron_asr.h $(INSTALL_INCDIR)/mel.h $(INSTALL_INCDIR)/audio.h $(INSTALL_INCDIR)/qwen3tts.h $(INSTALL_INCDIR)/qwen3tts_codec.h $(INSTALL_INCDIR)/qwen3tts_speech.h $(INSTALL_INCDIR)/sd.h $(INSTALL_INCDIR)/minimax_pipe.h $(INSTALL_INCDIR)/zimage_pipe.h $(INSTALL_INCDIR)/audioldm2_api.h $(INSTALL_INCDIR)/trellis2_api.h $(INSTALL_INCDIR)/qwenimage21_pipe.h $(INSTALL_INCDIR)/qwenimage1_pipe.h $(INSTALL_INCDIR)/qwen25vl_ocr.h $(INSTALL_INCDIR)/flux2_api.h $(INSTALL_INCDIR)/flux2_dev_api.h $(INSTALL_INCDIR)/gemma4_vision.h $(INSTALL_INCDIR)/gemma3_vision.h $(INSTALL_INCDIR)/gemma4_preprocess.h
	rm -f $(INSTALL_PKGCONFIGDIR)/rocm-inference.pc

# Phase 4: Qwen 3 model static library
QWEN_SRCS = $(SRCDIR)/qwen_model.cpp $(SRCDIR)/qwen_ops.cpp $(SRCDIR)/qmatvec.cpp $(SRCDIR)/deltanet.cpp $(SRCDIR)/attention.cpp $(SRCDIR)/gpu_ops.cpp $(SRCDIR)/kernel_loader.cpp $(SRCDIR)/glm5_ref.cpp $(SRCDIR)/glm5_gpu.cpp $(SRCDIR)/qsa.cpp $(SRCDIR)/expert_cpu.cpp $(SRCDIR)/vision.cpp $(SRCDIR)/vision_gpu.cpp $(SRCDIR)/gemma4_vision.cpp $(SRCDIR)/gemma3_vision.cpp $(SRCDIR)/gemma4_preprocess.cpp $(SRCDIR)/image.cpp $(SRCDIR)/mrope.cpp $(SRCDIR)/whisper.cpp $(SRCDIR)/mel.cpp $(SRCDIR)/audio.cpp $(SRCDIR)/sd.cpp $(SRCDIR)/sd_device.cpp $(SRCDIR)/minimax_vae.cpp $(SRCDIR)/minimax_dit.cpp $(SRCDIR)/minimax_pipe.cpp $(SRCDIR)/safetensors_mmap.cpp $(SRCDIR)/qwen3tts.cpp $(SRCDIR)/qwen3tts_codec.cpp $(SRCDIR)/qwen3tts_speech.cpp $(SRCDIR)/zimage_dit.cpp $(SRCDIR)/zimage_vae.cpp $(SRCDIR)/zimage_text.cpp $(SRCDIR)/flux2_dit.cpp $(SRCDIR)/flux2_text.cpp $(SRCDIR)/flux2_prompt.cpp $(SRCDIR)/flux2_pipe.cpp $(SRCDIR)/flux2_api.cpp $(SRCDIR)/flux2_dev_api.cpp $(SRCDIR)/zimage_pipe.cpp $(SRCDIR)/audioldm2_gpt2.cpp $(SRCDIR)/audioldm2_projection.cpp $(SRCDIR)/audioldm2_clap.cpp $(SRCDIR)/audioldm2_t5.cpp $(SRCDIR)/audioldm2_unet.cpp $(SRCDIR)/audioldm2_vae.cpp $(SRCDIR)/audioldm2_vocoder.cpp $(SRCDIR)/audioldm2_pipeline.cpp $(SRCDIR)/audioldm2_tokenizer.cpp $(SRCDIR)/audioldm2_api.cpp $(SRCDIR)/qwenimage_text.cpp $(SRCDIR)/qwenimage_dit.cpp $(SRCDIR)/qwenimage_vae.cpp $(SRCDIR)/qwenimage_pipe.cpp $(SRCDIR)/qwenimage21_dit.cpp $(SRCDIR)/qwenimage21_text.cpp $(SRCDIR)/qwenimage21_vae.cpp $(SRCDIR)/qwenimage21_vision.cpp $(SRCDIR)/qwen25vl_vision.cpp $(SRCDIR)/qwen25vl_lm.cpp $(SRCDIR)/qwen25vl_preprocess.cpp $(SRCDIR)/qwen25vl_ocr.cpp $(SRCDIR)/qwenimage21_pipe.cpp $(SRCDIR)/qwenimage1_pipe.cpp $(SRCDIR)/trellis_ss.cpp $(SRCDIR)/trellis_ss_dec.cpp $(SRCDIR)/trellis_slat.cpp $(SRCDIR)/trellis_sdec.cpp $(SRCDIR)/trellis_mesh.cpp $(SRCDIR)/trellis_shape.cpp $(SRCDIR)/trellis_tex.cpp $(SRCDIR)/trellis_fill.cpp $(SRCDIR)/trellis_bake.cpp third_party/xatlas/xatlas.cpp $(SRCDIR)/dinov3.cpp $(SRCDIR)/trellis_image.cpp $(SRCDIR)/trellis_simplify.cpp $(SRCDIR)/trellis_solid.cpp $(SRCDIR)/trellis_charts.cpp $(SRCDIR)/trellis_image_to_3d.cpp $(SRCDIR)/birefnet.cpp $(SRCDIR)/nemotron_asr.cpp $(SRCDIR)/nemotron_gpu.cpp
QWEN_HDRS = $(SRCDIR)/whisper.h $(SRCDIR)/mel.h $(SRCDIR)/qwen3tts.h $(SRCDIR)/qwen3tts_codec.h $(SRCDIR)/qwen3tts_speech.h $(SRCDIR)/vision.h $(SRCDIR)/image.h $(SRCDIR)/mrope.h $(SRCDIR)/third_party/stb_image.h $(SRCDIR)/expert_pager.h $(SRCDIR)/expert_cpu.h $(SRCDIR)/qwen_model.h $(SRCDIR)/qwen_ops.h $(SRCDIR)/qmatvec.h $(SRCDIR)/deltanet.h $(SRCDIR)/attention.h $(SRCDIR)/gpu_ops.h $(SRCDIR)/inference_internal.h $(SRCDIR)/kernel_loader.h $(SRCDIR)/inference_log.h $(SRCDIR)/glm5_ref.h $(SRCDIR)/glm5_gpu.h $(SRCDIR)/qsa.h $(SRCDIR)/image_job.h
# The engine's code objects, embedded in the library (kernels_embed.S, loaded by kernel_loader.cpp)
# attention.hip and matvec_q.hip, the slowest to compile (75 s and 50 s whole), are built in KPARTS parts side by side: part k
# (-DKPART=k) holds every KPARTSth of their kernel instantiations, and kernel_loader.cpp loads every part. KPARTS is also
# kernels_embed.S's and kernel_loader.cpp's count (8). The whole .co (no KPART) stays a target, for the tests that load it.
KPARTS := 8
KPART_IDS := 0 1 2 3 4 5 6 7
ATTN_PARTS = $(foreach k,$(KPART_IDS),$(CODIR)/attention.p$(k).co)
MATVEC_PARTS = $(foreach k,$(KPART_IDS),$(CODIR)/matvec_q.p$(k).co)
$(CODIR)/attention.p%.co: $(SRCDIR)/attention.hip $(SRCDIR)/q8_device.h
	$(HIPCC) $(HIPFLAGS) -DKPART=$* -DKPARTS=$(KPARTS) -c $< -o $@
$(CODIR)/matvec_q.p%.co: $(SRCDIR)/matvec_q.hip $(SRCDIR)/q8_device.h $(SRCDIR)/iq_grids.h
	$(HIPCC) $(HIPFLAGS) -DKPART=$* -DKPARTS=$(KPARTS) -c $< -o $@

ENGINE_COS = $(MATVEC_PARTS) $(CODIR)/gpu_ops.co $(CODIR)/deltanet.co $(ATTN_PARTS) $(CODIR)/glm5_gpu.co $(CODIR)/qsa.co $(CODIR)/talker_gpu.co $(CODIR)/sd_gpu.co $(CODIR)/minimax_vae.co $(CODIR)/codec_gpu.co $(CODIR)/nemotron_gpu.co

$(OBJDIR)/kernels_embed.o: $(SRCDIR)/kernels_embed.S $(ENGINE_COS)
	$(CLANG) -c -DKERNEL_DIR=$(abspath $(CODIR)) $< -o $@

# its objects, one rule each (make -j builds them side by side)
QWEN_OBJS = $(OBJDIR)/qwen_model.o $(OBJDIR)/qwen_ops.o $(OBJDIR)/qmatvec.o $(OBJDIR)/deltanet.o $(OBJDIR)/attention.o $(OBJDIR)/gpu_ops.o $(OBJDIR)/kernel_loader.o $(OBJDIR)/glm5_ref.o $(OBJDIR)/glm5_gpu.o $(OBJDIR)/qsa.o $(OBJDIR)/expert_cpu.o $(OBJDIR)/vision.o $(OBJDIR)/vision_gpu.o $(OBJDIR)/gemma4_vision.o $(OBJDIR)/gemma3_vision.o $(OBJDIR)/gemma4_preprocess.o $(OBJDIR)/image.o $(OBJDIR)/mrope.o $(OBJDIR)/whisper.o $(OBJDIR)/mel.o $(OBJDIR)/audio.o $(OBJDIR)/qwen3tts.o $(OBJDIR)/sd.o $(OBJDIR)/sd_device.o $(OBJDIR)/nemotron_asr.o $(OBJDIR)/nemotron_gpu.o $(OBJDIR)/minimax_vae.o $(OBJDIR)/minimax_dit.o $(OBJDIR)/minimax_pipe.o $(OBJDIR)/zimage_dit.o $(OBJDIR)/zimage_vae.o $(OBJDIR)/zimage_text.o $(OBJDIR)/flux2_dit.o $(OBJDIR)/flux2_lora.o $(OBJDIR)/flux2_text.o $(OBJDIR)/flux2_prompt.o $(OBJDIR)/flux2_pipe.o $(OBJDIR)/flux2_api.o $(OBJDIR)/flux2_dev_api.o $(OBJDIR)/audioldm2_gpt2.o $(OBJDIR)/audioldm2_projection.o $(OBJDIR)/audioldm2_clap.o $(OBJDIR)/audioldm2_t5.o $(OBJDIR)/audioldm2_unet.o $(OBJDIR)/audioldm2_vae.o $(OBJDIR)/audioldm2_vocoder.o $(OBJDIR)/audioldm2_pipeline.o $(OBJDIR)/audioldm2_tokenizer.o $(OBJDIR)/audioldm2_api.o $(OBJDIR)/trellis_ss.o $(OBJDIR)/trellis_ss_dec.o $(OBJDIR)/trellis_slat.o $(OBJDIR)/trellis_sdec.o $(OBJDIR)/trellis_mesh.o $(OBJDIR)/trellis_shape.o $(OBJDIR)/trellis_tex.o $(OBJDIR)/trellis_fill.o $(OBJDIR)/trellis_bake.o $(OBJDIR)/xatlas.o $(OBJDIR)/dinov3.o $(OBJDIR)/trellis_image.o $(OBJDIR)/trellis_simplify.o $(OBJDIR)/trellis_solid.o $(OBJDIR)/trellis_charts.o $(OBJDIR)/trellis_image_to_3d.o $(OBJDIR)/birefnet.o $(OBJDIR)/zimage_pipe.o $(OBJDIR)/qwenimage_text.o $(OBJDIR)/qwenimage_dit.o $(OBJDIR)/qwenimage_vae.o $(OBJDIR)/qwenimage_pipe.o $(OBJDIR)/qwenimage21_dit.o $(OBJDIR)/qwenimage21_text.o $(OBJDIR)/qwenimage21_vae.o $(OBJDIR)/qwenimage21_vision.o $(OBJDIR)/qwen25vl_vision.o $(OBJDIR)/qwen25vl_lm.o $(OBJDIR)/qwen25vl_preprocess.o $(OBJDIR)/qwen25vl_ocr.o $(OBJDIR)/qwenimage21_pipe.o $(OBJDIR)/qwenimage1_pipe.o $(OBJDIR)/safetensors_mmap.o $(OBJDIR)/qwen3tts_codec.o $(OBJDIR)/qwen3tts_speech.o
$(QWEN_MODEL_LIB): $(QWEN_SRCS) $(QWEN_HDRS) $(SRCDIR)/inference.h $(SRCDIR)/gguf_mmap.h $(SRCDIR)/kv_cache.h $(OBJDIR)/kernels_embed.o $(QWEN_OBJS)
	rm -f $@
	ar rcs $@ $(OBJDIR)/qwen_model.o $(OBJDIR)/qwen_ops.o $(OBJDIR)/qmatvec.o $(OBJDIR)/deltanet.o $(OBJDIR)/attention.o $(OBJDIR)/gpu_ops.o $(OBJDIR)/kernel_loader.o $(OBJDIR)/glm5_ref.o $(OBJDIR)/glm5_gpu.o $(OBJDIR)/qsa.o $(OBJDIR)/expert_cpu.o $(OBJDIR)/vision.o $(OBJDIR)/vision_gpu.o $(OBJDIR)/gemma4_vision.o $(OBJDIR)/gemma3_vision.o $(OBJDIR)/gemma4_preprocess.o $(OBJDIR)/image.o $(OBJDIR)/mrope.o $(OBJDIR)/whisper.o $(OBJDIR)/mel.o $(OBJDIR)/audio.o $(OBJDIR)/sd.o $(OBJDIR)/sd_device.o $(OBJDIR)/minimax_vae.o $(OBJDIR)/minimax_dit.o $(OBJDIR)/minimax_pipe.o $(OBJDIR)/safetensors_mmap.o $(OBJDIR)/qwen3tts.o $(OBJDIR)/qwen3tts_codec.o $(OBJDIR)/qwen3tts_speech.o $(OBJDIR)/nemotron_asr.o $(OBJDIR)/nemotron_gpu.o $(OBJDIR)/kernels_embed.o $(OBJDIR)/zimage_dit.o $(OBJDIR)/zimage_vae.o $(OBJDIR)/zimage_text.o $(OBJDIR)/flux2_dit.o $(OBJDIR)/flux2_lora.o $(OBJDIR)/flux2_text.o $(OBJDIR)/flux2_prompt.o $(OBJDIR)/flux2_pipe.o $(OBJDIR)/flux2_api.o $(OBJDIR)/flux2_dev_api.o $(OBJDIR)/zimage_pipe.o $(OBJDIR)/audioldm2_gpt2.o $(OBJDIR)/audioldm2_projection.o $(OBJDIR)/audioldm2_clap.o $(OBJDIR)/audioldm2_t5.o $(OBJDIR)/audioldm2_unet.o $(OBJDIR)/audioldm2_vae.o $(OBJDIR)/audioldm2_vocoder.o $(OBJDIR)/audioldm2_pipeline.o $(OBJDIR)/audioldm2_tokenizer.o $(OBJDIR)/audioldm2_api.o $(OBJDIR)/qwenimage_text.o $(OBJDIR)/qwenimage_dit.o $(OBJDIR)/qwenimage_vae.o $(OBJDIR)/qwenimage_pipe.o $(OBJDIR)/qwenimage21_dit.o $(OBJDIR)/qwenimage21_text.o $(OBJDIR)/qwenimage21_vae.o $(OBJDIR)/qwenimage21_vision.o $(OBJDIR)/qwen25vl_vision.o $(OBJDIR)/qwen25vl_lm.o $(OBJDIR)/qwen25vl_preprocess.o $(OBJDIR)/qwen25vl_ocr.o $(OBJDIR)/qwenimage21_pipe.o $(OBJDIR)/qwenimage1_pipe.o $(OBJDIR)/trellis_ss.o $(OBJDIR)/trellis_ss_dec.o $(OBJDIR)/trellis_slat.o $(OBJDIR)/trellis_sdec.o $(OBJDIR)/trellis_mesh.o $(OBJDIR)/trellis_shape.o $(OBJDIR)/trellis_tex.o $(OBJDIR)/trellis_fill.o $(OBJDIR)/trellis_bake.o $(OBJDIR)/xatlas.o $(OBJDIR)/dinov3.o $(OBJDIR)/trellis_image.o $(OBJDIR)/trellis_simplify.o $(OBJDIR)/trellis_solid.o $(OBJDIR)/trellis_charts.o $(OBJDIR)/trellis_image_to_3d.o $(OBJDIR)/birefnet.o

$(OBJDIR)/qwen_model.o: $(SRCDIR)/qwen_model.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/qwen_model.cpp -o $(OBJDIR)/qwen_model.o

$(OBJDIR)/qwen_ops.o: $(SRCDIR)/qwen_ops.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/qwen_ops.cpp -o $(OBJDIR)/qwen_ops.o

$(OBJDIR)/qmatvec.o: $(SRCDIR)/qmatvec.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/qmatvec.cpp -o $(OBJDIR)/qmatvec.o

$(OBJDIR)/deltanet.o: $(SRCDIR)/deltanet.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/deltanet.cpp -o $(OBJDIR)/deltanet.o

$(OBJDIR)/attention.o: $(SRCDIR)/attention.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/attention.cpp -o $(OBJDIR)/attention.o

$(OBJDIR)/gpu_ops.o: $(SRCDIR)/gpu_ops.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/gpu_ops.cpp -o $(OBJDIR)/gpu_ops.o

$(OBJDIR)/kernel_loader.o: $(SRCDIR)/kernel_loader.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/kernel_loader.cpp -o $(OBJDIR)/kernel_loader.o

$(OBJDIR)/glm5_ref.o: $(SRCDIR)/glm5_ref.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/glm5_ref.cpp -o $(OBJDIR)/glm5_ref.o

$(OBJDIR)/glm5_gpu.o: $(SRCDIR)/glm5_gpu.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/glm5_gpu.cpp -o $(OBJDIR)/glm5_gpu.o

$(OBJDIR)/qsa.o: $(SRCDIR)/qsa.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/qsa.cpp -o $(OBJDIR)/qsa.o

$(OBJDIR)/expert_cpu.o: $(SRCDIR)/expert_cpu.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/expert_cpu.cpp -o $(OBJDIR)/expert_cpu.o

$(OBJDIR)/vision.o: $(SRCDIR)/vision.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -fopenmp -I. -fPIC -c $(SRCDIR)/vision.cpp -o $(OBJDIR)/vision.o

$(OBJDIR)/vision_gpu.o: $(SRCDIR)/vision_gpu.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -I. -fPIC -c $(SRCDIR)/vision_gpu.cpp -o $(OBJDIR)/vision_gpu.o

$(OBJDIR)/gemma4_vision.o: $(SRCDIR)/gemma4_vision.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/gemma4_vision.cpp -o $(OBJDIR)/gemma4_vision.o

$(OBJDIR)/gemma3_vision.o: $(SRCDIR)/gemma3_vision.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/gemma3_vision.cpp -o $(OBJDIR)/gemma3_vision.o

$(OBJDIR)/gemma4_preprocess.o: $(SRCDIR)/gemma4_preprocess.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/gemma4_preprocess.cpp -o $(OBJDIR)/gemma4_preprocess.o

$(OBJDIR)/image.o: $(SRCDIR)/image.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/image.cpp -o $(OBJDIR)/image.o

$(OBJDIR)/mrope.o: $(SRCDIR)/mrope.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -I. -fPIC -c $(SRCDIR)/mrope.cpp -o $(OBJDIR)/mrope.o

$(OBJDIR)/whisper.o: $(SRCDIR)/whisper.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/whisper.cpp -o $(OBJDIR)/whisper.o

$(OBJDIR)/mel.o: $(SRCDIR)/mel.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/mel.cpp -o $(OBJDIR)/mel.o

$(OBJDIR)/audio.o: $(SRCDIR)/audio.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audio.cpp -o $(OBJDIR)/audio.o

$(OBJDIR)/qwen3tts.o: $(SRCDIR)/qwen3tts.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwen3tts.cpp -o $(OBJDIR)/qwen3tts.o

$(OBJDIR)/sd.o: $(SRCDIR)/sd.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/sd.cpp -o $(OBJDIR)/sd.o

$(OBJDIR)/sd_device.o: $(SRCDIR)/sd_device.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/sd_device.cpp -o $(OBJDIR)/sd_device.o

$(OBJDIR)/nemotron_asr.o: $(SRCDIR)/nemotron_asr.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/nemotron_asr.cpp -o $(OBJDIR)/nemotron_asr.o

$(OBJDIR)/nemotron_gpu.o: $(SRCDIR)/nemotron_gpu.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/nemotron_gpu.cpp -o $(OBJDIR)/nemotron_gpu.o

$(OBJDIR)/minimax_vae.o: $(SRCDIR)/minimax_vae.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/minimax_vae.cpp -o $(OBJDIR)/minimax_vae.o

$(OBJDIR)/minimax_dit.o: $(SRCDIR)/minimax_dit.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/minimax_dit.cpp -o $(OBJDIR)/minimax_dit.o

$(OBJDIR)/minimax_pipe.o: $(SRCDIR)/minimax_pipe.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/minimax_pipe.cpp -o $(OBJDIR)/minimax_pipe.o

$(OBJDIR)/zimage_dit.o: $(SRCDIR)/zimage_dit.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/zimage_dit.cpp -o $(OBJDIR)/zimage_dit.o

$(OBJDIR)/zimage_vae.o: $(SRCDIR)/zimage_vae.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/zimage_vae.cpp -o $(OBJDIR)/zimage_vae.o

$(OBJDIR)/zimage_text.o: $(SRCDIR)/zimage_text.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/zimage_text.cpp -o $(OBJDIR)/zimage_text.o

$(OBJDIR)/flux2_dit.o: $(SRCDIR)/flux2_dit.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/flux2_dit.cpp -o $(OBJDIR)/flux2_dit.o

$(OBJDIR)/flux2_lora.o: $(SRCDIR)/flux2_lora.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/flux2_lora.cpp -o $(OBJDIR)/flux2_lora.o

$(OBJDIR)/flux2_text.o: $(SRCDIR)/flux2_text.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/flux2_text.cpp -o $(OBJDIR)/flux2_text.o

$(OBJDIR)/flux2_prompt.o: $(SRCDIR)/flux2_prompt.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/flux2_prompt.cpp -o $(OBJDIR)/flux2_prompt.o

$(OBJDIR)/flux2_pipe.o: $(SRCDIR)/flux2_pipe.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/flux2_pipe.cpp -o $(OBJDIR)/flux2_pipe.o

$(OBJDIR)/flux2_api.o: $(SRCDIR)/flux2_api.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/flux2_api.cpp -o $(OBJDIR)/flux2_api.o

$(OBJDIR)/flux2_dev_api.o: $(SRCDIR)/flux2_dev_api.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/flux2_dev_api.cpp -o $(OBJDIR)/flux2_dev_api.o

$(OBJDIR)/audioldm2_gpt2.o: $(SRCDIR)/audioldm2_gpt2.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_gpt2.cpp -o $(OBJDIR)/audioldm2_gpt2.o

$(OBJDIR)/audioldm2_projection.o: $(SRCDIR)/audioldm2_projection.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_projection.cpp -o $(OBJDIR)/audioldm2_projection.o

$(OBJDIR)/audioldm2_clap.o: $(SRCDIR)/audioldm2_clap.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_clap.cpp -o $(OBJDIR)/audioldm2_clap.o

$(OBJDIR)/audioldm2_t5.o: $(SRCDIR)/audioldm2_t5.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_t5.cpp -o $(OBJDIR)/audioldm2_t5.o

$(OBJDIR)/audioldm2_unet.o: $(SRCDIR)/audioldm2_unet.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_unet.cpp -o $(OBJDIR)/audioldm2_unet.o

$(OBJDIR)/audioldm2_vae.o: $(SRCDIR)/audioldm2_vae.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_vae.cpp -o $(OBJDIR)/audioldm2_vae.o

$(OBJDIR)/audioldm2_vocoder.o: $(SRCDIR)/audioldm2_vocoder.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_vocoder.cpp -o $(OBJDIR)/audioldm2_vocoder.o

$(OBJDIR)/audioldm2_pipeline.o: $(SRCDIR)/audioldm2_pipeline.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_pipeline.cpp -o $(OBJDIR)/audioldm2_pipeline.o

$(OBJDIR)/audioldm2_tokenizer.o: $(SRCDIR)/audioldm2_tokenizer.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_tokenizer.cpp -o $(OBJDIR)/audioldm2_tokenizer.o

$(OBJDIR)/audioldm2_api.o: $(SRCDIR)/audioldm2_api.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/audioldm2_api.cpp -o $(OBJDIR)/audioldm2_api.o

$(OBJDIR)/trellis_ss.o: $(SRCDIR)/trellis_ss.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_ss.cpp -o $(OBJDIR)/trellis_ss.o

$(OBJDIR)/trellis_ss_dec.o: $(SRCDIR)/trellis_ss_dec.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_ss_dec.cpp -o $(OBJDIR)/trellis_ss_dec.o

$(OBJDIR)/trellis_slat.o: $(SRCDIR)/trellis_slat.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_slat.cpp -o $(OBJDIR)/trellis_slat.o

$(OBJDIR)/trellis_sdec.o: $(SRCDIR)/trellis_sdec.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_sdec.cpp -o $(OBJDIR)/trellis_sdec.o

$(OBJDIR)/trellis_mesh.o: $(SRCDIR)/trellis_mesh.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_mesh.cpp -o $(OBJDIR)/trellis_mesh.o

$(OBJDIR)/trellis_shape.o: $(SRCDIR)/trellis_shape.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_shape.cpp -o $(OBJDIR)/trellis_shape.o

$(OBJDIR)/trellis_tex.o: $(SRCDIR)/trellis_tex.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_tex.cpp -o $(OBJDIR)/trellis_tex.o

$(OBJDIR)/trellis_fill.o: $(SRCDIR)/trellis_fill.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_fill.cpp -o $(OBJDIR)/trellis_fill.o

$(OBJDIR)/trellis_bake.o: $(SRCDIR)/trellis_bake.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -Ithird_party/xatlas -fPIC -c $(SRCDIR)/trellis_bake.cpp -o $(OBJDIR)/trellis_bake.o

$(OBJDIR)/xatlas.o: third_party/xatlas/xatlas.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) -O2 -pthread -fPIC -c third_party/xatlas/xatlas.cpp -o $(OBJDIR)/xatlas.o

$(OBJDIR)/dinov3.o: $(SRCDIR)/dinov3.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/dinov3.cpp -o $(OBJDIR)/dinov3.o

$(OBJDIR)/trellis_image.o: $(SRCDIR)/trellis_image.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_image.cpp -o $(OBJDIR)/trellis_image.o

$(OBJDIR)/trellis_simplify.o: $(SRCDIR)/trellis_simplify.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_simplify.cpp -o $(OBJDIR)/trellis_simplify.o

$(OBJDIR)/trellis_solid.o: $(SRCDIR)/trellis_solid.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_solid.cpp -o $(OBJDIR)/trellis_solid.o

$(OBJDIR)/trellis_charts.o: $(SRCDIR)/trellis_charts.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/trellis_charts.cpp -o $(OBJDIR)/trellis_charts.o

$(OBJDIR)/trellis_image_to_3d.o: $(SRCDIR)/trellis_image_to_3d.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -Ithird_party/xatlas -fPIC -c $(SRCDIR)/trellis_image_to_3d.cpp -o $(OBJDIR)/trellis_image_to_3d.o

$(OBJDIR)/birefnet.o: $(SRCDIR)/birefnet.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/birefnet.cpp -o $(OBJDIR)/birefnet.o

$(OBJDIR)/zimage_pipe.o: $(SRCDIR)/zimage_pipe.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/zimage_pipe.cpp -o $(OBJDIR)/zimage_pipe.o

$(OBJDIR)/qwenimage_text.o: $(SRCDIR)/qwenimage_text.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage_text.cpp -o $(OBJDIR)/qwenimage_text.o

$(OBJDIR)/qwenimage_dit.o: $(SRCDIR)/qwenimage_dit.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage_dit.cpp -o $(OBJDIR)/qwenimage_dit.o

$(OBJDIR)/qwenimage_vae.o: $(SRCDIR)/qwenimage_vae.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage_vae.cpp -o $(OBJDIR)/qwenimage_vae.o

$(OBJDIR)/qwenimage_pipe.o: $(SRCDIR)/qwenimage_pipe.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage_pipe.cpp -o $(OBJDIR)/qwenimage_pipe.o

$(OBJDIR)/qwenimage21_dit.o: $(SRCDIR)/qwenimage21_dit.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage21_dit.cpp -o $(OBJDIR)/qwenimage21_dit.o

$(OBJDIR)/qwenimage21_text.o: $(SRCDIR)/qwenimage21_text.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage21_text.cpp -o $(OBJDIR)/qwenimage21_text.o

$(OBJDIR)/qwenimage21_vae.o: $(SRCDIR)/qwenimage21_vae.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage21_vae.cpp -o $(OBJDIR)/qwenimage21_vae.o

$(OBJDIR)/qwenimage21_vision.o: $(SRCDIR)/qwenimage21_vision.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage21_vision.cpp -o $(OBJDIR)/qwenimage21_vision.o

$(OBJDIR)/qwen25vl_vision.o: $(SRCDIR)/qwen25vl_vision.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwen25vl_vision.cpp -o $(OBJDIR)/qwen25vl_vision.o

$(OBJDIR)/qwen25vl_lm.o: $(SRCDIR)/qwen25vl_lm.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwen25vl_lm.cpp -o $(OBJDIR)/qwen25vl_lm.o

$(OBJDIR)/qwen25vl_preprocess.o: $(SRCDIR)/qwen25vl_preprocess.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwen25vl_preprocess.cpp -o $(OBJDIR)/qwen25vl_preprocess.o

$(OBJDIR)/qwen25vl_ocr.o: $(SRCDIR)/qwen25vl_ocr.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwen25vl_ocr.cpp -o $(OBJDIR)/qwen25vl_ocr.o

$(OBJDIR)/qwenimage21_pipe.o: $(SRCDIR)/qwenimage21_pipe.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage21_pipe.cpp -o $(OBJDIR)/qwenimage21_pipe.o

$(OBJDIR)/qwenimage1_pipe.o: $(SRCDIR)/qwenimage1_pipe.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwenimage1_pipe.cpp -o $(OBJDIR)/qwenimage1_pipe.o

$(OBJDIR)/safetensors_mmap.o: $(SRCDIR)/safetensors_mmap.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/safetensors_mmap.cpp -o $(OBJDIR)/safetensors_mmap.o

$(OBJDIR)/qwen3tts_codec.o: $(SRCDIR)/qwen3tts_codec.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwen3tts_codec.cpp -o $(OBJDIR)/qwen3tts_codec.o

$(OBJDIR)/qwen3tts_speech.o: $(SRCDIR)/qwen3tts_speech.cpp $(LIB_HDRS)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. -fPIC -c $(SRCDIR)/qwen3tts_speech.cpp -o $(OBJDIR)/qwen3tts_speech.o

# Phase 4: Qwen 3 demo binary
$(QWEN_DEMO): $(SRCDIR)/demo_qwen.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(SRCDIR)/demo_qwen.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(SPLIT_VERIFY): $(TESTSDIR)/split_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/split_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

MM_TE_VERIFY = $(BINDIR)/mm_te_verify  # MiniMax-H3-Image's text conditioning: the Qwen3-VL text encoder vs transformers (tests/mm_te_verify.cpp)
$(MM_TE_VERIFY): $(TESTSDIR)/mm_te_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mm_te_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

MM_VAE_VERIFY = $(BINDIR)/mm_vae_verify  # MiniMax-H3-Image's VAE decoder vs diffusers (tests/mm_vae_verify.cpp)
$(MM_VAE_VERIFY): $(TESTSDIR)/mm_vae_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mm_vae_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

MM_DIT_VERIFY = $(BINDIR)/mm_dit_verify  # MiniMax-H3-Image's DiT vs diffusers in bf16 (tests/mm_dit_verify.cpp)
$(MM_DIT_VERIFY): $(TESTSDIR)/mm_dit_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mm_dit_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

MM_JOB_VERIFY = $(BINDIR)/mm_job_verify  # MiniMax-H3-Image job (mm_gen_*) against the synchronous pipeline: the same pixels, a cancel (tests/mm_job_verify.cpp)
$(MM_JOB_VERIFY): $(TESTSDIR)/mm_job_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(SRCDIR)/minimax_pipe.h
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mm_job_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -fopenmp -lz -o $@

MM_PIPE_VERIFY = $(BINDIR)/mm_pipe_verify  # MiniMax-H3-Image end to end: one PNG from a prompt (tests/mm_pipe_verify.cpp)
$(QWENIMAGE_VERIFY): $(TESTSDIR)/qwenimage_verify.cpp $(SRCDIR)/sd_device.cpp $(SRCDIR)/sd_device.h $(SRCDIR)/qwenimage_text.cpp $(SRCDIR)/qwenimage_text.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/qwenimage_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(ZIMAGE_1024_VERIFY): $(TESTSDIR)/zimage_1024_verify.cpp $(SRCDIR)/zimage_pipe.cpp $(SRCDIR)/zimage_pipe.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/zimage_1024_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(AUDIOLDM2_PIPELINE_VERIFY): $(TESTSDIR)/audioldm2_pipeline_verify.cpp $(SRCDIR)/audioldm2_pipeline.cpp $(SRCDIR)/audioldm2_pipeline.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/audioldm2_pipeline_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(AUDIOLDM2_GEN_VERIFY): $(TESTSDIR)/audioldm2_gen_verify.cpp $(SRCDIR)/audioldm2_pipeline.cpp $(SRCDIR)/audioldm2_pipeline.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/audioldm2_gen_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(AUDIOLDM2_VOCODER_VERIFY): $(TESTSDIR)/audioldm2_vocoder_verify.cpp $(SRCDIR)/audioldm2_vocoder.cpp $(SRCDIR)/audioldm2_vocoder.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/audioldm2_vocoder_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(AUDIOLDM2_VAE_VERIFY): $(TESTSDIR)/audioldm2_vae_verify.cpp $(SRCDIR)/audioldm2_vae.cpp $(SRCDIR)/audioldm2_vae.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/audioldm2_vae_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(AUDIOLDM2_UNET_VERIFY): $(TESTSDIR)/audioldm2_unet_verify.cpp $(SRCDIR)/audioldm2_unet.cpp $(SRCDIR)/audioldm2_unet.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/audioldm2_unet_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(TRELLIS_SS_VERIFY): $(TESTSDIR)/trellis_ss_verify.cpp $(SRCDIR)/trellis_ss.cpp $(SRCDIR)/trellis_ss.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/trellis_ss_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(TRELLIS_SS_DEC_VERIFY): $(TESTSDIR)/trellis_ss_dec_verify.cpp $(SRCDIR)/trellis_ss_dec.cpp $(SRCDIR)/trellis_ss_dec.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/trellis_ss_dec_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(TRELLIS_SLAT_VERIFY): $(TESTSDIR)/trellis_slat_verify.cpp $(SRCDIR)/trellis_slat.cpp $(SRCDIR)/trellis_slat.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/trellis_slat_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(AUDIOLDM2_T5_VERIFY): $(TESTSDIR)/audioldm2_t5_verify.cpp $(SRCDIR)/audioldm2_t5.cpp $(SRCDIR)/audioldm2_t5.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/audioldm2_t5_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(AUDIOLDM2_CLAP_VERIFY): $(TESTSDIR)/audioldm2_clap_verify.cpp $(SRCDIR)/audioldm2_clap.cpp $(SRCDIR)/audioldm2_clap.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/audioldm2_clap_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(AUDIOLDM2_PROJECTION_VERIFY): $(TESTSDIR)/audioldm2_projection_verify.cpp $(SRCDIR)/audioldm2_projection.cpp $(SRCDIR)/audioldm2_projection.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/audioldm2_projection_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(AUDIOLDM2_GPT2_VERIFY): $(TESTSDIR)/audioldm2_gpt2_verify.cpp $(SRCDIR)/audioldm2_gpt2.cpp $(SRCDIR)/audioldm2_gpt2.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/audioldm2_gpt2_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(WEIGHTS_LOCK_VERIFY): $(TESTSDIR)/weights_lock_verify.cpp $(SRCDIR)/zimage_dit.cpp $(SRCDIR)/zimage_dit.h $(SRCDIR)/weights_pin.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/weights_lock_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(ZIMAGE_BLOCK_DUMP): $(TESTSDIR)/zimage_block_dump.cpp $(SRCDIR)/zimage_dit.cpp $(SRCDIR)/zimage_dit.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/zimage_block_dump.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(SD_GEMM_BENCH): $(TESTSDIR)/sd_gemm_bench.cpp $(SRCDIR)/sd_device.cpp $(SRCDIR)/sd_device.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/sd_gemm_bench.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(QWENIMAGE21_PIPE_VERIFY): $(TESTSDIR)/qwenimage21_pipe_verify.cpp $(SRCDIR)/qwenimage21_pipe.cpp $(SRCDIR)/qwenimage21_pipe.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/qwenimage21_pipe_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(OCR_GEMV_SKEW_VERIFY): $(TESTSDIR)/ocr_gemv_skew_verify.cpp $(SRCDIR)/sd_device.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/ocr_gemv_skew_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(OCR_API_VERIFY): $(TESTSDIR)/ocr_api_verify.cpp $(SRCDIR)/qwen25vl_ocr.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/ocr_api_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# FLUX.2's VAE decoder (AutoencoderKLFlux2) against diffusers (tools/flux2_vae_oracle.py; run from build/co)
FLUX2_VAE_VERIFY = $(BINDIR)/flux2_vae_verify
$(FLUX2_VAE_VERIFY): $(TESTSDIR)/flux2_vae_verify.cpp $(SRCDIR)/zimage_vae.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_vae_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# FLUX.2 klein's C API (the Perl module's): the prompt's ids, the seeded noise, the four-step image against the oracle (run from build/co)
# FLUX.2 dev's LoRA plan (src/flux2_lora.cpp): every module of a LoRA file maps to a dev tensor of the right shape (host only)
FLUX2_LORA_PLAN_VERIFY = $(BINDIR)/flux2_lora_plan_verify
FLUX2_LORA_DELTA_VERIFY = $(BINDIR)/flux2_lora_delta_verify
$(FLUX2_LORA_DELTA_VERIFY): $(TESTSDIR)/flux2_lora_delta_verify.cpp $(SRCDIR)/flux2_lora.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_lora_delta_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@
$(FLUX2_LORA_PLAN_VERIFY): $(TESTSDIR)/flux2_lora_plan_verify.cpp $(SRCDIR)/flux2_lora.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_lora_plan_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

FLUX2_API_VERIFY = $(BINDIR)/flux2_api_verify
$(FLUX2_API_VERIFY): $(TESTSDIR)/flux2_api_verify.cpp $(SRCDIR)/flux2_api.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_api_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# FLUX.2 klein's sampling (the schedule, the Euler steps, the decode) against diffusers' pipeline loop (tools/flux2_sampler_oracle.py; run from build/co)
FLUX2_GENERATE_VERIFY = $(BINDIR)/flux2_generate_verify
$(FLUX2_GENERATE_VERIFY): $(TESTSDIR)/flux2_generate_verify.cpp $(SRCDIR)/flux2_pipe.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_generate_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# FLUX.2 klein's transformer (the DiT: 5 double and 20 single blocks) against diffusers (tools/flux2_transformer_oracle.py; run from build/co)
# FLUX.2 klein's image edit (tools/flux2_edit_oracle.py): the reference's encoder, and the stages as they are added
FLUX2_EDIT_VERIFY = $(BINDIR)/flux2_edit_verify
$(FLUX2_EDIT_VERIFY): $(TESTSDIR)/flux2_edit_verify.cpp $(SRCDIR)/zimage_vae.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_edit_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# The time of one klein 9B transformer pass at a latent size (the BF16 switches are read from the environment)
FLUX2_STEP_TIME = $(BINDIR)/flux2_step_time
$(FLUX2_STEP_TIME): $(TESTSDIR)/flux2_step_time.cpp $(SRCDIR)/flux2_dit.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_step_time.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

FLUX2_EDIT_API_VERIFY = $(BINDIR)/flux2_edit_api_verify
$(FLUX2_EDIT_API_VERIFY): $(TESTSDIR)/flux2_edit_api_verify.cpp $(SRCDIR)/flux2_api.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_edit_api_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

FLUX2_DIT_VERIFY = $(BINDIR)/flux2_dit_verify
$(FLUX2_DIT_VERIFY): $(TESTSDIR)/flux2_dit_verify.cpp $(SRCDIR)/flux2_dit.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_dit_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# FLUX.2 klein's text conditioning (the Qwen3-4B stack, layers 9/18/27) against diffusers (tools/flux2_klein_text_oracle.py; run from build/co)
FLUX2_TEXT_VERIFY = $(BINDIR)/flux2_text_verify
$(FLUX2_TEXT_VERIFY): $(TESTSDIR)/flux2_text_verify.cpp $(SRCDIR)/zimage_text.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_text_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# FLUX.2 dev's prompt (flux2_prompt.cpp: the chat text and its tokens) against transformers (tools/flux2_dev_prompt_ref.py, tests/data/flux2_dev_prompt.tsv)
FLUX2_PROMPT_VERIFY = $(BINDIR)/flux2_prompt_verify
$(FLUX2_PROMPT_VERIFY): $(TESTSDIR)/flux2_prompt_verify.cpp $(SRCDIR)/flux2_prompt.cpp $(SRCDIR)/flux2_prompt.h $(SRCDIR)/tokenizer.cpp $(SRCDIR)/tokenizer_hf.cpp $(SRCDIR)/tokenizer.h
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_prompt_verify.cpp $(SRCDIR)/flux2_prompt.cpp $(SRCDIR)/tokenizer.cpp $(SRCDIR)/tokenizer_hf.cpp $(SRCDIR)/gguf_mmap.cpp $(SRCDIR)/quant_types.cpp $(LDFLAGS) -o $@

# FLUX.2 dev's text conditioning (the Mistral-Small-3.1 stack, 30 layers, taps 10/20/30) against diffusers (tools/flux2_dev_text_oracle.py; run from build/co)
FLUX2_MISTRAL_VERIFY = $(BINDIR)/flux2_mistral_verify
$(FLUX2_MISTRAL_VERIFY): $(TESTSDIR)/flux2_mistral_verify.cpp $(SRCDIR)/flux2_text.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_mistral_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# FLUX.2 dev, text to image on the engine (flux2_dev_api.h): a prompt's PNG with the three files registered whole (tests/flux2_dev_run.cpp; run from build/co)
FLUX2_DEV_RUN = $(BINDIR)/flux2_dev_run
$(FLUX2_DEV_RUN): $(TESTSDIR)/flux2_dev_run.cpp $(SRCDIR)/flux2_dev_api.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/flux2_dev_run.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -fopenmp -o $@

# FLUX.2 dev's image edit through the C API (flux2_dev_api.h): the whole edit, the same in pieces, and the reference's effect (tests/flux2_dev_edit_api_verify.cpp; run from build/co)
FLUX2_DEV_EDIT_API_VERIFY = $(BINDIR)/flux2_dev_edit_api_verify
$(FLUX2_DEV_EDIT_API_VERIFY): $(TESTSDIR)/flux2_dev_edit_api_verify.cpp $(SRCDIR)/flux2_dev_api.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. $(TESTSDIR)/flux2_dev_edit_api_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -fopenmp -o $@

# FLUX.2's BFL checkpoint to the NVFP4 layout the engine reads (tools/flux2_nvfp4_convert.cpp): convert, and check the result per layer
FLUX2_NVFP4_CONVERT = $(BINDIR)/flux2_nvfp4_convert
$(FLUX2_NVFP4_CONVERT): tools/flux2_nvfp4_convert.cpp $(SRCDIR)/quantize.h $(SRCDIR)/safetensors_mmap.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. tools/flux2_nvfp4_convert.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -fopenmp -o $@

# a LoRA merged into a BF16 safetensors checkpoint, on the host (tools/trellis_merge_lora.cpp; no GPU, no static libraries)
TRELLIS_MERGE_LORA = $(BINDIR)/trellis_merge_lora
$(TRELLIS_MERGE_LORA): tools/trellis_merge_lora.cpp $(SRCDIR)/safetensors_mmap.h $(SRCDIR)/safetensors_mmap.cpp
	$(CLANG) $(CXXFLAGS) $(HOST_SIMD) -fopenmp -I. tools/trellis_merge_lora.cpp $(SRCDIR)/safetensors_mmap.cpp -fopenmp -o $@

# FLUX.2 klein 9B's NVFP4 linears against diffusers' BFL dequantisation (tools/flux2_nvfp4_linear_oracle.py; run from build/co)
FLUX2_NVFP4_VERIFY = $(BINDIR)/flux2_nvfp4_verify
$(FLUX2_NVFP4_VERIFY): $(TESTSDIR)/flux2_nvfp4_verify.cpp $(SRCDIR)/sd_device.h $(SRCDIR)/zimage_dit.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_nvfp4_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# FLUX.2 klein 9B's BF16 linears (sddev::linear_bf16) against a float64 product of the same BF16 values (run from build/co)
FLUX2_BF16_LINEAR_VERIFY = $(BINDIR)/flux2_bf16_linear_verify
$(FLUX2_BF16_LINEAR_VERIFY): $(TESTSDIR)/flux2_bf16_linear_verify.cpp $(SRCDIR)/sd_device.h $(SRCDIR)/zimage_dit.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flux2_bf16_linear_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(OCR_PICTURE_VERIFY): $(TESTSDIR)/ocr_picture_verify.cpp $(SRCDIR)/qwen25vl_preprocess.h $(SRCDIR)/qwen25vl_vision.h $(SRCDIR)/qwen25vl_lm.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/ocr_picture_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(OCR_LM_VERIFY): $(TESTSDIR)/ocr_lm_verify.cpp $(SRCDIR)/qwen25vl_lm.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/ocr_lm_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(VISION_GPU_VERIFY): $(TESTSDIR)/vision_gpu_verify.cpp $(SRCDIR)/vision.h $(SRCDIR)/vision_internal.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -fopenmp -I. $(TESTSDIR)/vision_gpu_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(OCR_VISION_VERIFY): $(TESTSDIR)/ocr_vision_verify.cpp $(SRCDIR)/qwen25vl_vision.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/ocr_vision_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(QWENIMAGE21_EDIT_VERIFY): $(TESTSDIR)/qwenimage21_edit_verify.cpp $(SRCDIR)/qwenimage21_pipe.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/qwenimage21_edit_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(QWENIMAGE_E2E_VERIFY): $(TESTSDIR)/qwenimage_e2e_verify.cpp $(SRCDIR)/qwenimage_pipe.h $(SRCDIR)/qwenimage_pipe.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/qwenimage_e2e_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(ALP_LM_VERIFY): $(TESTSDIR)/alpamayo_lm_verify.cpp $(SRCDIR)/alpamayo_lm.cpp $(SRCDIR)/alpamayo_lm.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/alpamayo_lm_verify.cpp $(SRCDIR)/alpamayo_lm.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(ALP_VISION_VERIFY): $(TESTSDIR)/alpamayo_vision_verify.cpp $(SRCDIR)/qwenimage21_vision.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/alpamayo_vision_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(ALP_EXPERT_VERIFY): $(TESTSDIR)/alpamayo_expert_verify.cpp $(SRCDIR)/alpamayo_expert.cpp $(SRCDIR)/alpamayo_expert.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/alpamayo_expert_verify.cpp $(SRCDIR)/alpamayo_expert.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(ZIMAGE_PIPE_VERIFY): $(TESTSDIR)/zimage_pipe_verify.cpp $(SRCDIR)/zimage_pipe.cpp $(SRCDIR)/zimage_pipe.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/zimage_pipe_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(ZIMAGE_JOB_VERIFY): $(TESTSDIR)/zimage_job_verify.cpp $(SRCDIR)/zimage_pipe.cpp $(SRCDIR)/zimage_pipe.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/zimage_job_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(MM_PIPE_VERIFY): $(TESTSDIR)/mm_pipe_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(SRCDIR)/minimax_pipe.h
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mm_pipe_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -fopenmp -lz -o $@

MM_CANVAS_VERIFY = $(BINDIR)/mm_canvas_verify  # the DiT sampler on the released pipeline's inputs (tests/mm_canvas_verify.cpp)
$(MM_CANVAS_VERIFY): $(TESTSDIR)/mm_canvas_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mm_canvas_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -fopenmp -lz -o $@

$(FORWARD_VERIFY): $(TESTSDIR)/forward_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/forward_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

ATTN_BENCH = $(BINDIR)/attn_bench
$(ATTN_BENCH): $(TESTSDIR)/attn_bench.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/attention.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/attn_bench.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(ATTN_SPLIT_VERIFY): $(TESTSDIR)/attn_split_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/attention.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/attn_split_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(ATTN_DECODE_VERIFY): $(TESTSDIR)/attn_decode_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/attention.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/attn_decode_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(PERPLEXITY): $(TESTSDIR)/perplexity.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -fopenmp -I. $(TESTSDIR)/perplexity.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -fopenmp -o $@

$(PASSKEY): $(TESTSDIR)/passkey.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/passkey.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(G4I_VERIFY): $(TESTSDIR)/gemma4_image_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/gemma4_image_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(GEMMA4_VERIFY): $(TESTSDIR)/gemma4_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/gemma4_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(EMBED_VERIFY): $(TESTSDIR)/embed_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/embed_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(SEQ_VERIFY): $(TESTSDIR)/seq_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/seq_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(EVENTS_TEST): $(TESTSDIR)/events_test.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/events_test.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(GENERATE_VERIFY): $(TESTSDIR)/generate_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/generate_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# Phase 21: the MTP draft head and speculative decoding (qwen4exp; needs the real model and its head)
# the model's own MTP block as its draft head vs the same block as a sidecar (tools/gen_qwen4exp_tiny.py TINY_MTP=)
$(MTP_OWN_VERIFY): $(TESTSDIR)/mtp_own_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mtp_own_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(MTP_VERIFY): $(TESTSDIR)/mtp_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mtp_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# Phase 21: qwen4exp (hyper-connections, PLE) vs the reference, on tools/gen_qwen4exp_tiny.py's model
$(QWEN4EXP_VERIFY): $(TESTSDIR)/qwen4exp_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/qwen4exp_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(QSA_PARTIAL_VERIFY): $(TESTSDIR)/qsa_partial_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/qsa.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/qsa_partial_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(HC_UP_FUSED_VERIFY): $(TESTSDIR)/hc_up_fused_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/hc_up_fused_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(EXPERT_SHARE_VERIFY): $(TESTSDIR)/expert_share_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/expert_share_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(QSA_SELECT_VERIFY): $(TESTSDIR)/qsa_select_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/qsa.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/qsa_select_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# GLM-5.3-Flash (glm5-next) vs upstream llama.cpp, on tools/gen_glm5next_ckpt.py's model as FAST
$(GLM5NEXT_VERIFY): $(TESTSDIR)/glm5next_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/glm5next_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# End-to-end inference test (real model testing)

$(E2E_TEST): $(SRCDIR)/inference_e2e_test.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co $(CODIR)/deltanet.co $(CODIR)/attention.co $(CODIR)/gpu_ops.co
	$(CLANG) $(CXXFLAGS) -I. $(SRCDIR)/inference_e2e_test.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(MATVEC_BENCH): tools/matvec_bench.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB) $(CODIR)/matvec_q.co
	$(CLANG) $(CXXFLAGS) -I. tools/matvec_bench.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

# Same ROCm include path and --rocm-path as HIPFLAGS: without them hipcc can pick up a distro's /usr/include/hip,
# whose headers do not match ROCm's clang (undeclared __AMDGCN_WAVEFRONT_SIZE, __ocml_*)
$(WMMA_LAYOUT_VERIFY): $(TESTSDIR)/wmma_layout_verify.hip
	$(HIPCC) -isystem $(ROCM_PATH)/include --rocm-path=$(ROCM_PATH) -O3 --offload-arch=$(ARCH) -mno-wavefrontsize64 \
		$< -o $@

# Build all demos and benchmark
both: $(TARGET) $(WMMA_TARGET) $(WMMA_FP4_TARGET) $(WMMA_FP4_NATIVE_TARGET) $(BENCH_TARGET)

# Phase 20 reference oracle (test tooling only, never linked into libinference / the XS module).
# Needs the ROCmFPX llama.cpp CPU build: cmake -S llama.cpp -B llama.cpp/build-cpu && cmake --build llama.cpp/build-cpu
REF_LLAMA    ?= llama.cpp
REF_LLAMA_B  ?= $(REF_LLAMA)/build-cpu
REF_DUMP     = $(BINDIR)/ref_dump

ref_dump: $(REF_DUMP)

# The weight encoders (src/quantize.cpp) against the reference's, byte for byte (tests/quantize_verify.cpp)
QUANTIZE_VERIFY = $(BINDIR)/quantize_verify
quantize_verify: $(QUANTIZE_VERIFY)
$(QUANTIZE_VERIFY): $(TESTSDIR)/quantize_verify.cpp $(SRCDIR)/quantize.cpp $(SRCDIR)/quantize_iq.cpp $(SRCDIR)/quantize.h $(SRCDIR)/quantize_iq.h $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp
	c++ -O2 -std=c++17 -ffp-contract=off -I$(SRCDIR) -I$(REF_LLAMA)/ggml/include $(TESTSDIR)/quantize_verify.cpp \
		$(SRCDIR)/quantize.cpp $(SRCDIR)/quantize_iq.cpp $(SRCDIR)/quant_types.cpp $(SRCDIR)/gguf_mmap.cpp \
		$(REF_LLAMA_B)/ggml/src/libggml-base.a -lpthread -lm -o $@

$(REF_DUMP): tools/ref_oracle/ref_dump.cpp
	@mkdir -p $(BINDIR)
	c++ -O2 -std=c++17 -I$(REF_LLAMA)/include -I$(REF_LLAMA)/ggml/include $< \
		$(REF_LLAMA_B)/src/libllama.a $(REF_LLAMA_B)/ggml/src/libggml.a \
		$(REF_LLAMA_B)/ggml/src/libggml-cpu.a $(REF_LLAMA_B)/ggml/src/libggml-base.a \
		-fopenmp -lpthread -ldl -o $@

# The same oracle on stock upstream llama.cpp (a worktree of ggml-org master at llama.cpp-stock, CPU build in
# build-cpu): formats the fork predates or handles differently (NVFP4 / MXFP4). Its libraries are shared ones.
REF_STOCK    ?= llama.cpp-stock
REF_STOCK_B  ?= $(REF_STOCK)/build-cpu
REF_DUMP_STOCK = $(BINDIR)/ref_dump_stock

ref_dump_stock: $(REF_DUMP_STOCK)

$(REF_DUMP_STOCK): tools/ref_oracle/ref_dump.cpp
	@mkdir -p $(BINDIR)
	c++ -O2 -std=c++17 -I$(REF_STOCK)/include -I$(REF_STOCK)/ggml/include $< -L$(REF_STOCK_B)/bin \
		-Wl,-rpath,$(abspath $(REF_STOCK_B)/bin) -lllama -lggml -lggml-base -lggml-cpu -fopenmp -lpthread -ldl \
		-o $@

# The regression suite (tests/regress.sh, tests/regress.tsv): `make regress` the quick tier (small models, minutes),
# `make regress-full` all of it (Qwen3.6 / 3.8 and the other big models, KV cache types, long context)
regress: all
	tests/regress.sh --quick
regress-full: all
	tests/regress.sh

.PHONY: regress regress-full

clean:
	rm -rf $(BUILDDIR) *.co

# Copy .co files to root for test execution (tests expect .co files in cwd)
copy_co_files:
	cp -f $(CODIR)/*.co . 2>/dev/null || true

.PHONY: all clean both ref_dump ref_dump_stock tokenizer_verify copy_co_files

tokenizer_verify: $(TOKENIZER_VERIFY) copy_co_files

# Verify minimal test target
TEST_TARGET = $(BINDIR)/verify_minimal_test
TEST_OBJ = $(OBJDIR)/verify_minimal_test.o

$(TEST_TARGET): $(TEST_OBJ) verify_minimal.co
	$(CLANG) $(CXXFLAGS) -I. $(SRCDIR)/verify_minimal_test.cpp -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 -lhipblaslt -o $@

$(OBJDIR)/verify_minimal_test.o: $(SRCDIR)/verify_minimal_test.cpp
	$(CLANG) $(CXXFLAGS) -I. -c $< -o $@

.PHONY: verify_minimal
verify_minimal: $(TEST_TARGET)
	@echo "=== Running verify_minimal_test ===" && \
	export HSA_OVERRIDE_GFX_VERSION=11.5.1 HSA_ENABLE_SDMA=0 && \
	./$(TEST_TARGET) 2>&1 || echo "Test exited with code $?"

# Last, so that every variable above is defined when its prerequisites are expanded
all: $(FLUX2_EDIT_VERIFY) $(FLUX2_EDIT_API_VERIFY) $(WMMA_TARGET) $(OCR_VISION_VERIFY) $(QWENIMAGE_VERIFY) $(ZIMAGE_1024_VERIFY) $(KV_VERIFY) $(GEMM_VERIFY) $(LAYERNORM_VERIFY) $(ROPE_VERIFY) $(SOFTMAX_VERIFY) $(ACTFP4_VERIFY) $(TOKENIZER_VERIFY) $(TOKENIZER_GGUF_VERIFY) $(TOKENIZER_HF_VERIFY) $(FLUX2_PROMPT_VERIFY) $(SAMPLER_VERIFY) $(DEQUANT_VERIFY) $(EXPERT_CPU_BENCH) $(VISION_VERIFY) $(MROPE_VERIFY) $(MM_VERIFY) $(IMAGE_VERIFY) $(IMAGE_ORIENT_VERIFY) $(STL_VERIFY) $(SOLID_VERIFY) $(MEL_VERIFY) $(WHISPER_VERIFY) $(WHISPER_FALLBACK_VERIFY) $(NEMOTRON_VERIFY) $(NEMOTRON_STREAM_VERIFY) $(NEMOTRON_REVISE_MEASURE) $(NEMOTRON_OFFLINE_VERIFY) $(NEMOTRON_FUSE_VERIFY) $(NEMOTRON_SESSION_REVISE_VERIFY) $(AUDIO_VERIFY) $(AUDIO_FLAC_VERIFY) $(CODEC_AFTER_VERIFY) $(TALKER_SAMPLE_VERIFY) $(QWEN3TTS_VERIFY) $(QWEN3TTS_CODEC_VERIFY) $(QWEN3TTS_SPEECH_VERIFY) $(SPEAKER_VERIFY) $(SD_TEXT_VERIFY) $(SD_VAE_VERIFY) $(SD_UNET_VERIFY) $(SD_IMAGE_VERIFY) $(MM_TE_VERIFY) $(MM_VAE_VERIFY) $(MM_DIT_VERIFY) $(CODEC_ENCODE_VERIFY) $(HEAD_Q8_VERIFY) $(MATVEC_VERIFY) $(ATTN_VERIFY) $(ATTN_DECODE_VERIFY) $(INFERENCE_LIB) $(INFERENCE_SO) $(PKGCONFIG) $(QWEN_MODEL_LIB) $(QWEN_DEMO) $(FORWARD_VERIFY) $(PERPLEXITY) $(PASSKEY) $(GENERATE_VERIFY) $(EVENTS_TEST) $(GEMMA4_VERIFY) $(SEQ_VERIFY) $(EMBED_VERIFY) $(QWEN4EXP_VERIFY) $(GLM5NEXT_VERIFY) $(MTP_VERIFY) $(MTP_OWN_VERIFY) $(E2E_TEST) $(MATVEC_BENCH) $(WMMA_LAYOUT_VERIFY) $(CAPI_SMOKE) $(STORE_VERIFY) $(SPLIT_VERIFY) $(ATTN_SPLIT_VERIFY) $(ATTN_BENCH) $(ZIMAGE_PIPE_VERIFY) $(ZIMAGE_JOB_VERIFY) $(WEIGHTS_LOCK_VERIFY) $(SD_JOB_VERIFY) $(QWENIMAGE21_PIPE_VERIFY) $(QWENIMAGE21_EDIT_VERIFY) $(QWENIMAGE_E2E_VERIFY) $(ALP_EXPERT_VERIFY) $(ALP_VISION_VERIFY) $(ALP_LM_VERIFY) $(LINEAR_F8_VERIFY) $(FLUX2_NVFP4_VERIFY)

$(SPARSE_CONV_VERIFY): $(TESTSDIR)/sparse_conv_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/sparse_conv_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(C2S_VERIFY): $(TESTSDIR)/c2s_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/c2s_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(SDEC_VERIFY): $(TESTSDIR)/sdec_verify.cpp $(SRCDIR)/trellis_sdec.cpp $(SRCDIR)/trellis_sdec.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/sdec_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(MESH_VERIFY): $(TESTSDIR)/mesh_verify.cpp $(SRCDIR)/trellis_mesh.cpp $(SRCDIR)/trellis_mesh.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/mesh_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(SHAPE_VERIFY): $(TESTSDIR)/shape_verify.cpp $(SRCDIR)/trellis_shape.cpp $(SRCDIR)/trellis_shape.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/shape_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(CASCADE_VERIFY): $(TESTSDIR)/cascade_verify.cpp $(SRCDIR)/trellis_shape.cpp $(SRCDIR)/trellis_shape.h $(SRCDIR)/trellis_sdec.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/cascade_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(TEX_VERIFY): $(TESTSDIR)/tex_verify.cpp $(SRCDIR)/trellis_tex.cpp $(SRCDIR)/trellis_tex.h $(SRCDIR)/trellis_shape.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/tex_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(TEXTURED_VERIFY): $(TESTSDIR)/textured_verify.cpp $(SRCDIR)/trellis_tex.cpp $(SRCDIR)/trellis_tex.h $(SRCDIR)/trellis_shape.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/textured_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(FILL_VERIFY): $(TESTSDIR)/fill_verify.cpp $(SRCDIR)/trellis_fill.cpp $(SRCDIR)/trellis_fill.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/fill_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(TEX1024_VERIFY): $(TESTSDIR)/tex1024_verify.cpp $(SRCDIR)/trellis_tex.cpp $(SRCDIR)/trellis_tex.h $(SRCDIR)/trellis_shape.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/tex1024_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(BAKE_VERIFY): $(TESTSDIR)/bake_verify.cpp $(SRCDIR)/trellis_bake.cpp $(SRCDIR)/trellis_bake.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. -Ithird_party/xatlas $(TESTSDIR)/bake_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(TEXTURED_GLB_VERIFY): $(TESTSDIR)/textured_glb_verify.cpp $(SRCDIR)/trellis_bake.h $(SRCDIR)/trellis_tex.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. -Ithird_party/xatlas $(TESTSDIR)/textured_glb_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(DINOV3_VERIFY): $(TESTSDIR)/dinov3_verify.cpp $(SRCDIR)/dinov3.cpp $(SRCDIR)/dinov3.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/dinov3_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(IMAGE_COND_VERIFY): $(TESTSDIR)/image_cond_verify.cpp $(SRCDIR)/trellis_image.cpp $(SRCDIR)/trellis_image.h $(SRCDIR)/dinov3.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/image_cond_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(IMAGE_TO_GLB): $(TESTSDIR)/image_to_glb.cpp $(SRCDIR)/trellis_image.h $(SRCDIR)/trellis_tex.h $(SRCDIR)/trellis_shape.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. -Ithird_party/xatlas $(TESTSDIR)/image_to_glb.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(FLASH_ATTN_BENCH): $(TESTSDIR)/flash_attn_bench.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flash_attn_bench.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(LINEAR_F8_VERIFY): $(TESTSDIR)/linear_f8_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/linear_f8_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(STL_VERIFY): $(TESTSDIR)/stl_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/stl_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(IMAGE_ORIENT_VERIFY): $(TESTSDIR)/image_orient_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/image_orient_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(BIREFNET_VERIFY): $(TESTSDIR)/birefnet_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/birefnet_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(FLASH_ATTN_VERIFY): $(TESTSDIR)/flash_attn_verify.cpp $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/flash_attn_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(CHARTS_VERIFY): $(TESTSDIR)/charts_verify.cpp $(SRCDIR)/trellis_charts.cpp $(SRCDIR)/trellis_charts.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/charts_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(SOLID_VERIFY): $(TESTSDIR)/solid_verify.cpp $(SRCDIR)/trellis_solid.cpp $(SRCDIR)/trellis_solid.h $(SRCDIR)/trellis_solid_math.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/solid_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(SIMPLIFY_VERIFY): $(TESTSDIR)/simplify_verify.cpp $(SRCDIR)/trellis_simplify.cpp $(SRCDIR)/trellis_simplify.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. $(TESTSDIR)/simplify_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@

$(UNWRAP_CHARTS_VERIFY): $(TESTSDIR)/unwrap_charts_verify.cpp $(SRCDIR)/trellis_bake.h $(QWEN_MODEL_LIB) $(INFERENCE_LIB)
	$(CLANG) $(CXXFLAGS) -I. -Ithird_party/xatlas $(TESTSDIR)/unwrap_charts_verify.cpp -Wl,--start-group $(QWEN_MODEL_LIB) $(INFERENCE_LIB) -Wl,--end-group $(LDFLAGS) -o $@
