#!/bin/bash
DOCKER_IMAGE=${DOCKER_IMAGE:-local/ai/purhie-gfx1151:latest}
HERE="$BASH_SOURCE"
HERE="${HERE%/*}"

# Switch case?
DOCKER_OPTS=${DOCKER_OPTS:-""}
case "${1:-}" in
    rocm-server)
        D=purhie
        DOCKER_OPTS="$DOCKER_OPTS -d"
        ;;
    *)
        D=purhie
        DOCKER_OPTS="$DOCKER_OPTS -d"
        ;;
esac

# The host's time zone for the container's clock: TZ when it is set, else the host's zone (timedatectl, else the /etc/localtime
# link); UTC when neither tells
HOST_TZ=${TZ:-$(timedatectl show -p Timezone --value 2>/dev/null || true)}
[ -n "$HOST_TZ" ] || HOST_TZ=$(readlink -f /etc/localtime 2>/dev/null | sed -n 's|.*/zoneinfo/||p')
HOST_TZ=${HOST_TZ:-UTC}

# The model directories the server reads. Each defaults to a subdirectory of MODELS_DIR (the host's models directory, mounted at
# /models) when it holds the files the server needs there, unless the variable is set (set to an empty value, it is off). Nothing
# is copied. The ComfyUI tree is not under MODELS_DIR (it is large): serve.sh sets ZIMAGE_DIR to its host path, and it is mounted at
# /zimage and at /comfyui. Some directories link into that tree with absolute paths (/comfyui/...), which resolve in the container
# only, so they default on only when ZIMAGE_DIR is set.
#   comfyui/         a ComfyUI models directory: Z-Image (--zimage) and Qwen-Image 2.1 (--qwen-image)
#   audioldm2/       AudioLDM 2 (--audioldm2)
#   trellis2/        TRELLIS.2 (--trellis2); its DINOv3 and BiRefNet are links into the ComfyUI tree
#   flux2-klein-4b/  FLUX.2 klein 4B (--flux2); its VAE and text encoder are links into the ComfyUI tree
#   FLUX.2-klein-9b-nvfp4/ and FLUX.2-klein-9b/  FLUX.2 klein 9B, NVFP4 and BF16 (--flux2-9b-nvfp4, --flux2-9b); Qwen3-8B/ is their
#                    text encoder, and the VAE is the ComfyUI tree's (ZIMAGE_DIR)
#   minimax-h3/      MiniMax-H3-Image (--minimax)
# A chat model's vision tower is NAME.mmproj.gguf beside NAME.gguf in MODELS_DIR: the server finds it at each load (no flag).
default_dir() {  # default_dir VAR SUBDIR [FILE...]: VAR as set; else $MODELS_DIR/SUBDIR when it is a directory holding each FILE
    local var=$1 sub=$2 dir f
    shift 2
    [ -n "${!var+set}" ] && return
    [ -n "${MODELS_DIR:-}" ] || return
    dir="$MODELS_DIR/$sub"
    [ -d "$dir" ] || return
    for f in "$@"; do [ -e "$dir/$f" ] || return; done
    printf -v "$var" '%s' "$dir"
}
default_dir ZIMAGE_DIR comfyui diffusion_models/z_image_turbo_bf16.safetensors vae/ae.safetensors text_encoders/qwen_3_4b.safetensors
default_dir AUDIOLDM2_DIR audioldm2 model_index.json
if [ -n "${ZIMAGE_DIR:-}" ]; then
    default_dir TRELLIS2_DIR trellis2 TRELLIS.2-4B
    # klein's VAE and text encoder are links into the ComfyUI tree (mounted at /comfyui with ZIMAGE_DIR), so it defaults on only with it.
    # The server opens klein at its start, with Z-Image and the klein 9B pair below: measured on gfx1151, all of them open and generate
    # in one process (about 58 GB of files). FLUX2_DIR= (set empty) turns the 4B off.
    default_dir FLUX2_DIR flux2-klein-4b transformer.safetensors tokenizer/tokenizer.json
    # The klein 9B's checkpoints (NVFP4 and BF16: flux2-klein-9b-nvfp4 and flux2-klein-9b) with Qwen3-8B's text encoder, and the FLUX.2 VAE
    # from the ComfyUI tree (the 4B's VAE too): on when they are all there. Each variable set empty turns its part off.
    if [ -f "$ZIMAGE_DIR/vae/flux2-vae.safetensors" ]; then
        default_dir FLUX2_9B_NVFP4_DIR FLUX.2-klein-9b-nvfp4 flux-2-klein-9b-nvfp4.safetensors
        default_dir FLUX2_9B_DIR FLUX.2-klein-9b flux-2-klein-9b.safetensors
        default_dir FLUX2_9B_TEXT_DIR Qwen3-8B model.safetensors.index.json tokenizer.json
    fi
fi
default_dir MINIMAX_DIR minimax-h3 dit-bf16.gguf text-encoder-bf16.gguf pdd-heads.gguf vae-decoder-f32.gguf

# Now run
# ZIMAGE_DIR set: the ComfyUI tree is mounted at /zimage (and at /comfyui, see below) and the server gets --zimage /zimage (unless
# ROCM_ARGS has one). Qwen-Image 2.1's files there are served too, as qwen-image-2.1
if [ -n "${ZIMAGE_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --zimage "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --zimage /zimage"
fi
# AUDIOLDM2_DIR set: the AudioLDM 2 model directory is mounted at /audioldm2 and the server gets --audioldm2 /audioldm2 (unless ROCM_ARGS has one)
if [ -n "${AUDIOLDM2_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --audioldm2 "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --audioldm2 /audioldm2"
fi
# TRELLIS2_DIR set: the TRELLIS.2 directory (TRELLIS.2-4B/, TRELLIS-image-large/ckpts/) is mounted at /trellis2 and the server
# gets --trellis2 /trellis2 (unless ROCM_ARGS has one); DINOv3 and BiRefNet are found there or in ZIMAGE_DIR's clip_vision and
# background_removal (a ComfyUI models directory)
if [ -n "${TRELLIS2_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --trellis2 "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --trellis2 /trellis2"
fi
# FLUX2_DIR set: FLUX.2 klein 4B's directory is mounted at /flux2 and the server gets --flux2 /flux2 (unless ROCM_ARGS has one)
if [ -n "${FLUX2_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --flux2 "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --flux2 /flux2"
fi
# FLUX2_9B_* set: the klein 9B checkpoints are mounted at /flux2-9b-nvfp4 and /flux2-9b, Qwen3-8B at /flux2-9b-text, and the FLUX.2 VAE is
# read from /comfyui (ZIMAGE_DIR, so it needs that); the server gets their flags (unless ROCM_ARGS has them)
if [ -n "${FLUX2_9B_TEXT_DIR:-}" ] && [ -n "${FLUX2_9B_NVFP4_DIR:-}${FLUX2_9B_DIR:-}" ]; then
    if [ -z "${ZIMAGE_DIR:-}" ]; then
        echo "run.sh: the klein 9B is left out: it needs ZIMAGE_DIR (its FLUX.2 VAE is in the ComfyUI tree)" >&2
    else
        if [ -n "${FLUX2_9B_NVFP4_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --flux2-9b-nvfp4 "* ]]; then
            ROCM_ARGS="${ROCM_ARGS:-} --flux2-9b-nvfp4 /flux2-9b-nvfp4/flux-2-klein-9b-nvfp4.safetensors"
        fi
        if [ -n "${FLUX2_9B_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --flux2-9b "* ]]; then
            ROCM_ARGS="${ROCM_ARGS:-} --flux2-9b /flux2-9b/flux-2-klein-9b.safetensors"
        fi
        if [[ " ${ROCM_ARGS:-} " != *" --flux2-9b-text "* ]]; then
            ROCM_ARGS="${ROCM_ARGS:-} --flux2-9b-text /flux2-9b-text"
        fi
        if [[ " ${ROCM_ARGS:-} " != *" --flux2-vae "* ]]; then
            ROCM_ARGS="${ROCM_ARGS:-} --flux2-vae /comfyui/vae/flux2-vae.safetensors"
        fi
    fi
fi
# MINIMAX_DIR set: MiniMax-H3-Image's directory is mounted at /minimax and the server gets --minimax /minimax (unless ROCM_ARGS has one)
if [ -n "${MINIMAX_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --minimax "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --minimax /minimax"
fi
# ROCM_JOBS_DIR set: the 3D jobs' state (records, input images, models, stage outputs) is kept there, mounted at /jobs, so that
# a job survives a restart of the container (the server gets --jobs /jobs unless ROCM_ARGS has one)
if [ -n "${ROCM_JOBS_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --jobs "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --jobs /jobs"
fi

# DRY_RUN=1: print what this run would use and stop before touching the container
if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY_RUN: the directories and server options this run would use (MODELS_DIR=${MODELS_DIR:-unset}); nothing is stopped or started"
    for v in ZIMAGE_DIR AUDIOLDM2_DIR TRELLIS2_DIR FLUX2_DIR FLUX2_9B_NVFP4_DIR FLUX2_9B_DIR FLUX2_9B_TEXT_DIR MINIMAX_DIR ROCM_JOBS_DIR ROCM_STORE_DIR; do
        echo "  $v=${!v:-(none)}"
    done
    echo "  ROCM_ARGS=${ROCM_ARGS:-}"
    exit 0
fi

# Clean up any existing container
docker stop $D >/dev/null 2>&1 || true
while [ "$(docker ps -a -q -f name=^$D$)" ]; do
    docker rm $D >/dev/null 2>&1 || true
    sleep 1
done

exec docker run \
    --restart=always \
    --name $D \
    --network=host \
    --ulimit memlock=-1:-1 \
    --ulimit stack=67108864:67108864 \
    --ulimit nofile=65536:65536 \
    --group-add=video \
    --ipc=host \
    --cap-add=SYS_PTRACE \
    --cap-add=SYS_ADMIN \
    --security-opt seccomp=unconfined \
    --group-add=109 \
    --group-add=986 \
    --group-add=992 \
    --device /dev/kfd \
    --device /dev/dri \
    --tmpfs /tmp:rw,suid,exec,size=1G \
    --tmpfs /var/tmp:rw,suid,exec,size=1G \
    --tmpfs /scratch:rw,size=${ROCM_SCRATCH_SIZE:-4G} \
    $([ -n "$MODELS_DIR"    ] && echo "-v $MODELS_DIR:/models:rw") \
    $([ -n "$ROCM_STORE_DIR" ] && echo "-v $ROCM_STORE_DIR:/kvstore:rw") \
    $([ -n "$HF_HOME" ] && echo "-v $HF_HOME:/hf:rw") \
    $([ -n "$ZIMAGE_DIR" ] && echo "-v $ZIMAGE_DIR:/zimage:ro") \
    $([ -n "$ZIMAGE_DIR" ] && echo "-v $ZIMAGE_DIR:/comfyui:ro") \
    $([ -n "$AUDIOLDM2_DIR" ] && echo "-v $AUDIOLDM2_DIR:/audioldm2:ro") \
    $([ -n "$TRELLIS2_DIR" ] && echo "-v $TRELLIS2_DIR:/trellis2:ro") \
    $([ -n "$FLUX2_DIR" ] && echo "-v $FLUX2_DIR:/flux2:ro") \
    $([ -n "$FLUX2_9B_NVFP4_DIR" ] && echo "-v $FLUX2_9B_NVFP4_DIR:/flux2-9b-nvfp4:ro") \
    $([ -n "$FLUX2_9B_DIR" ] && echo "-v $FLUX2_9B_DIR:/flux2-9b:ro") \
    $([ -n "$FLUX2_9B_TEXT_DIR" ] && echo "-v $FLUX2_9B_TEXT_DIR:/flux2-9b-text:ro") \
    $([ -n "$MINIMAX_DIR" ] && echo "-v $MINIMAX_DIR:/minimax:ro") \
    $([ -n "$ROCM_JOBS_DIR" ] && echo "-v $ROCM_JOBS_DIR:/jobs:rw") \
    -e TZ=$HOST_TZ \
    -e XDG_CACHE_HOME=${XDG_CACHE_HOME:-/dev/shm} \
    -e HF_HOME=${HF_HOME:-/hf} \
    -e HF_TOKEN=${HF_TOKEN:-} \
    -e HF_HUB_CACHE=${HF_HUB_CACHE:-/hf/hub} \
    -e MODEL=${MODEL:-} \
    -e MODEL_PATH=${MODEL_PATH:-/models} \
    -e MODELS_DIR=${MODELS_DIR:-} \
    -e MODELS=${MODELS:-} \
    -e LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/opt/rocm/lib:/app/bin} \
    -e HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-11.5.1} \
    -e GGML_CUDA_ENABLE_UNIFIED_MEMORY=${GGML_CUDA_ENABLE_UNIFIED_MEMORY:-1} \
    -e GGML_HIP_FORCE_RS_GPU=${GGML_HIP_FORCE_RS_GPU:-1} \
    -e GGML_HIP_FORCE_KV_GPU=${GGML_HIP_FORCE_KV_GPU:-1} \
    -e GGML_HIP_ALLOC_GRAPH_RESERVE=${GGML_HIP_ALLOC_GRAPH_RESERVE:-2048} \
    $([ -n "$HSA_FORCE_FINE_GRAIN_PCIE" ] && echo "-e HSA_FORCE_FINE_GRAIN_PCIE=$HSA_FORCE_FINE_GRAIN_PCIE") \
    $([ -n "$HIP_LAUNCH_BLOCKING" ] && echo "-e HIP_LAUNCH_BLOCKING=$HIP_LAUNCH_BLOCKING") \
    $([ -n "$AMD_SERIALIZE_KERNEL" ] && echo "-e AMD_SERIALIZE_KERNEL=$AMD_SERIALIZE_KERNEL") \
    $([ -n "$QWEN3TTS_PROFILE" ] && echo "-e QWEN3TTS_PROFILE=$QWEN3TTS_PROFILE") \
    -e HSA_ENABLE_SDMA=${HSA_ENABLE_SDMA:-0} \
    -e ROCM_MODEL=${ROCM_MODEL:-} \
    -e ROCM_MODELS_DIR=${ROCM_MODELS_DIR:-} \
    -e ROCM_INFERENCE=${ROCM_INFERENCE:-1} \
    -e ROCM_CTX=${ROCM_CTX:-} \
    -e ROCM_DRAFT=${ROCM_DRAFT:-} \
    -e ROCM_STORE=${ROCM_STORE:-$([ -n "$ROCM_STORE_DIR" ] && echo /kvstore)} \
    -e ROCM_ARGS="${ROCM_ARGS:-}" \
    -e INFERENCE_EXPERT_PIN_MB=${INFERENCE_EXPERT_PIN_MB:-65536} \
    $([ -n "$QMATVEC_PREFILL_SPLIT_VARIANT" ] && echo "-e QMATVEC_PREFILL_SPLIT_VARIANT=$QMATVEC_PREFILL_SPLIT_VARIANT") \
    $DOCKER_OPTS \
        $DOCKER_IMAGE \
            "$@"
