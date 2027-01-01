#!/bin/bash
DOCKER_IMAGE=${DOCKER_IMAGE:-local/ai/purhie-gfx1151:latest}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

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
#   trellis2/        TRELLIS.2 (--trellis2): TRELLIS.2-4B, and TRELLIS.2-Turbo (the distilled model, when there);
#                    its DINOv3 and BiRefNet are links into the ComfyUI tree
#   flux2-klein-4b/, FLUX.2-klein-9b-nvfp4/ and FLUX.2-klein-9b/  FLUX.2 klein (4B, 9B NVFP4, 9B BF16): the server finds them here, no
#                    flag; the 9B pair reads Qwen3-8B/ from here, and the 4B's and 9B's VAE and text encoder are links into the ComfyUI tree
#   minimax-h3/      MiniMax-H3-Image (--minimax)
#   Nanonets-OCR2-3B/  the OCR model (--ocr)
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
fi
default_dir MINIMAX_DIR minimax-h3 dit-bf16.gguf text-encoder-bf16.gguf pdd-heads.gguf vae-decoder-f32.gguf
default_dir OCR_DIR Nanonets-OCR2-3B tokenizer.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors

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
# The FLUX.2 klein models need no flag: the server finds them in /models. Their links into the ComfyUI tree (the 4B's text encoder and VAE,
# the 9B pair's VAE) resolve only with ZIMAGE_DIR, which mounts that tree at /comfyui and /zimage, so say so when they are there without it
if [ -z "${ZIMAGE_DIR:-}" ] && [ -n "${MODELS_DIR:-}" ] && { [ -d "$MODELS_DIR/flux2-klein-4b" ] || [ -d "$MODELS_DIR/FLUX.2-klein-9b-nvfp4" ] || [ -d "$MODELS_DIR/FLUX.2-klein-9b" ]; }; then
    echo "run.sh: the FLUX.2 klein models in MODELS_DIR are left out: they need ZIMAGE_DIR (their VAE and text encoder are in the ComfyUI tree)" >&2
fi
# MINIMAX_DIR set: MiniMax-H3-Image's directory is mounted at /minimax and the server gets --minimax /minimax (unless ROCM_ARGS has one)
if [ -n "${MINIMAX_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --minimax "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --minimax /minimax"
fi
# OCR_DIR set: the OCR model's directory (Nanonets-OCR2-3B) is mounted at /ocr and the server gets --ocr /ocr (unless ROCM_ARGS has one).
# Without the model's files there it is said and left out: the server would not start
for f in tokenizer.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
    if [ -n "${OCR_DIR:-}" ] && [ ! -f "$OCR_DIR/$f" ]; then
        echo "run.sh: OCR_DIR=$OCR_DIR has no $f: the OCR model is left out" >&2
        OCR_DIR=
    fi
done
if [ -n "${OCR_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --ocr "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --ocr /ocr"
fi
# ROCM_JOBS_DIR set: the state of the image, audio and 3D jobs (records, input images, answers, stage outputs) is kept there, mounted at /jobs, so that
# a job survives a restart of the container (the server gets --jobs /jobs unless ROCM_ARGS has one)
# The directory is made here, as this user: docker would make it as root, and the server (uid 1000) could not write in it
if [ -n "${ROCM_JOBS_DIR:-}" ] && [ "${DRY_RUN:-0}" != 1 ] && ! mkdir -p "$ROCM_JOBS_DIR"; then
    echo "run.sh: ROCM_JOBS_DIR=$ROCM_JOBS_DIR cannot be made: the jobs are not kept over a restart" >&2
    ROCM_JOBS_DIR=
fi
if [ -n "${ROCM_JOBS_DIR:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --jobs "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --jobs /jobs"
fi

# The health records (the machine's temperatures, power, load and memory, five times a second; see ARCHITECTURE.md) are kept in the
# named volume rocm-health, mounted at /health, so that they outlive a container and a machine crash. HEALTH_DIR (a host directory,
# made as this user, as ROCM_JOBS_DIR's is) takes its place; HEALTH_DIR=off turns the saving off (the sampler then runs in memory only).
# The server gets --health /health unless ROCM_ARGS has --health or --no-health.
HEALTH_VOLUME=
if [ "${HEALTH_DIR:-}" = off ]; then
    HEALTH_DIR=
elif [ -n "${HEALTH_DIR:-}" ]; then
    if [ "${DRY_RUN:-0}" != 1 ] && ! mkdir -p "$HEALTH_DIR"; then
        echo "run.sh: HEALTH_DIR=$HEALTH_DIR cannot be made: the health records are not saved" >&2
        HEALTH_DIR=
    else
        HEALTH_VOLUME="$HEALTH_DIR:/health:rw"
    fi
else
    HEALTH_VOLUME=rocm-health:/health:rw
fi
if [ -n "$HEALTH_VOLUME" ] && [[ " ${ROCM_ARGS:-} " != *" --health "* ]] && [[ " ${ROCM_ARGS:-} " != *" --no-health "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --health /health"
fi

# NEMOTRON_FILE set: the live speech model (a nemotron_asr GGUF on the host) is mounted at /nemotron.gguf and the server gets
# --nemotron /nemotron.gguf (unless ROCM_ARGS has one). A path that is not a file is said and left out: docker would make a
# directory of it, and the server would not start
if [ -n "${NEMOTRON_FILE:-}" ] && [ ! -f "$NEMOTRON_FILE" ]; then
    echo "run.sh: NEMOTRON_FILE=$NEMOTRON_FILE is not a file: the live speech model is left out" >&2
elif [ -n "${NEMOTRON_FILE:-}" ] && [[ " ${ROCM_ARGS:-} " != *" --nemotron "* ]]; then
    ROCM_ARGS="${ROCM_ARGS:-} --nemotron /nemotron.gguf"
fi

# DRY_RUN=1: print what this run would use and stop before touching the container
if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY_RUN: the directories and server options this run would use (MODELS_DIR=${MODELS_DIR:-unset}); nothing is stopped or started"
    for v in ZIMAGE_DIR AUDIOLDM2_DIR TRELLIS2_DIR MINIMAX_DIR OCR_DIR NEMOTRON_FILE ROCM_JOBS_DIR ROCM_STORE_DIR HEALTH_DIR; do
        echo "  $v=${!v:-(none)}"
    done
    echo "  health volume=${HEALTH_VOLUME:-(none)}"
    echo "  ROCM_ARGS=${ROCM_ARGS:-}"
    exit 0
fi

# Clean up any existing container
docker stop $D >/dev/null 2>&1 || true
while [ "$(docker ps -a -q -f name=^$D$)" ]; do
    docker rm $D >/dev/null 2>&1 || true
    sleep 1
done

CID=$(docker run \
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
    $([ -n "$MINIMAX_DIR" ] && echo "-v $MINIMAX_DIR:/minimax:ro") \
    $([ -n "$OCR_DIR" ] && echo "-v $OCR_DIR:/ocr:ro") \
    $([ -n "$NEMOTRON_FILE" ] && [ -f "$NEMOTRON_FILE" ] && echo "-v $NEMOTRON_FILE:/nemotron.gguf:ro") \
    $([ -n "$ROCM_JOBS_DIR" ] && echo "-v $ROCM_JOBS_DIR:/jobs:rw") \
    $([ -n "$HEALTH_VOLUME" ] && echo "-v $HEALTH_VOLUME") \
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
    -e GPU_SHARE=${GPU_SHARE:-100} \
    -e ROCM_ARGS="${ROCM_ARGS:-}" \
    -e INFERENCE_EXPERT_PIN_MB=${INFERENCE_EXPERT_PIN_MB:-65536} \
    $([ -n "$QMATVEC_PREFILL_SPLIT_VARIANT" ] && echo "-e QMATVEC_PREFILL_SPLIT_VARIANT=$QMATVEC_PREFILL_SPLIT_VARIANT") \
    $DOCKER_OPTS \
        $DOCKER_IMAGE \
            "$@") || exit $?

# The container's logs go to ./purhie.log beside this script, appended: the file goes on across container replacements, and each
# new container's follower starts from its first line. docker logs -f ends when the container stops, and --restart=always starts it
# again, so the follower attaches again from that moment. It ends when the container is removed. It stays in image-watch's process
# group, so stopping the group (a new image) ends it too.
log_follow() {  # log_follow CID LOG
    local cid=$1 log=$2 since=
    while docker container inspect "$cid" >/dev/null 2>&1; do
        if [ -n "$since" ]; then
            docker logs -f --since "$since" "$cid" >> "$log" 2>&1
        else
            docker logs -f "$cid" >> "$log" 2>&1
        fi
        since=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)
        sleep 2
    done
}
log_follow "$CID" "$HERE/purhie.log" </dev/null >/dev/null 2>&1 &
exit 0
