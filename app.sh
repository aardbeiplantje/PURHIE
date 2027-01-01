#!/bin/bash

# Usage:
#   app.sh [subcommand] [args...]
#   app.sh                          # server (default)
#   app.sh rocm-server [model.gguf] # ROCm::Inference only, at /rocm/v1/ (no model: every model in /models)

# --- Environment Setup ---
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}
export LD_LIBRARY_PATH=${ROCM_PATH}/lib
export PATH=${ROCM_PATH}/bin:$PATH
export HSA_OVERRIDE_GFX_VERSION=11.5.1
export HIP_VISIBLE_DEVICES=0
# HIP_LAUNCH_BLOCKING=1 / AMD_SERIALIZE_KERNEL=1 serialize every kernel launch (debugging, or a workaround for
# GPU hangs): off unless set (run.sh passes them through)
export ROCM_METADATA_WAIT_TIMEOUT=1000
export ROCM_ALLOW_INT8_MIXED_PRECISION=1
export HIP_FORCE_DEV_KERNARG=1
export HSA_ENABLE_CONCURRENT_EXEC=1
# export HSA_FORCE_FINE_GRAIN_PCIE=1  # Can cause GPU lockups on some firmware
export AMD_LOG_LEVEL=0
export HSA_LOG_LEVEL=0
export HSA_DISABLE_CRASH_DUMP=1
export HSA_ENABLE_SDMA=0
export XDG_CACHE_HOME=/hf

# --- Mode-specific overrides ---
export ROCBLAS_USE_HIPBLASLT=${ROCBLAS_USE_HIPBLASLT:-0}
export HSA_ENABLE_SDMA=${HSA_ENABLE_SDMA:-0}

# --- ROCm::Inference (rocm-hip): rocm-inference-server, OpenAI-compatible, on /tmp/rocm-inference.sock, reached
# through nginx at /rocm/v1/... ROCM_MODEL=<model.gguf>: that model, loaded at start; else every model in
# ROCM_MODELS_DIR (default /models), listed at /rocm/v1/models and loaded when a request names it (nothing held
# until then) ---
ROCM_HIP=${ROCM_HIP:-/opt/rocm-hip}
start_rocm_inference() {
    local which
    if [ -n "${ROCM_MODEL:-}" ]; then
        local model=$ROCM_MODEL
        [ -f "$model" ] || model=${M_DIR:-/models}/$model
        which=(--model "$model")
    else
        which=(--models-dir "${ROCM_MODELS_DIR:-${M_DIR:-/models}}")
    fi
    # the large outputs (the 3D models) in the scratch tmpfs run.sh mounts at /scratch; nginx sends them (nginx.conf:
    # /rocm-files/). Without a writable /scratch the server keeps its own directory in /dev/shm
    local files=${ROCM_FILES:-/scratch}
    [ -d "$files" ] && [ -w "$files" ] || files=
    # the server's share of the GPU, in percent: POST /v1/gpu/share writes it here, libgpushare.so follows it. Starts at GPU_SHARE
    local share=(GPU_SHARE_FILE=/dev/shm/gpu-share LD_PRELOAD="$ROCM_HIP/lib/libgpushare.so")
    if [ ! -f "$ROCM_HIP/lib/libgpushare.so" ] || ! echo "${GPU_SHARE:-100}" > /dev/shm/gpu-share; then
        echo "app.sh: no GPU share setting (libgpushare.so or /dev/shm/gpu-share)" >&2
        share=()
    fi
    # never with the kernel-serializing debug switches
    env -u HIP_LAUNCH_BLOCKING -u AMD_SERIALIZE_KERNEL "${share[@]}" \
        PERL5LIB="$ROCM_HIP/perl5/lib/perl5${PERL5LIB:+:$PERL5LIB}" \
        perl "$ROCM_HIP/perl5/bin/rocm-inference-server" \
            "${which[@]}" \
            --listen /tmp/rocm-inference.sock \
            ${ROCM_CTX:+--ctx "$ROCM_CTX"} \
            ${ROCM_DRAFT:+--draft "$ROCM_DRAFT"} \
            ${ROCM_STORE:+--store "$ROCM_STORE"} \
            ${files:+--files "$files"} \
            ${ROCM_ARGS:-} &
    ROCM_PID=$!
}

# nginx and the server, both children of this shell, which stays PID 1: docker stop's SIGTERM reaches only PID 1, and the
# processes left when it exits are SIGKILLed. So the signal goes on to both (rocm-inference-server writes the KV store
# snapshots it holds in memory on SIGTERM), and this waits for them.
# When either ends by itself (the server killed by the kernel for lack of memory, a crash), the other is stopped and the
# container exits with an error: docker sees it and starts it again (run.sh: --restart=always), as systemd or compose would.
# With nginx left running, a dead server went unseen: 502 for half an hour (2026-12-24)
serve_nginx() {
    set -x
    /usr/sbin/nginx -c /nginx.conf -g "daemon off;" &
    { set +x; } 2>/dev/null
    local nginx=$! rc=0 who= name how stopping=
    trap 'stopping=1; kill -TERM $nginx $ROCM_PID 2>/dev/null' TERM INT
    while [ -z "$who" ]; do  # (a signal ends a wait early, with no process in who)
        wait -n -p who "$nginx" "$ROCM_PID"; rc=$?
        [ "$rc" -eq 127 ] && break  # (neither is left)
    done
    if [ -z "$stopping" ]; then
        name=nginx
        [ "$who" = "$ROCM_PID" ] && name=rocm-inference-server
        if [ "$rc" -gt 128 ] && how=$(kill -l $((rc - 128)) 2>/dev/null); then  # (128 + N: ended by signal N)
            how="exit code $rc, signal $((rc - 128)) (SIG$how)"
            [ "$rc" -eq 137 ] && how="$how, out of memory? see dmesg"
        else
            how="exit code $rc, no signal"
        fi
        echo "app.sh: $(date '+%F %T') $name (pid $who) ended by itself: $how; the container stops, for docker to start it again" >&2
        [ "$rc" -eq 0 ] && rc=1
    fi
    kill -TERM "$nginx" "$ROCM_PID" 2>/dev/null
    while [ -n "$(jobs -pr)" ]; do wait; done
    exit $rc
}

# --- Subcommand dispatch ---
SUBCMD="${1:-rocm-server}"

case "$SUBCMD" in
    # ---- server (default) ----
    bash|sh)
        exec "$@"
        ;;

    # ---- rocm-server: ROCm::Inference only, at /rocm/v1/... ----
    rocm-server)
        shift
        ROCM_MODEL=${1:-${ROCM_MODEL:-}}
        start_rocm_inference
        serve_nginx
        ;;

    # ---- help ----
    --help|-h|help)
        echo "Usage: app.sh [subcommand] [args...]"
        echo ""
        echo "Subcommands:"
        echo "  rocm-server       ROCm::Inference only, at /rocm/v1/ (e.g. app.sh rocm-server Qwen3.5-4B-ROCMFP4.gguf;"
        echo "                    no model: every model in /models, loaded on request)"
        echo "  help              Show this help"
        echo ""
                ;;

    *)
        echo "Unknown subcommand: $SUBCMD" >&2
        echo "Run 'app.sh help' for usage." >&2
        exit 1
        ;;
esac
