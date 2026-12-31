#!/bin/bash
# serve.sh: this checkout's container (run.sh), replaced when the image changes. image-watch.sh stops its command and
# returns when a new image appears (a build of this checkout tags one); then this script runs again from the file on
# disk: run.sh runs again, which stops and replaces the container with the new image, and an edited serve.sh takes
# effect with the next build. It runs no docker commands itself: the container is run.sh's, the watch is image-watch.sh's.
# Run it from any place: the scripts next to it are used. Run this, not image-watch.sh alone: nothing else starts the
# container again after an image change.
#
#   ./serve.sh                  the defaults below, in the foreground; Ctrl-C stops it
#   DRY_RUN=1 ./serve.sh        print the commands that would run, and exit
#
# Defaults for this host, each set in the environment to change it:
#   ROCM_IMAGE      the image to watch: what the build tags (default local/ai/purhie-gfx1151:latest)
#   INTERVAL        seconds between the image checks (default 10)
#   PULL            1: docker pull before each check, for a registry image (default 0: the local build)
#   ROCM_ARGS       the rocm-inference-server's options (default: --store-max 32 --parallel 4, and the expander below)
#   EXPANDER        the chat model that expands a MiniMax-H3-Image prompt (default Qwen3.5-4B-ROCMFP4: a quicker thinking pass, so a
#                   request finishes sooner; the PE expander is a Qwen3.8-27B fine-tune; empty turns it off). On when MODELS_DIR/expander-prompts has the release's
#                   task_prompt.txt; a request can still say "expand": false
#   ROCM_STORE_DIR  the KV block store on the host (default /mnt/data3/rocm-kvstore)
#   ROCM_JOBS_DIR   the jobs kept over a restart, on the host (default /mnt/data3/rocm-jobs; empty turns it off): a picture or sound job that was
#                   running starts again, and the finished ones keep their answers (run.sh passes it as --jobs)
#   MODELS_DIR      the models on the host (default /mnt/data3/models)
#   ZIMAGE_DIR      the ComfyUI models tree on the host, mounted at /zimage and /comfyui (default /mnt/data1/comfyui-data/models;
#                   empty turns off the ComfyUI models, and TRELLIS.2's links into it)
#   NEMOTRON_FILE   the live speech model on the host, a nemotron_asr GGUF, mounted at /nemotron.gguf (run.sh passes it as --nemotron;
#                   default MODELS_DIR/nemotron-asr/nemotron-3.5-asr-streaming-0.6b.f32.gguf, the 40-locale successor; the English
#                   model is nemotron-speech-streaming-en-0.6b.f32.gguf in /mnt/data3/rocm-work/nemotron-asr, set it to use that one;
#                   empty turns it off)
#   OCR_DIR         the OCR model on the host, mounted at /ocr (run.sh passes it as --ocr; default MODELS_DIR/Nanonets-OCR2-3B; empty turns it off)
#   HEALTH_DIR      the health records (temperatures, power, load, memory, five times a second) on the host, a folder (run.sh mounts
#                   it at /health and passes --health); default: the named docker volume rocm-health; off turns the saving off
#   RETRY           seconds before running again when image-watch fails (default 30)
# The body is one function: bash reads all of it before it runs anything, so editing this file while a run is
# waiting on the watcher cannot corrupt that run (the run ends with exec of this file, which reads the new version).
main() {
    set -u

    HERE="$(cd "$(dirname "$0")" && pwd)"
    IMAGE=${ROCM_IMAGE:-local/ai/purhie-gfx1151:latest}
    INTERVAL=${INTERVAL:-10}
    PULL=${PULL:-0}
    RETRY=${RETRY:-30}
    export ROCM_STORE_DIR=${ROCM_STORE_DIR:-/mnt/data3/rocm-kvstore}
    export ROCM_JOBS_DIR=${ROCM_JOBS_DIR-/mnt/data3/rocm-jobs}
    export MODELS_DIR=${MODELS_DIR:-/mnt/data3/models}
    export ZIMAGE_DIR=${ZIMAGE_DIR-/mnt/data1/comfyui-data/models}
    export NEMOTRON_FILE=${NEMOTRON_FILE-$MODELS_DIR/nemotron-asr/nemotron-3.5-asr-streaming-0.6b.f32.gguf}
    export OCR_DIR=${OCR_DIR-$MODELS_DIR/Nanonets-OCR2-3B}
    # the MiniMax prompt expansion (--expander): the chat model EXPANDER, with the release's prompts in MODELS_DIR/expander-prompts
    # (the server reads them from /models there); off without the prompts, so that the server starts either way
    EXPANDER=${EXPANDER-Qwen3.5-4B-ROCMFP4}
    expander_args=
    if [ -n "$EXPANDER" ] && [ -f "$MODELS_DIR/expander-prompts/task_prompt.txt" ]; then
        expander_args="--expander $EXPANDER --expander-prompts /models/expander-prompts"
    fi
    export ROCM_ARGS=${ROCM_ARGS:---store-max 32 --parallel 4 $expander_args}

    pull_opt=
    [ "$PULL" = 1 ] && pull_opt=--pull

    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "$HERE/image-watch.sh -i $INTERVAL $pull_opt $IMAGE -- bash $HERE/run.sh"
        echo "then: bash $HERE/serve.sh"
        echo "ROCM_ARGS=$ROCM_ARGS"
        exit 0
    fi

    # Ctrl-C ends the watch: this script stops, instead of running again below
    trap 'exit 130' INT TERM

    "$HERE/image-watch.sh" -i "$INTERVAL" $pull_opt "$IMAGE" -- bash "$HERE/run.sh"
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "serve: image-watch exited $rc, running again in ${RETRY}s"
        sleep "$RETRY"
    fi
    # the image changed: run this script again from the file on disk
    exec bash "$HERE/serve.sh"
}

main "$@"
