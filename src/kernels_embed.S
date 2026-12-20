// kernels_embed.S -- the engine's GPU code objects (build/co/*.co, from the .hip sources) embedded in the
// library, so it needs no files at run time (kernel_loader.cpp loads them with hipModuleLoadData). Assembled
// with -DKERNEL_DIR=<absolute build/co>: .incbin looks in the working directory first, which may hold stale
// copies, so the paths are spelled out.

#define STR_(x) #x
#define STR(x) STR_(x)
#define EMBED(sym, file)              \
    .balign 4096;                     \
    .global sym;                      \
sym:                                  \
    .incbin STR(KERNEL_DIR/file);     \
    .global sym##_end;                \
sym##_end:

// a kernel file built in parts (the Makefile's KPARTS, 8): stem.p0.co to stem.p7.co
#define EMBED_PARTS(sym, stem)          \
    EMBED(sym##_p0, stem.p0.co)         \
    EMBED(sym##_p1, stem.p1.co)         \
    EMBED(sym##_p2, stem.p2.co)         \
    EMBED(sym##_p3, stem.p3.co)         \
    EMBED(sym##_p4, stem.p4.co)         \
    EMBED(sym##_p5, stem.p5.co)         \
    EMBED(sym##_p6, stem.p6.co)         \
    EMBED(sym##_p7, stem.p7.co)

    .section .rodata.inference_kernels, "a", @progbits
EMBED_PARTS(inference_co_matvec_q, matvec_q)
EMBED(inference_co_gpu_ops, gpu_ops.co)
EMBED(inference_co_deltanet, deltanet.co)
EMBED_PARTS(inference_co_attention, attention)
EMBED(inference_co_glm5, glm5_gpu.co)
EMBED(inference_co_qsa, qsa.co)
EMBED(inference_co_talker, talker_gpu.co)
EMBED(inference_co_sd, sd_gpu.co)
EMBED(inference_co_minimax_vae, minimax_vae.co)
EMBED(inference_co_codec, codec_gpu.co)
EMBED(inference_co_nemotron, nemotron_gpu.co)

    .section .note.GNU-stack, "", @progbits
