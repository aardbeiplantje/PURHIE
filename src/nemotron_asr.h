/* Nemotron speech streaming (nvidia/nemotron-speech-streaming-en-0.6b, PLAN.md item 22, L1): the log-mel front end, the
 * cache-aware FastConformer encoder, the RNN-T prediction net and joint, and greedy decoding, on the host in float32 from
 * the GGUF of rocm-convert (its nemotron_asr.* keys and the checkpoint's tensors, F32). The order of operations is
 * transformers' NemotronAsrStreamingForRNNT (tools/nemotron_oracle.py is its reference: the per-chunk features and encoder
 * outputs, the transcripts).
 *
 * A stream is fed chunks of log-mel frames. A chunk has 1 + 8 * R frames first and then 8 * (R + 1) (R: the right
 * context, one of 0, 1, 6, 13 in encoder frames of 80 ms; the frames are 10 ms). Its encoder output is 1 + R frames first,
 * then R + 1 (the subsampling by 8). The caches are the subsampling convolutions' one frame, the depthwise convolutions'
 * eight frames, and the attention's last 70 keys and values per layer. */
#ifndef NEMOTRON_ASR_H
#define NEMOTRON_ASR_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nemotron_asr nemotron_asr_t;        /* the weights (mapped in place) and the hyperparameters */
typedef struct nemotron_stream nemotron_stream_t;  /* one stream's encoder caches */
typedef struct nemotron_decoder nemotron_decoder_t; /* one stream's RNN-T state and the tokens it has emitted */

#define NEMOTRON_N_MELS 128
#define NEMOTRON_HIDDEN 1024   /* the encoder's width (the encoder output); the joint works at 640 */

nemotron_asr_t* nemotron_asr_open(const char* gguf_path);  /* NULL on failure: nemotron_asr_last_error */
void nemotron_asr_close(nemotron_asr_t* m);
const char* nemotron_asr_last_error(void);

int nemotron_asr_n_mels(const nemotron_asr_t* m);           /* 128 */
int nemotron_asr_vocab(const nemotron_asr_t* m);            /* 1025: 1024 pieces and the blank */
int nemotron_asr_blank(const nemotron_asr_t* m);            /* 1024 */
int nemotron_asr_default_lookahead(const nemotron_asr_t* m); /* 13: the offline pass's right context */
int nemotron_asr_check_lookahead(const nemotron_asr_t* m, int lookahead);  /* 1 if the checkpoint supports it */

/* The log-mel frames [first, first + n_frames) of a clip (16 kHz mono, float in [-1, 1]), centred as the processor's
 * torch.stft(center=True): frame f is the window of the preemphasised samples [160 f - 256, 160 f + 256), zero outside the
 * clip. The frames at or past n / 160 are zero: the processor's mask of a centred pass (floor(n / hop) valid frames). out is
 * [n_frames][128]. Returns 0, or -1 (bad arguments). */
int nemotron_log_mel(const nemotron_asr_t* m, const float* samples, size_t n, size_t first, size_t n_frames, float* out);

/* The encoder over a whole clip in one pass (no caches; the attention's right context is the default lookahead):
 * mel [n_frames][128] to out [encoded][1024], encoded about n_frames / 8 + 1 (the frames the subsampling gives).
 * On the device when one is open (NEMOTRON_DEVICE=cpu keeps the host pass). Returns encoded, or -1. */
int nemotron_encode_offline(nemotron_asr_t* m, const float* mel, int n_frames, float* out);

/* A stream's encoder state: lookahead is the right context (one the checkpoint supports: 0, 1, 6 or 13 for the English model; 0, 3, 6
 * or 13 for the successor). NULL on failure. */
nemotron_stream_t* nemotron_stream_new(nemotron_asr_t* m, int lookahead);
void nemotron_stream_free(nemotron_stream_t* s);

/* The next chunk of mel frames (mel [n_frames][128]: 1 + 8 R for the first chunk, 8 (R + 1) after) to out [frames][1024].
 * Returns the number of encoder frames written (out must hold n_frames / 8 + 1 of them), or -1. */
int nemotron_encode_chunk(nemotron_asr_t* m, nemotron_stream_t* s, const float* mel, int n_frames, float* out);

/* The RNN-T decoder: a new one (the blank as the first input, as the transducer's start) and the greedy search over encoder
 * frames [frames][1024]: each frame emits symbols until a blank (at most max_symbols per frame, then the next frame).
 * The emitted pieces are kept in the decoder; nemotron_decoder_tokens gives them, nemotron_decoder_text the text (the
 * pieces with their spaces, the leading one dropped: the processor's decode with skip_special_tokens). Returns the count
 * of the frame's emitted tokens, or -1. */
nemotron_decoder_t* nemotron_decoder_new(nemotron_asr_t* m);
void nemotron_decoder_free(nemotron_decoder_t* d);
/* A copy of a decoder: its state and the tokens it has emitted (the revision tier continues from the committed state). */
nemotron_decoder_t* nemotron_decoder_clone(const nemotron_decoder_t* d);
/* 1 when the token's piece begins a word (the Metaspace marker), 0 when it does not, -1 for a bad id. */
int nemotron_token_starts_word(const nemotron_asr_t* m, int id);
int nemotron_decode_frames(nemotron_asr_t* m, nemotron_decoder_t* d, const float* frames, int n_frames);
int nemotron_decoder_n_tokens(const nemotron_decoder_t* d);
const int* nemotron_decoder_tokens(const nemotron_decoder_t* d);
/* The text of the decoder's tokens into text (NUL-terminated, at most text_len bytes). Returns its length, or -1. */
int nemotron_decoder_text(const nemotron_asr_t* m, const nemotron_decoder_t* d, char* text, size_t text_len);
/* The encoder frame each of the decoder's tokens was emitted in (0-based over the frames the decoder has been given). */
const int* nemotron_decoder_token_frames(const nemotron_decoder_t* d);
/* The language prompt of the 40-locale successor (a model without one has 0 prompts and default -1). A decoder starts on the
 * default (auto); nemotron_decoder_set_prompt picks another (0 .. prompts - 1; -1 with the error when the model has none).
 * nemotron_asr_prompt_id maps a locale ("en-US", "fr-FR", ...) to its prompt id, or -1 for one the model does not know. The
 * encoder frames are conditioned on the prompt by the prompt projector before encoder_projector. */
int nemotron_asr_prompts(const nemotron_asr_t* m);
int nemotron_asr_default_prompt(const nemotron_asr_t* m);
int nemotron_asr_prompt_id(const nemotron_asr_t* m, const char* locale);
/* The i-th locale the model takes (0 .. the table's length - 1, in its order; NUL-terminated, owned by the model), with its prompt id
 * in *id. A locale may share its id with an alias ("en" and "en-US" are both 0). NULL past the end. */
const char* nemotron_asr_locale_at(const nemotron_asr_t* m, int i, int* id);
int nemotron_decoder_set_prompt(const nemotron_asr_t* m, nemotron_decoder_t* d, int id);
/* The decoder's input for encoder frames [frames][1024] (the prompt projector when the model has one, then encoder_projector):
 * out [frames][640], as nemotron_decode_frames computes it. Returns frames, or -1. For the checks against the oracle's fused
 * features (tests/nemotron_fuse_verify.cpp). */
int nemotron_project_frames(nemotron_asr_t* m, nemotron_decoder_t* d, const float* frames, int n_frames, float* out);
/* The text of n token ids (the pieces as nemotron_decoder_text joins them) into text, as nemotron_decoder_text. Returns its
 * length, or -1. */
int nemotron_tokens_text(const nemotron_asr_t* m, const int* ids, int n, char* text, size_t text_len);

/* A live stream: the front end on the samples as they arrive, the encoder's caches and the decoder, for one right context.
 * Its chunks are the processor's streamed ones (the first is the first 160 * 8 R + 200 samples; each later one is 8 (R + 1)
 * frames over 160 * 8 (R + 1) + 400 samples), so the streamed text equals tools/nemotron_oracle.py's. A token is final when
 * it is emitted: the right context lies inside the stream, so the encoder's frames are not revised. */
typedef struct nemotron_session nemotron_session_t;
/* Called after each chunk is encoded, with its log-mel [n_mel][128] and encoder output [n_enc][1024] (for the checks). */
typedef void (*nemotron_chunk_hook)(void* user, const float* mel, int n_mel, const float* enc, int n_enc);

nemotron_session_t* nemotron_session_new(nemotron_asr_t* m, int lookahead);  /* NULL on failure */
void nemotron_session_free(nemotron_session_t* s);
void nemotron_session_set_chunk_hook(nemotron_session_t* s, nemotron_chunk_hook hook, void* user);
/* Feeds pcm (n samples, 16 kHz mono, float in [-1, 1]); every chunk whose audio is in is encoded and decoded. last: 1 when the
 * clip ends, which encodes the rest, the last chunk padded with zeros past the clip's end as the processor pads it. Returns
 * the encoder frames (80 ms each) this call decoded, or -1. */
int nemotron_session_push(nemotron_asr_t* m, nemotron_session_t* s, const float* pcm, size_t n, int last);
/* The push on a background thread (the server's: the loop serves the others meanwhile). nemotron_session_begin copies the
 * samples and starts nemotron_session_push on a thread: 0 started; 1 a push is running (on this session, or on another session
 * of the model: one at a time, the encoder's state is the model's); -1 (nemotron_asr_last_error). nemotron_session_job: 0
 * running, 1 done, -1 failed, 2 none. The session's state (poll, text, frames, ended) is read once its job is done and taken.
 * nemotron_session_take: the finished push's frames (as nemotron_session_push returns them), or -1 with the failure in
 * nemotron_asr_last_error. nemotron_session_free waits for a push still running; nemotron_asr_close waits for any. Do not mix
 * the synchronous push with a background one on the same session. */
int nemotron_session_begin(nemotron_asr_t* m, nemotron_session_t* s, const float* pcm, size_t n, int last);
int nemotron_session_job(const nemotron_session_t* s);
int nemotron_session_take(nemotron_session_t* s);
/* The tokens committed since the last poll: their ids and the encoder frame each was emitted in (frame 0 is the first chunk's
 * first frame). Returns how many were written (at most cap). */
int nemotron_session_poll(nemotron_session_t* s, int* tokens, int* frames, int cap);
/* The text of all the committed tokens (NUL-terminated, at most text_len bytes). Returns its length, or -1. */
int nemotron_session_text(const nemotron_asr_t* m, const nemotron_session_t* s, char* text, size_t text_len);
int nemotron_session_frames(const nemotron_session_t* s);  /* encoder frames decoded so far */
int nemotron_session_ended(const nemotron_session_t* s);   /* 1 once the clip's last chunk is encoded */
/* The session's language prompt (the successor's; see nemotron_decoder_set_prompt). Set before the first push. 0, or -1 with the
 * error (no prompt in the model, or a bad id). */
int nemotron_session_set_prompt(nemotron_asr_t* m, nemotron_session_t* s, int id);
/* The revision tier (PLAN.md item 22, L4), set before the first push. window: the trailing audio a revision re-decodes, in encoder
 * frames of 80 ms (at least 14; 0 turns the tier off). With it on, a revision runs every 2 s of audio, and the last push runs the
 * final one over the whole audio: the offline pass over the window, the decoder continued from the committed frontier. The tokens
 * before the frontier are committed (poll and nemotron_session_text give them, final); the rest is tentative
 * (nemotron_session_tentative_text), and the next revision may change it. With the tier off the live tokens are committed as they
 * are emitted. Returns 0, or -1. */
int nemotron_session_set_revision(nemotron_asr_t* m, nemotron_session_t* s, int window);
/* The tentative text: the words after the committed text (NUL-terminated, at most text_len bytes); empty with the tier off and after
 * the final revision. Returns its length, or -1. */
int nemotron_session_tentative_text(const nemotron_asr_t* m, const nemotron_session_t* s, char* text, size_t text_len);
/* The tentative tokens, as the tentative text is made of them: their ids and encoder frames, at most cap. Returns the count, or -1. */
int nemotron_session_tentative_tokens(const nemotron_asr_t* m, const nemotron_session_t* s, int* ids, int* frames, int cap);

#ifdef __cplusplus
}
#endif

#endif /* NEMOTRON_ASR_H */
