/* Whisper, the speech recognizer's encoder-decoder (phase A3 of PLAN.md): the GGUF of rocm-convert (its whisper.*
 * keys and encoder.* / decoder.* tensors, F32) on the host in float32, the order of operations of transformers'
 * WhisperForConditionalGeneration. The mel features come from mel.h (whisper_log_mel). */
#ifndef WHISPER_H
#define WHISPER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct whisper_model whisper_model_t;

/* Opens a whisper GGUF (its weights stay mapped). NULL on failure: whisper_last_error. */
whisper_model_t* whisper_open(const char* gguf_path);
void whisper_close(whisper_model_t* model);
const char* whisper_last_error(void);

int whisper_n_mels(const whisper_model_t* model);
int whisper_n_audio_ctx(const whisper_model_t* model);    /* the encoder's positions: 1500 for a 30 s chunk */
int whisper_n_audio_state(const whisper_model_t* model);  /* the width: 384 for tiny */
int whisper_n_vocab(const whisper_model_t* model);
int whisper_eot(const whisper_model_t* model);            /* the end-of-transcript token */

/* The encoder: mel [n_mels][WHISPER_N_FRAMES] (whisper_log_mel's output) to out [n_audio_ctx][n_audio_state]. 0, or -1. */
int whisper_encode(whisper_model_t* model, const float* mel, float* out);

/* Greedy decoding (transformers' generate with the generation_config's suppress_tokens and begin_suppress_tokens): the
 * prompt tokens (e.g. <|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>) and then the most likely token
 * until the end-of-transcript token or max_new tokens. enc is whisper_encode's output. out_tokens receives the tokens
 * after the prompt, without the end-of-transcript token. Returns their count, or -1. */
int whisper_greedy(whisper_model_t* model, const float* enc, const int* prompt, int n_prompt, int max_new, int* out_tokens);

/* A WAV file (RIFF, PCM 8 / 16 / 24 / 32-bit or 32-bit float, any channels) as 16 kHz mono float samples in [-1, 1]:
 * the channels averaged, the rate converted by linear interpolation (not band-limited: a rate other than 16 kHz costs
 * some accuracy). *samples_out is malloc'd (whisper_free_samples). Returns 0, or -1 (whisper_last_error). */
int whisper_decode_wav(const unsigned char* data, size_t n, float** samples_out, size_t* count_out);
void whisper_free_samples(float* samples);

/* The id of a token by its text (e.g. "<|en|>"), or -1. */
int whisper_token_id(const whisper_model_t* model, const char* text);

/* The transcription of up to 30 s of 16 kHz mono samples: the prompt <|startoftranscript|> <|language|> <|transcribe|>
 * <|notimestamps|> (language a code such as "en", NULL for English), then whisper_greedy, the text decoded into text
 * (NUL-terminated, at most text_len bytes; the text as the tokenizer decodes it, with its leading space). Returns the
 * number of tokens, or -1 (also when the text does not fit or the language is unknown). */
int whisper_transcribe(whisper_model_t* model, const float* samples, size_t n, const char* language, char* text,
                       size_t text_len);

/* The same for clips of any length (long-form, PLAN.md W1): Whisper's sequential decoding: windows of at most 30 s, decoded
 * with timestamps and conditioned on the text so far; seek moves to the end of the last complete segment, the texts joined. task: "transcribe" (the language's own text) or "translate" (into English, the <|translate|>
 * token), NULL for transcribe. Returns the total tokens, or -1. */
int whisper_transcribe_task(whisper_model_t* model, const float* samples, size_t n, const char* language, const char* task,
                            char* text, size_t text_len);

/* The background transcription (the server's, so that the loop serves the others meanwhile): whisper_start takes a WAV file's bytes
 * (copied; decoded on the job's thread) with the language and task of whisper_transcribe_task (NULL: English, transcribe). Returns
 * 0 started, 1 a transcription is running (one at a time), or -1 (whisper_last_error: the arguments). whisper_poll: 0 running, 1
 * done, -1 failed, 2 none. whisper_take: the finished job's text into text (NUL-terminated, at most text_len bytes) and its token
 * count into tokens (may be NULL): 0; or -1 (whisper_last_error: the job's failure; the job is cleared), or -1 with
 * "no finished transcription" while it runs or none is started. whisper_cancel: 0 when a running job will stop (at its next
 * decoded token or window: it then fails with "whisper: the transcription was cancelled", or is done if it finished first), 1 when
 * none runs. whisper_close cancels a running job and waits for it. whisper_last_error is per thread. */
int whisper_start(whisper_model_t* model, const unsigned char* wav, size_t n, const char* language, const char* task);
int whisper_poll(whisper_model_t* model);
int whisper_take(whisper_model_t* model, char* text, size_t text_len, int* tokens);
int whisper_cancel(whisper_model_t* model);

/* The long form's temperature fallback (per window): a window whose text compresses above compression_ratio_max (zlib)
 * or whose average log-probability is below avg_logprob_min is decoded again at the temperatures 0.2, 0.4, 0.6, 0.8,
 * 1.0 (sampled, deterministically); the first attempt that passes is taken. When every attempt fails, keep_last 0 (the
 * default) takes the attempt with the highest average log-probability (the lowest temperature on a tie), keep_last 1
 * takes the last attempt as the reference does. The defaults are 2.4, -1.0 and 0. */
void whisper_set_fallback(whisper_model_t* model, float compression_ratio_max, float avg_logprob_min, int keep_last);
/* The decoder passes (the windows' attempts) of the last whisper_transcribe_task, or 0. */
int whisper_fallback_attempts(const whisper_model_t* model);
/* The compression ratio of UTF-8 text: its bytes over the bytes of its zlib stream (Python's zlib.compress). */
float whisper_compression_ratio(const char* text, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* WHISPER_H */
