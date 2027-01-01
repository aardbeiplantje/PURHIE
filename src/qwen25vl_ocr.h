/* Nanonets-OCR2-3B on the engine: a picture to its transcription (the image processor, the vision tower, the language model, greedy
 * decoding). The C API, for the Perl module (qwen25vl_ocr.cpp). */
#ifndef QWEN25VL_OCR_H
#define QWEN25VL_OCR_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ocr_model ocr_model_t;

/* shard1, shard2: the checkpoint's two safetensors files. vocab: nv token strings by id; merges: nm merge rules "a b" (the Qwen vocabulary).
 * rows: the language model's cache rows (the prompt's tokens and the answer's). NULL on error (ocr_last_error). */
ocr_model_t* ocr_open(const char* shard1, const char* shard2, const char** vocab, size_t nv, const char** merges, size_t nm, int rows);
void ocr_close(ocr_model_t* m);
/* the transcription of an encoded picture (PNG, JPEG: as image_decode_rgba reads them) with the prompt (NULL: the OCR prompt of the
 * oracle), at most max_new tokens. *text is malloc'ed (ocr_free). Returns 0, or -1 (ocr_last_error). */
int ocr_transcribe(ocr_model_t* m, const unsigned char* picture, size_t n, const char* prompt, int max_new, char** text);
/* The background job (the server's): ocr_start the same (0 started, 1 a job is running, -1 an error); ocr_poll: 0 running, 1 done, -1
 * failed, 2 none; ocr_take: the finished job's text (*text malloc'ed: ocr_free), 0, or -1 (ocr_last_error: its error; the job is cleared;
 * also when no job is finished); ocr_cut: 1 when the last finished job's answer stopped at max_new tokens, before its end, else 0 (until the
 * next ocr_start); ocr_cancel: the running job stops after its current token (failed, "cancelled"). */
int ocr_start(ocr_model_t* m, const unsigned char* picture, size_t n, const char* prompt, int max_new);
int ocr_poll(ocr_model_t* m);
int ocr_take(ocr_model_t* m, char** text);
int ocr_cut(ocr_model_t* m);
void ocr_cancel(ocr_model_t* m);
const char* ocr_last_error(void);
void ocr_free(void* p);

#ifdef __cplusplus
}
#endif

#endif /* QWEN25VL_OCR_H */
