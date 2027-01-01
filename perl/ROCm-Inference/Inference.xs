/* Inference.xs -- thin XS mapping of the inference C library (src/inference.h) for ROCm::Inference.
 *
 * One Perl function per C function, the model handle first; no classes. Conventions:
 *   - errors croak with the library's message (inference_get_last_error);
 *   - text goes in and out as Perl character strings (UTF-8 in the library);
 *   - token lists are array references.
 * The handle is a blessed scalar reference only so that a model is freed when its last reference goes away
 * (DESTROY); free_model frees it explicitly. Everything else (chat templates, sessions, files) is plain Perl
 * in lib/ROCm/Inference.pm. */

#define PERL_NO_GET_CONTEXT
#include "EXTERN.h"
#include "perl.h"
#include "XSUB.h"
#include <math.h>
#include <fcntl.h>
#include <unistd.h>

#include "inference.h"
#include "vision.h"
#include "gemma4_vision.h"
#include "gemma3_vision.h"
#include "gemma4_preprocess.h"
#include "image.h"
#include "mrope.h"
#include "whisper.h"
#include "nemotron_asr.h"
#include "qwen3tts_speech.h"
#include "audio.h"
#include "sd.h"
#include "minimax_pipe.h"
#include "zimage_pipe.h"
#include "flux2_api.h"
#include "flux2_dev_api.h"
#include "audioldm2_api.h"
#include "trellis2_api.h"
#include "qwenimage21_pipe.h"
#include "qwenimage1_pipe.h"
#include "qwen25vl_ocr.h"
#include <stdlib.h>
#include <string.h>

/* the MiniMax pipeline's log (mm_note): the Perl sub that _mm_set_log gives, called in this thread while the pipeline runs */
static SV* g_mm_log_cb = NULL;
static void perl_mm_log(void* ctx, const char* event, const char* msg) {
    dTHX;
    dSP;
    (void)ctx;
    if (!g_mm_log_cb) return;
    ENTER;
    SAVETMPS;
    PUSHMARK(SP);
    XPUSHs(sv_2mortal(newSVpv(event, 0)));
    XPUSHs(sv_2mortal(newSVpv(msg, 0)));
    PUTBACK;
    call_sv(g_mm_log_cb, G_DISCARD | G_EVAL);
    FREETMPS;
    LEAVE;
}

/* a speech handle: the talker and the codec of one voice-capable model pair */
typedef struct {
    qwen3tts_model_t* m;
    qwen3tts_codec_t* c;
} speech_handle;

#define HANDLE_CLASS "ROCm::Inference::Model"

static inference_model_t* handle_ptr(pTHX_ SV* sv, int allow_freed) {
    if (!SvROK(sv) || !sv_derived_from(sv, HANDLE_CLASS)) croak("ROCm::Inference: not a model handle");
    inference_model_t* m = INT2PTR(inference_model_t*, SvIV(SvRV(sv)));
    if (!m && !allow_freed) croak("ROCm::Inference: model handle already freed");
    return m;
}

#define LOAD_CLASS "ROCm::Inference::Load"

static inference_load_t* load_ptr(pTHX_ SV* sv, int allow_freed) {
    if (!SvROK(sv) || !sv_derived_from(sv, LOAD_CLASS)) croak("ROCm::Inference: not a load (load_begin, prefetch_begin)");
    inference_load_t* l = INT2PTR(inference_load_t*, SvIV(SvRV(sv)));
    if (!l && !allow_freed) croak("ROCm::Inference: load already freed");
    return l;
}

static void croak_last(pTHX_ const char* what, int rc) {
    const char* e = inference_get_last_error();
    croak("ROCm::Inference::%s: %s (%d)", what, e && e[0] ? e : inference_strerror((inference_error_t)rc), rc);
}

/* Perl array ref of token ids -> malloc'ed int32 array (caller frees with Safefree) */
static int32_t* ids_from_av(pTHX_ SV* ref, int* n) {
    if (!SvROK(ref) || SvTYPE(SvRV(ref)) != SVt_PVAV) croak("ROCm::Inference: expected an array reference of token ids");
    AV* av = (AV*)SvRV(ref);
    const SSize_t len = av_len(av) + 1;
    int32_t* ids;
    Newx(ids, len > 0 ? len : 1, int32_t);
    for (SSize_t i = 0; i < len; ++i) {
        SV** e = av_fetch(av, i, 0);
        ids[i] = e ? (int32_t)SvIV(*e) : 0;
    }
    *n = (int)len;
    return ids;
}

static SV* text_sv(pTHX_ const char* s, STRLEN len) {
    SV* sv = newSVpvn(s, len);
    if (is_utf8_string((const U8*)s, len)) SvUTF8_on(sv);
    return sv;
}

/* on_token callback: calls the Perl sub with (token, text); a true return value stops generation. A die in the
 * sub stops it too and is rethrown after the C call returns. */
struct cb_ctx {
#ifdef PERL_IMPLICIT_CONTEXT
    PerlInterpreter* perl;
#endif
    SV* code;
    SV* error;
};

static int on_token_cb(void* user, int32_t token, const char* text, int len) {
    struct cb_ctx* c = (struct cb_ctx*)user;
#ifdef PERL_IMPLICIT_CONTEXT
    dTHXa(c->perl);
#endif
    dSP;
    int stop = 0;
    ENTER;
    SAVETMPS;
    PUSHMARK(SP);
    XPUSHs(sv_2mortal(newSViv(token)));
    XPUSHs(sv_2mortal(text_sv(aTHX_ text, (STRLEN)len)));
    PUTBACK;
    const int count = call_sv(c->code, G_SCALAR | G_EVAL);
    SPAGAIN;
    if (SvTRUE(ERRSV)) {
        c->error = newSVsv(ERRSV);
        stop = 1;
        if (count > 0) (void)POPs;
    } else if (count > 0) {
        stop = SvTRUE(POPs) ? 1 : 0;
    }
    PUTBACK;
    FREETMPS;
    LEAVE;
    return stop;
}

static SV* opt(pTHX_ HV* h, const char* key) {
    SV** v = h ? hv_fetch(h, key, (I32)strlen(key), 0) : NULL;
    return v && SvOK(*v) ? *v : NULL;
}

/* generate / stream_begin options (all optional): max_new_tokens, temperature, top_k, top_p, min_p,
 * repeat_penalty, presence_penalty, repeat_last_n, seed, stop => [strings], ignore_eog, reuse_prefix, checkpoint_tail. Returns the
 * stop strings' array (Safefree it after the call that uses g), NULL when none. */
static const char** gen_options(pTHX_ HV* o, inference_gen_options* g, const char* who) {
    *g = inference_gen_default_options();
    SV* v;
    if ((v = opt(aTHX_ o, "max_new_tokens"))) g->max_new_tokens = (int)SvIV(v);
    if ((v = opt(aTHX_ o, "temperature"))) g->sampler.temperature = (float)SvNV(v);
    if ((v = opt(aTHX_ o, "top_k"))) g->sampler.top_k = (int)SvIV(v);
    if ((v = opt(aTHX_ o, "top_p"))) g->sampler.top_p = (float)SvNV(v);
    if ((v = opt(aTHX_ o, "min_p"))) g->sampler.min_p = (float)SvNV(v);
    if ((v = opt(aTHX_ o, "repeat_penalty"))) g->sampler.repeat_penalty = (float)SvNV(v);
    if ((v = opt(aTHX_ o, "presence_penalty"))) g->sampler.presence_penalty = (float)SvNV(v);
    if ((v = opt(aTHX_ o, "repeat_last_n"))) g->sampler.repeat_last_n = (int)SvIV(v);
    if ((v = opt(aTHX_ o, "seed"))) g->sampler.seed = (uint64_t)SvUV(v);
    if ((v = opt(aTHX_ o, "ignore_eog"))) g->ignore_eog = SvTRUE(v) ? 1 : 0;
    if ((v = opt(aTHX_ o, "reuse_prefix"))) g->reuse_prefix = SvTRUE(v) ? 1 : 0;
    if ((v = opt(aTHX_ o, "checkpoint_tail"))) g->checkpoint_tail = (int)SvIV(v);
    if ((v = opt(aTHX_ o, "prefill_chunk"))) g->prefill_chunk = (int)SvIV(v);
    if ((v = opt(aTHX_ o, "logprobs"))) g->logprobs = SvTRUE(v) ? 1 : 0;
    if ((v = opt(aTHX_ o, "logprob_top"))) {
        const IV k = SvIV(v);
        if (k < 0 || k > INFERENCE_MAX_LOGPROB_TOP)
            croak("ROCm::Inference::%s: logprob_top: 0 to %d, not %ld", who, INFERENCE_MAX_LOGPROB_TOP, (long)k);
        g->logprob_top = (int)k;
    }
    const char** stops = NULL;
    if ((v = opt(aTHX_ o, "stop"))) {
        if (!SvROK(v) || SvTYPE(SvRV(v)) != SVt_PVAV) croak("ROCm::Inference::%s: stop must be an array reference", who);
        AV* av = (AV*)SvRV(v);
        const SSize_t ns = av_len(av) + 1;
        Newx(stops, ns > 0 ? ns : 1, const char*);
        for (SSize_t i = 0; i < ns; ++i) {
            SV** e = av_fetch(av, i, 0);
            stops[i] = e && SvOK(*e) ? SvPVutf8_nolen(*e) : "";
        }
        g->stop_strings = stops;
        g->n_stop_strings = (int)ns;
    }
    return stops;
}

/* A token's log-probabilities for Perl: { token => id, logprob => x, top => [[id, logprob], ...] } */
static SV* logprobs_sv(pTHX_ const inference_logprobs_t* lp) {
    HV* hv = newHV();
    (void)hv_stores(hv, "token", newSViv(lp->token));
    (void)hv_stores(hv, "logprob", newSVnv(lp->logprob));
    AV* top = newAV();
    for (int i = 0; i < lp->n_top; ++i) {
        AV* pair = newAV();
        av_push(pair, newSViv(lp->top_ids[i]));
        av_push(pair, newSVnv(lp->top_logprobs[i]));
        av_push(top, newRV_noinc((SV*)pair));
    }
    (void)hv_stores(hv, "top", newRV_noinc((SV*)top));
    return newRV_noinc((SV*)hv);
}

/* Engine events (inference_set_event_cb): the sub gets (event name, { seq, n0, n1, ms }). On prefill_progress a true
 * return, or a die, cancels the prefill (the engine stops after that step); on the other events it is ignored. One
 * handler per model, kept in g_events until it is replaced or the model is freed. */
static const char* const EVENT_NAMES[] = {"unknown", "prefill_begin", "prefill_progress", "prefill_end",
                                          "checkpoint", "store", "draft", "context_full"};
static HV* g_events = NULL;  /* "%p" of the model => IV of its struct event_ctx */

struct event_ctx {
#ifdef PERL_IMPLICIT_CONTEXT
    PerlInterpreter* perl;
#endif
    SV* code;
};

static int on_event_cb(void* user, const inference_event* ev) {
    struct event_ctx* c = (struct event_ctx*)user;
#ifdef PERL_IMPLICIT_CONTEXT
    dTHXa(c->perl);
#endif
    dSP;
    const int t = ev->type >= 1 && ev->type <= 7 ? ev->type : 0;
    HV* info = newHV();
    (void)hv_stores(info, "seq", newSViv(ev->seq));
    (void)hv_stores(info, "n0", newSViv(ev->n0));
    (void)hv_stores(info, "n1", newSViv(ev->n1));
    (void)hv_stores(info, "ms", newSVnv(ev->ms));
    ENTER;
    SAVETMPS;
    PUSHMARK(SP);
    XPUSHs(sv_2mortal(newSVpv(EVENT_NAMES[t], 0)));
    XPUSHs(sv_2mortal(newRV_noinc((SV*)info)));
    PUTBACK;
    /* the sub's true return, or its death, cancels the work the engine is doing (PREFILL_PROGRESS); the others ignore it */
    int stop = 0;
    const int count = call_sv(c->code, G_SCALAR | G_EVAL);
    SPAGAIN;
    if (SvTRUE(ERRSV)) {
        stop = 1;
        Perl_warn(aTHX_ "ROCm::Inference: event handler died, the work is cancelled: %s", SvPV_nolen(ERRSV));
    } else if (count > 0) {
        stop = SvTRUE(POPs) ? 1 : 0;
    }
    PUTBACK;
    FREETMPS;
    LEAVE;
    return stop;
}

/* Drops a model's event handler (before the model is freed) */
static void drop_event_handler(pTHX_ inference_model_t* m) {
    char key[32];
    if (!g_events) return;
    snprintf(key, sizeof key, "%p", (void*)m);
    SV** old = hv_fetch(g_events, key, (I32)strlen(key), 0);
    if (!old) return;
    struct event_ctx* c = INT2PTR(struct event_ctx*, SvIV(*old));
    inference_set_event_cb(m, NULL, NULL);
    SvREFCNT_dec(c->code);
    Safefree(c);
    hv_delete(g_events, key, (I32)strlen(key), G_DISCARD);
}

/* ---------------------------------------------------------------- JSON (for the converter: config / tokenizer files)
   A strict RFC 8259 decoder to Perl data: objects -> hash refs, arrays -> array refs, strings -> UTF-8 strings,
   integers -> IV (NV past 64 bits), other numbers -> NV, true / false -> copies of PL_sv_yes / PL_sv_no (booleans to
   builtin::is_bool), null -> undef. JSON::PP takes minutes on a 20 MB tokenizer.json. */
typedef struct { const char* p; const char* end; const char* err; } jsn_t;

static void jsn_ws(jsn_t* j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) ++j->p;
}

static int jsn_hex4(jsn_t* j, unsigned* out) {
    unsigned v = 0;
    if (j->end - j->p < 4) return 0;
    for (int i = 0; i < 4; ++i) {
        const char c = *j->p++;
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return 0;
    }
    *out = v;
    return 1;
}

static SV* jsn_string(pTHX_ jsn_t* j) {
    ++j->p; /* the opening quote */
    const char* q = j->p;
    while (q < j->end && *q != '"' && *q != '\\') ++q;
    SV* sv = newSVpvn(j->p, (STRLEN)(q - j->p));
    j->p = q;
    while (j->p < j->end && *j->p != '"') {
        if (*j->p != '\\') {
            const char* r = j->p;
            while (r < j->end && *r != '"' && *r != '\\') ++r;
            sv_catpvn(sv, j->p, (STRLEN)(r - j->p));
            j->p = r;
            continue;
        }
        if (++j->p >= j->end) break;
        char c = *j->p++, buf[4];
        switch (c) {
        case '"': case '\\': case '/': sv_catpvn(sv, &c, 1); break;
        case 'b': sv_catpvn(sv, "\b", 1); break;
        case 'f': sv_catpvn(sv, "\f", 1); break;
        case 'n': sv_catpvn(sv, "\n", 1); break;
        case 'r': sv_catpvn(sv, "\r", 1); break;
        case 't': sv_catpvn(sv, "\t", 1); break;
        case 'u': {
            unsigned u, lo;
            if (!jsn_hex4(j, &u)) { j->err = "bad \\u escape"; SvREFCNT_dec(sv); return NULL; }
            if (u >= 0xD800 && u < 0xDC00 && j->end - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u') {
                const char* save = j->p;
                j->p += 2;
                if (jsn_hex4(j, &lo) && lo >= 0xDC00 && lo < 0xE000) u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                else j->p = save;
            }
            int n;
            if (u < 0x80) { buf[0] = (char)u; n = 1; }
            else if (u < 0x800) { buf[0] = (char)(0xC0 | (u >> 6)); buf[1] = (char)(0x80 | (u & 63)); n = 2; }
            else if (u < 0x10000) {
                buf[0] = (char)(0xE0 | (u >> 12)); buf[1] = (char)(0x80 | ((u >> 6) & 63));
                buf[2] = (char)(0x80 | (u & 63)); n = 3;
            } else {
                buf[0] = (char)(0xF0 | (u >> 18)); buf[1] = (char)(0x80 | ((u >> 12) & 63));
                buf[2] = (char)(0x80 | ((u >> 6) & 63)); buf[3] = (char)(0x80 | (u & 63)); n = 4;
            }
            sv_catpvn(sv, buf, (STRLEN)n);
            break;
        }
        default: j->err = "bad escape"; SvREFCNT_dec(sv); return NULL;
        }
    }
    if (j->p >= j->end) { j->err = "unterminated string"; SvREFCNT_dec(sv); return NULL; }
    ++j->p; /* the closing quote */
    SvUTF8_on(sv);
    return sv;
}

static SV* jsn_value(pTHX_ jsn_t* j, int depth) {
    jsn_ws(j);
    if (j->p >= j->end) { j->err = "unexpected end"; return NULL; }
    if (depth > 512) { j->err = "nested too deeply"; return NULL; }
    const char c = *j->p;
    if (c == '"') return jsn_string(aTHX_ j);
    if (c == '{') {
        HV* hv = newHV();
        ++j->p;
        jsn_ws(j);
        if (j->p < j->end && *j->p == '}') { ++j->p; return newRV_noinc((SV*)hv); }
        for (;;) {
            jsn_ws(j);
            if (j->p >= j->end || *j->p != '"') { j->err = "expected a key"; break; }
            SV* k = jsn_string(aTHX_ j);
            if (!k) break;
            jsn_ws(j);
            if (j->p >= j->end || *j->p != ':') { j->err = "expected ':'"; SvREFCNT_dec(k); break; }
            ++j->p;
            SV* v = jsn_value(aTHX_ j, depth + 1);
            if (!v) { SvREFCNT_dec(k); break; }
            (void)hv_store_ent(hv, k, v, 0);
            SvREFCNT_dec(k);
            jsn_ws(j);
            if (j->p < j->end && *j->p == ',') { ++j->p; continue; }
            if (j->p < j->end && *j->p == '}') { ++j->p; return newRV_noinc((SV*)hv); }
            j->err = "expected ',' or '}'";
            break;
        }
        SvREFCNT_dec((SV*)hv);
        return NULL;
    }
    if (c == '[') {
        AV* av = newAV();
        ++j->p;
        jsn_ws(j);
        if (j->p < j->end && *j->p == ']') { ++j->p; return newRV_noinc((SV*)av); }
        for (;;) {
            SV* v = jsn_value(aTHX_ j, depth + 1);
            if (!v) break;
            av_push(av, v);
            jsn_ws(j);
            if (j->p < j->end && *j->p == ',') { ++j->p; continue; }
            if (j->p < j->end && *j->p == ']') { ++j->p; return newRV_noinc((SV*)av); }
            j->err = "expected ',' or ']'";
            break;
        }
        SvREFCNT_dec((SV*)av);
        return NULL;
    }
    if (j->end - j->p >= 4 && !memcmp(j->p, "true", 4)) { j->p += 4; return newSVsv(&PL_sv_yes); }
    if (j->end - j->p >= 5 && !memcmp(j->p, "false", 5)) { j->p += 5; return newSVsv(&PL_sv_no); }
    if (j->end - j->p >= 4 && !memcmp(j->p, "null", 4)) { j->p += 4; return newSV(0); }
    if (c == '-' || (c >= '0' && c <= '9')) {
        const char* s = j->p;
        int is_int = 1;
        if (*j->p == '-') ++j->p;
        while (j->p < j->end && *j->p >= '0' && *j->p <= '9') ++j->p;
        if (j->p < j->end && *j->p == '.') { is_int = 0; ++j->p; while (j->p < j->end && *j->p >= '0' && *j->p <= '9') ++j->p; }
        if (j->p < j->end && (*j->p == 'e' || *j->p == 'E')) {
            is_int = 0;
            ++j->p;
            if (j->p < j->end && (*j->p == '+' || *j->p == '-')) ++j->p;
            while (j->p < j->end && *j->p >= '0' && *j->p <= '9') ++j->p;
        }
        char tmp[64];
        const size_t n = (size_t)(j->p - s);
        if (n == 0 || n >= sizeof tmp) { j->err = "bad number"; return NULL; }
        memcpy(tmp, s, n);
        tmp[n] = 0;
        if (is_int && n < 19) return newSViv((IV)strtoll(tmp, NULL, 10));
        return newSVnv(strtod(tmp, NULL));
    }
    j->err = "unexpected character";
    return NULL;
}

/* an optional argument: given or undef. Its magic is fetched first: substr(...), $1 or a tied value as the argument is
 * undefined to SvOK until then (the pictures' M-RoPE positions were dropped that way, 2026-12-25 to 2026-12-31) */
#define SV_GIVEN(sv) (SvGETMAGIC(sv), SvOK(sv))

MODULE = ROCm::Inference    PACKAGE = ROCm::Inference

PROTOTYPES: DISABLE

SV*
load_model(path, opts = NULL)
    const char* path
    SV* opts
  CODE:
    /* opts: { stage => '/dev/shm' } (inference_load_opts) */
    inference_load_opts lo = {0};
    if (opts && SvOK(opts)) {
        if (!SvROK(opts) || SvTYPE(SvRV(opts)) != SVt_PVHV) croak("load_model: options must be a hash reference");
        SV** sv = hv_fetchs((HV*)SvRV(opts), "stage", 0);
        if (sv && SvOK(*sv)) lo.stage_dir = SvPV_nolen(*sv);
    }
    inference_model_t* m = inference_load_model_ex(path, &lo);
    if (!m) croak_last(aTHX_ "load_model", INFERENCE_ERR_MODEL_LOAD);
    RETVAL = sv_setref_pv(newSV(0), HANDLE_CLASS, (void*)m);
  OUTPUT:
    RETVAL

SV*
load_begin(path, opts = NULL)
    const char* path
    SV* opts
  CODE:
    /* a load in steps (inference_load_begin): a ROCm::Inference::Load; opts as load_model's */
    inference_load_opts lo = {0};
    if (opts && SvOK(opts)) {
        if (!SvROK(opts) || SvTYPE(SvRV(opts)) != SVt_PVHV) croak("load_begin: options must be a hash reference");
        SV** sv = hv_fetchs((HV*)SvRV(opts), "stage", 0);
        if (sv && SvOK(*sv)) lo.stage_dir = SvPV_nolen(*sv);
    }
    inference_load_t* l = inference_load_begin(path, &lo);
    if (!l) croak_last(aTHX_ "load_begin", INFERENCE_ERR_MODEL_LOAD);
    RETVAL = sv_setref_pv(newSV(0), LOAD_CLASS, (void*)l);
  OUTPUT:
    RETVAL

SV*
prefetch_begin(path)
    const char* path
  CODE:
    /* another file read in, in steps (inference_prefetch_begin): a ROCm::Inference::Load without a model */
    inference_load_t* l = inference_prefetch_begin(path);
    if (!l) croak_last(aTHX_ "prefetch_begin", INFERENCE_ERR_MODEL_LOAD);
    RETVAL = sv_setref_pv(newSV(0), LOAD_CLASS, (void*)l);
  OUTPUT:
    RETVAL

SV*
_model_info_raw(path)
    const char* path
  CODE:
    /* What a GGUF is, from its header (inference_model_info): nothing loaded. The Perl model_info (Inference.pm)
       rounds the sampling floats and is the name callers use */
    inference_model_info_t mi;
    if (inference_model_info(path, &mi) != 0) croak_last(aTHX_ "model_info", INFERENCE_ERR_MODEL_LOAD);
    static const char* const kinds[] = {"unsupported", "chat", "embedding", "draft"};
    HV* hv = newHV();
    (void)hv_stores(hv, "kind", newSVpv(kinds[mi.kind + 1], 0));
    (void)hv_stores(hv, "arch", newSVpv(mi.arch, 0));
    if (mi.kind == INFERENCE_MODEL_UNSUPPORTED) (void)hv_stores(hv, "why", newSVpv(mi.why, 0));
    (void)hv_stores(hv, "n_ctx_train", newSViv((IV)mi.n_ctx_train));
    (void)hv_stores(hv, "files", newSViv(mi.n_files));
    (void)hv_stores(hv, "bytes", newSVuv((UV)mi.bytes));
    (void)hv_stores(hv, "kv_bytes_per_token", newSVuv((UV)mi.kv_bytes_per_token));
    if (mi.has_temp || mi.has_top_k || mi.has_top_p || mi.has_min_p) {
        /* general.sampling.*: only the keys the file has */
        HV* sh = newHV();
        if (mi.has_temp) (void)hv_stores(sh, "temperature", newSVnv((NV)mi.temp));
        if (mi.has_top_k) (void)hv_stores(sh, "top_k", newSViv((IV)mi.top_k));
        if (mi.has_top_p) (void)hv_stores(sh, "top_p", newSVnv((NV)mi.top_p));
        if (mi.has_min_p) (void)hv_stores(sh, "min_p", newSVnv((NV)mi.min_p));
        (void)hv_stores(hv, "sampling", newRV_noinc((SV*)sh));
    }
    RETVAL = newRV_noinc((SV*)hv);
  OUTPUT:
    RETVAL

SV*
quantize(dst_type, src_type, src, nrows, ncols, n_threads = 0, imatrix = &PL_sv_undef)
    int dst_type
    int src_type
    SV* src
    IV nrows
    IV ncols
    int n_threads
    SV* imatrix
  CODE:
    /* nrows x ncols values of src_type (a byte string) re-encoded as dst_type: a byte string (inference_quantize). imatrix:
       undef, or a byte string of ncols F32 weights (the IQ types' search weights) */
    const size_t srs = inference_quant_row_size(src_type, ncols), drs = inference_quant_row_size(dst_type, ncols);
    if (!srs || !drs) croak("quantize: type %d or %d cannot hold rows of %ld values", src_type, dst_type, (long)ncols);
    STRLEN len;
    const char* p = SvPVbyte(src, len);
    if (nrows < 0 || len < srs * (size_t)nrows)
        croak("quantize: %lu bytes of input, %lu needed", (unsigned long)len, (unsigned long)(srs * (size_t)nrows));
    const float* im = NULL;
    if (SvOK(imatrix)) {
        STRLEN ilen;
        const char* ip = SvPVbyte(imatrix, ilen);
        if (ilen != 4 * (size_t)ncols)
            croak("quantize: an importance matrix of %lu bytes for %ld columns (%lu wanted)", (unsigned long)ilen, (long)ncols,
                  (unsigned long)(4 * (size_t)ncols));
        im = (const float*)ip;
    }
    RETVAL = newSV(drs * (size_t)nrows + 1);
    SvPOK_only(RETVAL);
    if (inference_quantize_im(dst_type, SvPVX(RETVAL), src_type, p, nrows, ncols, im, n_threads) != 0) {
        SvREFCNT_dec(RETVAL);
        croak_last(aTHX_ "quantize", INFERENCE_ERR_INVALID_ARG);
    }
    SvCUR_set(RETVAL, drs * (size_t)nrows);
  OUTPUT:
    RETVAL

SV*
quantize_fp8_blocks(dst_type, src, scale, nrows, ncols, block_rows, block_cols, scale_cols, n_threads = 0)
    int dst_type
    SV* src
    SV* scale
    IV nrows
    IV ncols
    int block_rows
    int block_cols
    IV scale_cols
    int n_threads
  CODE:
    /* FP8 e4m3fn rows (a byte string) with float32 block scales (a byte string, scale_cols a row) re-encoded as
       dst_type (inference_quantize_fp8_blocks) */
    const size_t drs = inference_quant_row_size(dst_type, ncols);
    if (!drs) croak("quantize_fp8_blocks: type %d cannot hold rows of %ld values", dst_type, (long)ncols);
    STRLEN len, slen;
    const char* p = SvPVbyte(src, len);
    const char* sp = SvPVbyte(scale, slen);
    const size_t srows = block_rows > 0 ? (size_t)((nrows + block_rows - 1) / block_rows) : 0;
    if (nrows < 0 || len < (size_t)ncols * (size_t)nrows || slen < 4 * srows * (size_t)scale_cols)
        croak("quantize_fp8_blocks: %lu bytes of rows and %lu of scales for %ld rows of %ld", (unsigned long)len,
              (unsigned long)slen, (long)nrows, (long)ncols);
    RETVAL = newSV(drs * (size_t)nrows + 1);
    SvPOK_only(RETVAL);
    if (inference_quantize_fp8_blocks(dst_type, SvPVX(RETVAL), p, (const float*)sp, nrows, ncols, block_rows,
                                      block_cols, scale_cols, n_threads) != 0) {
        SvREFCNT_dec(RETVAL);
        croak_last(aTHX_ "quantize_fp8_blocks", INFERENCE_ERR_INVALID_ARG);
    }
    SvCUR_set(RETVAL, drs * (size_t)nrows);
  OUTPUT:
    RETVAL

SV*
json_decode(text)
    SV* text
  CODE:
    /* JSON (UTF-8 bytes) to Perl data, for the converter's config and tokenizer files */
    STRLEN len;
    const char* p = SvPVbyte(text, len);
    jsn_t j = {p, p + len, NULL};
    RETVAL = jsn_value(aTHX_ &j, 0);
    if (RETVAL) {
        jsn_ws(&j);
        if (j.p != j.end) { SvREFCNT_dec(RETVAL); RETVAL = NULL; j.err = "trailing characters"; }
    }
    if (!RETVAL) croak("json_decode: %s at byte %ld", j.err ? j.err : "?", (long)(j.p - p));
  OUTPUT:
    RETVAL

SV*
exp_neg_f32(src)
    SV* src
  CODE:
    /* -expf(x) for each float32 of a byte string (the converter's ssm_a = -exp(A_log), in float32 as torch) */
    STRLEN len;
    const char* p = SvPVbyte(src, len);
    const size_t n = len / 4;
    RETVAL = newSV(len + 1);
    SvPOK_only(RETVAL);
    float* o = (float*)SvPVX(RETVAL);
    for (size_t i = 0; i < n; ++i) {
        float x;
        memcpy(&x, p + 4 * i, 4);
        o[i] = -expf(x);
    }
    SvCUR_set(RETVAL, n * 4);
  OUTPUT:
    RETVAL

int
drop_cache(fd, offset, len, sync = 0)
    int fd
    IV offset
    IV len
    int sync
  CODE:
    /* The page cache's copy of [offset, offset + len) of an open file dropped (written back first with sync): a
       converter streaming hundreds of GB leaves the cache to the models being served. Pages other processes map
       stay. Returns posix_fadvise's result. */
    if (sync) (void)fdatasync(fd);
    RETVAL = posix_fadvise(fd, (off_t)offset, (off_t)len, POSIX_FADV_DONTNEED);
  OUTPUT:
    RETVAL

SV*
repack_mxfp4(packed, scale, rows, cols)
    SV* packed
    SV* scale
    IV rows
    IV cols
  CODE:
    /* FP4 weights as DeepSeek / compressed-tensors store them (rows x cols/2 bytes: value 2i in the low nibble, 2i+1
       in the high; an E8M0 scale byte per 32 values) as ggml's MXFP4 blocks (a scale byte, then 16 bytes: value j
       low, j+16 high). Bits are moved, not changed: both index ggml's kvalues_mxfp4. */
    STRLEN lp, ls;
    const unsigned char* p = (const unsigned char*)SvPVbyte(packed, lp);
    const unsigned char* sc = (const unsigned char*)SvPVbyte(scale, ls);
    if (cols % 32 || rows < 0 || lp < (STRLEN)(rows * cols / 2) || ls < (STRLEN)(rows * cols / 32))
        croak("repack_mxfp4: %lu packed and %lu scale bytes for %ld x %ld", (unsigned long)lp, (unsigned long)ls,
              (long)rows, (long)cols);
    const IV nb = cols / 32;
    RETVAL = newSV((STRLEN)(rows * nb * 17) + 1);
    SvPOK_only(RETVAL);
    unsigned char* o = (unsigned char*)SvPVX(RETVAL);
    for (IV r = 0; r < rows; ++r) {
        for (IV b = 0; b < nb; ++b) {
            const unsigned char* src = p + r * (cols / 2) + b * 16;
            unsigned char v[32];
            for (int i = 0; i < 16; ++i) { v[2 * i] = src[i] & 15; v[2 * i + 1] = src[i] >> 4; }
            *o++ = sc[r * nb + b];
            for (int j = 0; j < 16; ++j) *o++ = (unsigned char)(v[j] | (v[j + 16] << 4));
        }
    }
    SvCUR_set(RETVAL, (STRLEN)(rows * nb * 17));
  OUTPUT:
    RETVAL

UV
quant_row_size(type, ncols)
    int type
    IV ncols
  CODE:
    RETVAL = inference_quant_row_size(type, ncols);
  OUTPUT:
    RETVAL

int
quant_can_encode(type)
    int type
  CODE:
    RETVAL = inference_quant_can_encode(type);
  OUTPUT:
    RETVAL

const char*
stage_info(h)
    SV* h
  CODE:
    RETVAL = inference_stage_info(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

void
free_model(h)
    SV* h
  CODE:
    inference_model_t* m = handle_ptr(aTHX_ h, 1);
    if (m) {
        drop_event_handler(aTHX_ m);
        inference_free_model(m);  /* also frees the KV cache */
        sv_setiv(SvRV(h), 0);
    }

void
set_event_handler(h, cb = NULL)
    SV* h
    SV* cb
  CODE:
    /* The engine's events go to cb as (name, { seq, n0, n1, ms }); cb undef removes the handler */
    inference_model_t* m = handle_ptr(aTHX_ h, 0);
    if (!g_events) g_events = newHV();
    drop_event_handler(aTHX_ m);
    if (cb && SvOK(cb)) {
        if (!SvROK(cb) || SvTYPE(SvRV(cb)) != SVt_PVCV) croak("set_event_handler: a code reference (or undef)");
        struct event_ctx* c;
        Newxz(c, 1, struct event_ctx);
#ifdef PERL_IMPLICIT_CONTEXT
        c->perl = aTHX;
#endif
        c->code = newSVsv(cb);
        char key[32];
        snprintf(key, sizeof key, "%p", (void*)m);
        (void)hv_store(g_events, key, (I32)strlen(key), newSViv(PTR2IV(c)), 0);
        inference_set_event_cb(m, on_event_cb, c);
    }

void
kv_cache_init(h, n_ctx)
    SV* h
    int n_ctx
  CODE:
    const int rc = inference_kv_cache_init(handle_ptr(aTHX_ h, 0), n_ctx);
    if (rc != 0) croak_last(aTHX_ "kv_cache_init", rc);

int
set_lm_head_q8(h, enable)
    SV* h
    int enable
  CODE:
    RETVAL = inference_set_lm_head_q8(handle_ptr(aTHX_ h, 0), enable);
    if (RETVAL < 0) croak_last(aTHX_ "set_lm_head_q8", RETVAL);
  OUTPUT:
    RETVAL

int
set_draft_model(h, path)
    SV* h
    SV* path
  CODE:
    RETVAL = inference_set_draft_model(handle_ptr(aTHX_ h, 0), SV_GIVEN(path) ? SvPV_nolen(path) : NULL);
    if (RETVAL < 0) croak_last(aTHX_ "set_draft_model", RETVAL);
  OUTPUT:
    RETVAL

int
set_prefill_batch(h, n)
    SV* h
    int n
  CODE:
    RETVAL = inference_set_prefill_batch(handle_ptr(aTHX_ h, 0), n);
    if (RETVAL < 0) croak_last(aTHX_ "set_prefill_batch", RETVAL);
  OUTPUT:
    RETVAL

int
set_swa_ring(h, n)
    SV* h
    int n
  CODE:
    RETVAL = inference_set_swa_ring(handle_ptr(aTHX_ h, 0), n);
    if (RETVAL < 0) croak_last(aTHX_ "set_swa_ring", RETVAL);
  OUTPUT:
    RETVAL

int
set_kv_type(h, type)
    SV* h
    const char* type
  CODE:
    /* 'f16' or 'q8_0' */
    int t = !strcmp(type, "f16") ? INFERENCE_KV_F16 : !strcmp(type, "q8_0") ? INFERENCE_KV_Q8_0
          : !strcmp(type, "q4_0") ? INFERENCE_KV_Q4_0 : -1;
    if (t < 0) croak("set_kv_type: 'f16', 'q8_0' or 'q4_0', not '%s'", type);
    RETVAL = inference_set_kv_type(handle_ptr(aTHX_ h, 0), t);
    if (RETVAL < 0) croak_last(aTHX_ "set_kv_type", RETVAL);
  OUTPUT:
    RETVAL

int
swa_ring(h)
    SV* h
  CODE:
    RETVAL = inference_swa_ring(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

int
set_draft_tokens(h, n)
    SV* h
    int n
  CODE:
    RETVAL = inference_set_draft_tokens(handle_ptr(aTHX_ h, 0), n);
    if (RETVAL < 0) croak_last(aTHX_ "set_draft_tokens", RETVAL);
  OUTPUT:
    RETVAL

SV*
tokenize(h, text)
    SV* h
    SV* text
  CODE:
    STRLEN len;
    const char* s = SvPVutf8(text, len);
    int n = 0;
    int32_t* ids = inference_tokenize(handle_ptr(aTHX_ h, 0), s, &n);
    if (!ids && len > 0) croak_last(aTHX_ "tokenize", -1);
    AV* av = newAV();
    av_extend(av, n);
    for (int i = 0; i < n; ++i) av_push(av, newSViv(ids[i]));
    if (ids) inference_free_tokens(ids, n);
    RETVAL = newRV_noinc((SV*)av);
  OUTPUT:
    RETVAL

SV*
detokenize(h, ids_ref)
    SV* h
    SV* ids_ref
  CODE:
    inference_model_t* m = handle_ptr(aTHX_ h, 0);
    int n = 0;
    int32_t* ids = ids_from_av(aTHX_ ids_ref, &n);
    const int len = inference_detokenize(m, ids, n, NULL, 0);
    if (len < 0) { Safefree(ids); croak_last(aTHX_ "detokenize", len); }
    char* buf;
    Newx(buf, len + 1, char);
    inference_detokenize(m, ids, n, buf, len + 1);
    RETVAL = text_sv(aTHX_ buf, (STRLEN)len);
    Safefree(buf);
    Safefree(ids);
  OUTPUT:
    RETVAL

SV*
chat_template(h, name = NULL)
    SV* h
    const char* name
  CODE:
    const char* t = inference_chat_template(handle_ptr(aTHX_ h, 0), name);
    RETVAL = t ? text_sv(aTHX_ t, strlen(t)) : &PL_sv_undef;
  OUTPUT:
    RETVAL

int
bos_id(h)
    SV* h
  CODE:
    RETVAL = inference_bos_id(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

int
eos_id(h)
    SV* h
  CODE:
    RETVAL = inference_eos_id(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

int
token_is_eog(h, token)
    SV* h
    int token
  CODE:
    RETVAL = inference_token_is_eog(handle_ptr(aTHX_ h, 0), token);
  OUTPUT:
    RETVAL

int
vocab_size(h)
    SV* h
  CODE:
    RETVAL = inference_vocab_size(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

int
hidden_size(h)
    SV* h
  CODE:
    RETVAL = inference_hidden_size(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

int
embedding_dim(h)
    SV* h
  CODE:
    RETVAL = inference_embedding_dim(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

SV*
embed(h, ids_ref, normalize = 1)
    SV* h
    SV* ids_ref
    int normalize
  CODE:
    /* the embedding of one input's token ids, as an array ref of floats */
    inference_model_t* m = handle_ptr(aTHX_ h, 0);
    const int d = inference_embedding_dim(m);
    if (d <= 0) croak("ROCm::Inference::embed: not an embedding model");
    int n = 0;
    int32_t* ids = ids_from_av(aTHX_ ids_ref, &n);
    float* out;
    Newx(out, d, float);
    const int rc = inference_embed(m, ids, n, out, normalize);
    Safefree(ids);
    if (rc != 0) { Safefree(out); croak_last(aTHX_ "embed", rc); }
    AV* av = newAV();
    av_extend(av, d - 1);
    for (int i = 0; i < d; ++i) av_push(av, newSVnv(out[i]));
    Safefree(out);
    RETVAL = newRV_noinc((SV*)av);
  OUTPUT:
    RETVAL

int
n_ctx(h)
    SV* h
  CODE:
    RETVAL = inference_n_ctx(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

int
n_past(h)
    SV* h
  CODE:
    RETVAL = inference_n_past(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

void
reset(h)
    SV* h
  CODE:
    inference_reset(handle_ptr(aTHX_ h, 0));

void
prefill(h, ids_ref)
    SV* h
    SV* ids_ref
  CODE:
    int n = 0;
    int32_t* ids = ids_from_av(aTHX_ ids_ref, &n);
    const int rc = inference_prefill(handle_ptr(aTHX_ h, 0), ids, n);
    Safefree(ids);
    if (rc != 0) croak_last(aTHX_ "prefill", rc);

int
decode_token(h, token)
    SV* h
    int token
  CODE:
    const int rc = inference_decode_token(handle_ptr(aTHX_ h, 0), token, &RETVAL);
    if (rc != 0) croak_last(aTHX_ "decode_token", rc);
  OUTPUT:
    RETVAL

SV*
get_logits(h)
    SV* h
  CODE:
    /* The last token's logits as packed native floats: unpack("f*", $logits) */
    inference_model_t* m = handle_ptr(aTHX_ h, 0);
    const int v = inference_vocab_size(m);
    int* ids;
    Newx(ids, v, int);
    RETVAL = newSV((STRLEN)v * sizeof(float) + 1);
    SvPOK_only(RETVAL);
    const int rc = inference_get_logits(m, ids, (float*)SvPVX(RETVAL));
    Safefree(ids);
    if (rc != 0) { SvREFCNT_dec(RETVAL); croak_last(aTHX_ "get_logits", rc); }
    SvCUR_set(RETVAL, (STRLEN)v * sizeof(float));
  OUTPUT:
    RETVAL

void
generate(h, prompt_ref, opts_ref = NULL)
    SV* h
    SV* prompt_ref
    SV* opts_ref
  PPCODE:
    /* Returns (\@token_ids, $stop_reason). Options (all optional): max_new_tokens, temperature, top_k, top_p,
     * min_p, repeat_penalty, presence_penalty, repeat_last_n, seed, stop => [strings], ignore_eog, reuse_prefix, checkpoint_tail,
     * on_token => sub { my ($token, $text) = @_; return $stop } */
    inference_model_t* m = handle_ptr(aTHX_ h, 0);
    HV* o = NULL;
    if (opts_ref && SvOK(opts_ref)) {
        if (!SvROK(opts_ref) || SvTYPE(SvRV(opts_ref)) != SVt_PVHV) croak("ROCm::Inference::generate: options must be a hash reference");
        o = (HV*)SvRV(opts_ref);
    }
    inference_gen_options g;
    const char** stops = gen_options(aTHX_ o, &g, "generate");
    SV* v;
    struct cb_ctx cb;
#ifdef PERL_IMPLICIT_CONTEXT
    cb.perl = aTHX;
#endif
    cb.code = NULL;
    cb.error = NULL;
    if ((v = opt(aTHX_ o, "on_token"))) {
        if (!SvROK(v) || SvTYPE(SvRV(v)) != SVt_PVCV) croak("ROCm::Inference::generate: on_token must be a code reference");
        cb.code = v;
        g.on_token = on_token_cb;
        g.user = &cb;
    }
    int n = 0;
    int32_t* prompt = ids_from_av(aTHX_ prompt_ref, &n);
    const int cap = g.max_new_tokens > 0 ? g.max_new_tokens : 1;
    int32_t* out;
    Newx(out, cap, int32_t);
    int n_out = 0;
    inference_stop_reason reason = INFERENCE_STOP_NONE;
    const int rc = inference_generate_stream(m, prompt, n, &g, out, cap, &n_out, &reason);
    Safefree(prompt);
    Safefree(stops);
    if (cb.error) {
        Safefree(out);
        croak_sv(sv_2mortal(cb.error));
    }
    if (rc != 0) {
        Safefree(out);
        croak_last(aTHX_ "generate", rc);
    }
    AV* av = newAV();
    for (int i = 0; i < n_out && i < cap; ++i) av_push(av, newSViv(out[i]));
    Safefree(out);
    EXTEND(SP, 2);
    PUSHs(sv_2mortal(newRV_noinc((SV*)av)));
    PUSHs(sv_2mortal(newSViv((IV)reason)));

int
seq_new(h)
    SV* h
  CODE:
    RETVAL = inference_seq_new(handle_ptr(aTHX_ h, 0));
    if (RETVAL < 0) croak_last(aTHX_ "seq_new", INFERENCE_ERR_OUT_OF_MEMORY);
  OUTPUT:
    RETVAL

void
seq_select(h, seq)
    SV* h
    int seq
  CODE:
    const int rc = inference_seq_select(handle_ptr(aTHX_ h, 0), seq);
    if (rc != 0) croak_last(aTHX_ "seq_select", rc);

int
seq_current(h)
    SV* h
  CODE:
    RETVAL = inference_seq_current(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

void
seq_free(h, seq)
    SV* h
    int seq
  CODE:
    const int rc = inference_seq_free(handle_ptr(aTHX_ h, 0), seq);
    if (rc != 0) croak_last(aTHX_ "seq_free", rc);

UV
_stream_begin(h, prompt_ref, opts_ref = NULL)
    SV* h
    SV* prompt_ref
    SV* opts_ref
  CODE:
    /* the C stream as a number; ROCm::Inference::Stream (Inference.pm) wraps it */
    inference_model_t* m = handle_ptr(aTHX_ h, 0);
    HV* o = NULL;
    if (opts_ref && SvOK(opts_ref)) {
        if (!SvROK(opts_ref) || SvTYPE(SvRV(opts_ref)) != SVt_PVHV) croak("ROCm::Inference::stream_begin: options must be a hash reference");
        o = (HV*)SvRV(opts_ref);
    }
    if (opt(aTHX_ o, "on_token")) croak("ROCm::Inference::stream_begin: no on_token (step returns each token)");
    inference_gen_options g;
    const char** stops = gen_options(aTHX_ o, &g, "stream_begin");
    int n = 0;
    int32_t* prompt = ids_from_av(aTHX_ prompt_ref, &n);
    inference_stream_t* st = inference_stream_begin(m, prompt, n, &g);
    Safefree(prompt);
    Safefree(stops);
    if (!st) croak_last(aTHX_ "stream_begin", INFERENCE_ERR_INVALID_ARG);
    RETVAL = PTR2UV(st);
  OUTPUT:
    RETVAL

void
_stream_step(p)
    UV p
  PPCODE:
    /* (status 1 going / 0 done, token or -1, text, stop reason) */
    int32_t tok = -1;
    const char* text = "";
    int len = 0;
    inference_stop_reason reason = INFERENCE_STOP_NONE;
    const int rc = inference_stream_step(INT2PTR(inference_stream_t*, p), &tok, &text, &len, &reason);
    if (rc < 0) croak_last(aTHX_ "Stream::step", rc);
    SV* t = newSVpvn(text, (STRLEN)len);
    SvUTF8_on(t);  /* whole UTF-8 characters only (the stream holds a split one back) */
    EXTEND(SP, 4);
    PUSHs(sv_2mortal(newSViv(rc)));
    PUSHs(sv_2mortal(newSViv(tok)));
    PUSHs(sv_2mortal(t));
    PUSHs(sv_2mortal(newSViv((IV)reason)));

void
_stream_step_batch(ptrs)
    SV* ptrs
  PPCODE:
    /* one step of each stream, one forward pass: per stream [status, token, text, stop reason] */
    if (!SvROK(ptrs) || SvTYPE(SvRV(ptrs)) != SVt_PVAV) croak("ROCm::Inference: expected an array reference of streams");
    AV* av = (AV*)SvRV(ptrs);
    const SSize_t n = av_len(av) + 1;
    if (n <= 0) XSRETURN_EMPTY;
    inference_stream_t** st;
    inference_step_result* r;
    Newx(st, n, inference_stream_t*);
    Newx(r, n, inference_step_result);
    for (SSize_t i = 0; i < n; ++i) {
        SV** e = av_fetch(av, i, 0);
        st[i] = INT2PTR(inference_stream_t*, e ? SvUV(*e) : 0);
    }
    int rc = inference_stream_step_batch(st, (int)n, r);
    for (SSize_t i = 0; rc == 0 && i < n; ++i)
        if (r[i].rc < 0) rc = r[i].rc;
    if (rc < 0) {
        Safefree(st);
        Safefree(r);
        croak_last(aTHX_ "step_streams", rc);
    }
    EXTEND(SP, n);
    for (SSize_t i = 0; i < n; ++i) {
        AV* o = newAV();
        SV* t = newSVpvn(r[i].text, (STRLEN)r[i].text_len);
        SvUTF8_on(t);
        av_push(o, newSViv(r[i].rc));
        av_push(o, newSViv(r[i].token));
        av_push(o, t);
        av_push(o, newSViv((IV)r[i].reason));
        PUSHs(sv_2mortal(newRV_noinc((SV*)o)));
    }
    Safefree(st);
    Safefree(r);

int
_stream_tokens(p)
    UV p
  CODE:
    RETVAL = inference_stream_tokens(INT2PTR(inference_stream_t*, p));
  OUTPUT:
    RETVAL

int
_stream_seq(p)
    UV p
  CODE:
    RETVAL = inference_stream_seq(INT2PTR(inference_stream_t*, p));
  OUTPUT:
    RETVAL

int
_stream_set_prefill_chunk(p, n)
    UV p
    int n
  CODE:
    RETVAL = inference_stream_set_prefill_chunk(INT2PTR(inference_stream_t*, p), n);
  OUTPUT:
    RETVAL

void
_stream_free(p)
    UV p
  CODE:
    inference_stream_free(INT2PTR(inference_stream_t*, p));

SV*
last_logprobs(h)
    SV* h
  CODE:
    /* the record of the last token generate emitted (with logprobs on; call it in on_token), or undef */
    inference_logprobs_t lp;
    RETVAL = inference_last_logprobs(handle_ptr(aTHX_ h, 0), &lp) == 0 ? logprobs_sv(aTHX_ &lp) : newSV(0);
  OUTPUT:
    RETVAL

SV*
_stream_last_logprobs(p)
    UV p
  CODE:
    /* the record of the stream's last token after its step (with logprobs on), or undef */
    inference_logprobs_t lp;
    RETVAL = inference_stream_last_logprobs(INT2PTR(inference_stream_t*, p), &lp) == 0 ? logprobs_sv(aTHX_ &lp) : newSV(0);
  OUTPUT:
    RETVAL

void
last_prompt_stats(h)
    SV* h
  PPCODE:
    /* (tokens reused, tokens prefilled) by the last generate */
    int reused = 0, prefilled = 0;
    inference_last_prompt_stats(handle_ptr(aTHX_ h, 0), &reused, &prefilled);
    EXTEND(SP, 2);
    PUSHs(sv_2mortal(newSViv(reused)));
    PUSHs(sv_2mortal(newSViv(prefilled)));

void
store_open(h, dir, snapshot_every = 4)
    SV* h
    const char* dir
    int snapshot_every
  CODE:
    const int rc = inference_store_open(handle_ptr(aTHX_ h, 0), dir, snapshot_every);
    if (rc != 0) croak_last(aTHX_ "store_open", rc);

void
store_close(h)
    SV* h
  CODE:
    inference_store_close(handle_ptr(aTHX_ h, 0));

void
store_set_lazy(h, lazy)
    SV* h
    int lazy
  CODE:
    const int rc = inference_store_set_lazy(handle_ptr(aTHX_ h, 0), lazy);
    if (rc != 0) croak_last(aTHX_ "store_set_lazy", rc);

SV*
store_stats(h)
    SV* h
  CODE:
    inference_store_stats st;
    if (inference_store_get_stats(handle_ptr(aTHX_ h, 0), &st) != 0) croak("ROCm::Inference::store_stats failed");
    HV* hv = newHV();
    (void)hv_stores(hv, "blocks_published", newSViv((IV)st.blocks_published));
    (void)hv_stores(hv, "blocks_attached", newSViv((IV)st.blocks_attached));
    (void)hv_stores(hv, "snapshots_saved", newSViv((IV)st.snapshots_saved));
    (void)hv_stores(hv, "snapshots_restored", newSViv((IV)st.snapshots_restored));
    (void)hv_stores(hv, "snapshots_dropped", newSViv((IV)st.snapshots_dropped));
    (void)hv_stores(hv, "snapshots_held", newSViv((IV)st.snapshots_held));
    (void)hv_stores(hv, "on_disk", newSViv((IV)st.on_disk));
    (void)hv_stores(hv, "tokens_from_store", newSViv((IV)st.tokens_from_store));
    (void)hv_stores(hv, "block_tokens", newSViv(st.block_tokens));
    (void)hv_stores(hv, "block_bytes", newSViv((IV)st.block_bytes));
    (void)hv_stores(hv, "snapshot_bytes", newSViv((IV)st.snapshot_bytes));
    RETVAL = newRV_noinc((SV*)hv);
  OUTPUT:
    RETVAL

void
store_block_names(h, ids_ref)
    SV* h
    SV* ids_ref
  PPCODE:
    /* The store files (<hash>.kvb) of the token list's full blocks, in order */
    inference_model_t* m = handle_ptr(aTHX_ h, 0);
    int n = 0;
    int32_t* ids = ids_from_av(aTHX_ ids_ref, &n);
    const int len = inference_store_block_names(m, ids, n, NULL, 0);
    if (len < 0) { Safefree(ids); croak("ROCm::Inference::store_block_names: no store open"); }
    char* buf;
    Newx(buf, len + 1, char);
    inference_store_block_names(m, ids, n, buf, len + 1);
    Safefree(ids);
    for (char *p = buf, *e; *p; p = e + 1) {
        e = strchr(p, '\n');
        if (!e) break;
        XPUSHs(sv_2mortal(newSVpvn(p, (STRLEN)(e - p))));
    }
    Safefree(buf);

SV*
last_error()
  CODE:
    const char* e = inference_get_last_error();
    RETVAL = e && e[0] ? newSVpv(e, 0) : &PL_sv_undef;
  OUTPUT:
    RETVAL

int
_constant_stop(which)
    int which
  CODE:
    /* stop reasons, for the constants in Inference.pm */
    switch (which) {
    case 0: RETVAL = INFERENCE_STOP_NONE; break;
    case 1: RETVAL = INFERENCE_STOP_EOG; break;
    case 2: RETVAL = INFERENCE_STOP_MAX_TOKENS; break;
    case 3: RETVAL = INFERENCE_STOP_STRING; break;
    case 4: RETVAL = INFERENCE_STOP_CALLBACK; break;
    default: RETVAL = INFERENCE_STOP_CONTEXT_FULL; break;
    }
  OUTPUT:
    RETVAL


# ---- Images (phase V5): the vision tower, the image processor, the M-RoPE positions, the prompt's overrides

IV
_vision_open(path)
    const char* path
  CODE:
    vision_model_t* vm = vision_open(path);
    if (!vm) croak("ROCm::Inference: vision_open: %s", vision_last_error());
    RETVAL = PTR2IV(vm);
  OUTPUT:
    RETVAL

void
_vision_close(vm)
    IV vm
  CODE:
    vision_close(INT2PTR(vision_model_t*, vm));

void
_vision_info(vm)
    IV vm
  PPCODE:
    /* (n_out, merge, patch, temporal, mean, std) */
    vision_model_t* v = INT2PTR(vision_model_t*, vm);
    float mean = 0.5f, sd = 0.5f;
    vision_image_norm(v, &mean, &sd);
    EXTEND(SP, 6);
    PUSHs(sv_2mortal(newSViv(vision_n_out(v))));
    PUSHs(sv_2mortal(newSViv(vision_merge(v))));
    PUSHs(sv_2mortal(newSViv(vision_patch(v))));
    PUSHs(sv_2mortal(newSViv(vision_temporal(v))));
    PUSHs(sv_2mortal(newSVnv(mean)));
    PUSHs(sv_2mortal(newSVnv(sd)));

SV*
_vision_encode(vm, pixels, h, w)
    IV vm
    SV* pixels
    int h
    int w
  CODE:
    /* pixels: packed floats ([h * w][3 * temporal * patch * patch]); the result: packed floats [(h / m) * (w / m)][n_out] */
    vision_model_t* v = INT2PTR(vision_model_t*, vm);
    STRLEN len;
    const char* px = SvPV(pixels, len);
    const int m = vision_merge(v), p = vision_patch(v), t = vision_temporal(v), n_out = vision_n_out(v);
    if (h <= 0 || w <= 0 || m <= 0 || h % m || w % m) croak("ROCm::Inference: vision_encode: grid %d x %d", h, w);
    const size_t need = (size_t)h * w * 3 * t * p * p * sizeof(float);
    if (len != need) croak("ROCm::Inference: vision_encode: %lu bytes of pixels, expected %lu", (unsigned long)len, (unsigned long)need);
    const size_t rows = (size_t)(h / m) * (w / m);
    SV* out = newSV(rows * n_out * sizeof(float));
    SvPOK_on(out);
    /* the device path: the serving encoder (vision_encode is the host reference, checked against it in tests) */
    if (vision_encode_device(v, (const float*)px, h, w, (float*)SvPVX(out), NULL, NULL) != 0) {
        SvREFCNT_dec(out);
        croak("ROCm::Inference: vision_encode_device: %s", vision_last_error());
    }
    SvCUR_set(out, rows * n_out * sizeof(float));
    RETVAL = out;
  OUTPUT:
    RETVAL

void
_image_pixels(bytes, patch, merge, temporal, mean, sd, min_px, max_px)
    SV* bytes
    int patch
    int merge
    int temporal
    double mean
    double sd
    double min_px
    double max_px
  PPCODE:
    /* an image file's bytes -> (packed float pixel rows, grid_h, grid_w) as the processor gives them */
    STRLEN len;
    const unsigned char* data = (const unsigned char*)SvPV(bytes, len);
    unsigned char* rgb = NULL;
    int w = 0, h = 0, gh = 0, gw = 0;
    if (image_decode_rgb(data, len, &rgb, &w, &h) != 0) croak("ROCm::Inference: cannot decode the image");
    float* rows = NULL;
    const int rc = image_qwen_pixels(rgb, w, h, patch, merge, temporal, (float)mean, (float)sd, (long long)min_px,
                                     (long long)max_px, &rows, &gh, &gw);
    image_free(rgb);
    if (rc != 0) croak("ROCm::Inference: the image (%d x %d) cannot be processed", w, h);
    const size_t n = (size_t)gh * gw * 3 * temporal * patch * patch * sizeof(float);
    SV* out = newSVpvn((const char*)rows, n);
    free(rows);
    EXTEND(SP, 3);
    PUSHs(sv_2mortal(out));
    PUSHs(sv_2mortal(newSViv(gh)));
    PUSHs(sv_2mortal(newSViv(gw)));

# ---- Gemma 4's vision tower (gemma4_vision.h, gemma4_preprocess.h): the tower from its mmproj, the processor on a picture's
# bytes, the device encode. The kind of an mmproj is its general.architecture (gemma4_vision for these)

void
_vision_arch(path)
    const char* path
  PPCODE:
    char arch[64];
    if (vision_mmproj_arch(path, arch, sizeof arch) != 0) croak("ROCm::Inference: vision_arch: cannot read %s", path);
    PUSHs(sv_2mortal(newSVpv(arch, 0)));

IV
_g4v_open(path)
    const char* path
  CODE:
    gemma4_vision_t* m = g4v_open(path);
    if (!m) croak("ROCm::Inference: g4v_open: %s", g4v_last_error());
    RETVAL = PTR2IV(m);
  OUTPUT:
    RETVAL

void
_g4v_close(h)
    IV h
  CODE:
    g4v_close(INT2PTR(gemma4_vision_t*, h));

int
_g4v_text_hidden(h)
    IV h
  CODE:
    RETVAL = g4v_text_hidden(INT2PTR(gemma4_vision_t*, h));
  OUTPUT:
    RETVAL

int
_g4v_max_soft(h)
    IV h
  CODE:
    RETVAL = g4v_max_soft(INT2PTR(gemma4_vision_t*, h));
  OUTPUT:
    RETVAL

void
_g4v_pixels(bytes, max_soft = 280)
    SV* bytes
    int max_soft
  PPCODE:
    /* an image file's bytes and the tower's soft-token budget -> (packed float pixel rows [max][768], packed int32
     * positions [max][2], soft tokens, max) */
    if (max_soft <= 0 || max_soft > 65536) croak("ROCm::Inference: g4v_pixels: max_soft %d out of range", max_soft);
    STRLEN len;
    const unsigned char* data = (const unsigned char*)SvPV(bytes, len);
    unsigned char* rgb = NULL;
    int w = 0, h = 0;
    if (image_decode_rgb(data, len, &rgb, &w, &h) != 0) croak("ROCm::Inference: cannot decode the image");
    const int patch = 16, pool = 3;
    const size_t maxp = (size_t)max_soft * pool * pool;
    const size_t pix = (size_t)3 * patch * patch;
    unsigned char* chw = (unsigned char*)malloc((size_t)3 * w * h);
    float* px = (float*)malloc(maxp * pix * sizeof(float));
    int32_t* pos = (int32_t*)malloc(maxp * 2 * sizeof(int32_t));
    if (!chw || !px || !pos) croak("ROCm::Inference: g4v_pixels: out of memory");
    for (int c = 0; c < 3; c++)
        for (int i = 0; i < w * h; i++) chw[(size_t)c * w * h + i] = rgb[(size_t)i * 3 + c];
    int n_soft = 0;
    const int rc = g4p_preprocess(chw, 3, h, w, patch, pool, max_soft, px, pos, &n_soft);
    free(chw);
    image_free(rgb);
    if (rc != 0) {
        const char* err = g4p_last_error();
        free(px);
        free(pos);
        croak("ROCm::Inference: g4v_pixels: %s", err);
    }
    SV* psv = newSVpvn((const char*)px, maxp * pix * sizeof(float));
    SV* posv = newSVpvn((const char*)pos, maxp * 2 * sizeof(int32_t));
    free(px);
    free(pos);
    EXTEND(SP, 4);
    PUSHs(sv_2mortal(psv));
    PUSHs(sv_2mortal(posv));
    PUSHs(sv_2mortal(newSViv(n_soft)));
    PUSHs(sv_2mortal(newSViv((IV)maxp)));

SV*
_g4v_encode(h, pixels, pos, n_soft)
    IV h
    SV* pixels
    SV* pos
    int n_soft
  CODE:
    /* packed float pixel rows and packed int32 positions as _g4v_pixels gives them; the result: packed floats [n_soft][text hidden] */
    gemma4_vision_t* m = INT2PTR(gemma4_vision_t*, h);
    STRLEN lp, lpos;
    const char* pp = SvPV(pixels, lp);
    const char* ps = SvPV(pos, lpos);
    const int N = (int)(lpos / (2 * sizeof(int32_t)));
    if (N <= 0 || lp != (STRLEN)N * 3 * 16 * 16 * sizeof(float) || lpos != (STRLEN)N * 2 * sizeof(int32_t))
        croak("ROCm::Inference: g4v_encode: %lu pixel bytes and %lu position bytes", (unsigned long)lp, (unsigned long)lpos);
    const int TH = g4v_text_hidden(m);
    SV* out = newSV((size_t)n_soft * TH * sizeof(float) + 1);
    SvPOK_on(out);
    if (g4v_encode_device(m, (const float*)pp, (const int32_t*)ps, N, n_soft, (float*)SvPVX(out), NULL, NULL) != 0) {
        SvREFCNT_dec(out);
        croak("ROCm::Inference: g4v_encode_device: %s", g4v_last_error());
    }
    SvCUR_set(out, (size_t)n_soft * TH * sizeof(float));
    RETVAL = out;
  OUTPUT:
    RETVAL

IV
_g3v_open(path)
    const char* path
  CODE:
    gemma3_vision_t* m = g3v_open(path);
    if (!m) croak("ROCm::Inference: g3v_open: %s", g3v_last_error());
    RETVAL = PTR2IV(m);
  OUTPUT:
    RETVAL

void
_g3v_close(h)
    IV h
  CODE:
    g3v_close(INT2PTR(gemma3_vision_t*, h));

void
_g3v_info(h)
    IV h
  PPCODE:
    /* (text hidden, soft tokens a picture, the picture's side) */
    gemma3_vision_t* m = INT2PTR(gemma3_vision_t*, h);
    EXTEND(SP, 3);
    PUSHs(sv_2mortal(newSViv(g3v_text_hidden(m))));
    PUSHs(sv_2mortal(newSViv(g3v_n_soft(m))));
    PUSHs(sv_2mortal(newSViv(g3v_image_size(m))));

SV*
_g3v_encode(h, bytes)
    IV h
    SV* bytes
  CODE:
    /* an image file's bytes -> the soft tokens, packed floats [n_soft][text hidden] (the processor, then the device tower) */
    gemma3_vision_t* m = INT2PTR(gemma3_vision_t*, h);
    STRLEN len;
    const unsigned char* data = (const unsigned char*)SvPV(bytes, len);
    unsigned char* rgb = NULL;
    int w = 0, hh = 0;
    if (image_decode_rgb(data, len, &rgb, &w, &hh) != 0) croak("ROCm::Inference: cannot decode the image");
    const int S = g3v_image_size(m), NS = g3v_n_soft(m), TH = g3v_text_hidden(m);
    unsigned char* chw = (unsigned char*)malloc((size_t)3 * w * hh);
    float* px = (float*)malloc((size_t)3 * S * S * sizeof(float));
    if (!chw || !px) {
        free(chw);
        free(px);
        image_free(rgb);
        croak("ROCm::Inference: g3v_encode: out of memory");
    }
    for (int c = 0; c < 3; c++)
        for (size_t i = 0; i < (size_t)w * hh; i++) chw[(size_t)c * w * hh + i] = rgb[i * 3 + c];
    image_free(rgb);
    const int rc = g3p_preprocess(chw, 3, hh, w, S, px);
    free(chw);
    if (rc != 0) {
        free(px);
        croak("ROCm::Inference: g3v_encode: %s", g4p_last_error());
    }
    SV* out = newSV((size_t)NS * TH * sizeof(float) + 1);
    SvPOK_on(out);
    if (g3v_encode_device(m, px, (float*)SvPVX(out), NULL, NULL) != 0) {
        free(px);
        SvREFCNT_dec(out);
        croak("ROCm::Inference: g3v_encode_device: %s", g3v_last_error());
    }
    free(px);
    SvCUR_set(out, (size_t)NS * TH * sizeof(float));
    RETVAL = out;
  OUTPUT:
    RETVAL

void
_mrope_positions(ids_ref, hw_ref, merge, image_token)
    SV* ids_ref
    SV* hw_ref
    int merge
    int image_token
  PPCODE:
    /* the prompt's M-RoPE positions: (packed int64 [n][3], the decode delta) */
    if (!SvROK(ids_ref) || SvTYPE(SvRV(ids_ref)) != SVt_PVAV || !SvROK(hw_ref) || SvTYPE(SvRV(hw_ref)) != SVt_PVAV)
        croak("ROCm::Inference: mrope_positions: array references expected");
    AV* ids_av = (AV*)SvRV(ids_ref);
    AV* hw_av = (AV*)SvRV(hw_ref);
    const int n = (int)(av_len(ids_av) + 1), nhw = (int)(av_len(hw_av) + 1);
    if (n <= 0 || nhw % 2) croak("ROCm::Inference: mrope_positions: empty prompt or odd grid list");
    int32_t* ids;
    int32_t* hw;
    int64_t* pos;
    Newx(ids, n, int32_t);
    Newx(hw, nhw ? nhw : 1, int32_t);
    Newx(pos, 3 * (size_t)n, int64_t);
    for (int i = 0; i < n; ++i) { SV** e = av_fetch(ids_av, i, 0); ids[i] = e ? (int32_t)SvIV(*e) : 0; }
    for (int i = 0; i < nhw; ++i) { SV** e = av_fetch(hw_av, i, 0); hw[i] = e ? (int32_t)SvIV(*e) : 0; }
    int64_t delta = 0;
    const int rc = mrope_positions(ids, n, hw, nhw / 2, merge, image_token, pos, &delta);
    Safefree(ids);
    Safefree(hw);
    if (rc != 0) { Safefree(pos); croak("ROCm::Inference: mrope_positions: the image pad runs do not match the grids"); }
    SV* out = newSVpvn((const char*)pos, 3 * (size_t)n * sizeof(int64_t));
    Safefree(pos);
    EXTEND(SP, 2);
    PUSHs(sv_2mortal(out));
    PUSHs(sv_2mortal(newSViv((IV)delta)));

void
set_mm(h, base, n, emb, use, pos3)
    SV* h
    int base
    int n
    SV* emb
    SV* use
    SV* pos3
  CODE:
    /* the prompt's overrides for its next prefill (inference_set_mm; the engine copies the buffers); emb undef clears */
    inference_model_t* m = handle_ptr(aTHX_ h, 0);
    if (!SvOK(emb)) {
        if (inference_set_mm(m, 0, 0, NULL, NULL, NULL) != 0) croak_last(aTHX_ "set_mm", -1);
        XSRETURN_EMPTY;
    }
    STRLEN el, ul, pl = 0;
    const char* ep = SvPV(emb, el);
    const char* up = SvPV(use, ul);
    const char* pp = SV_GIVEN(pos3) ? SvPV(pos3, pl) : NULL;
    if (n <= 0 || ul != (STRLEN)n || el % ((size_t)n * sizeof(float)) != 0 || (pp && pl != (STRLEN)n * 3 * sizeof(int64_t)))
        croak("ROCm::Inference: set_mm: %d rows, %lu embedding bytes, %lu use bytes", n, (unsigned long)el, (unsigned long)ul);
    if (inference_set_mm(m, base, n, (const float*)ep, (const unsigned char*)up, pp ? (const int64_t*)pp : NULL) != 0)
        croak_last(aTHX_ "set_mm", -1);

void
set_mm_rows(h, base, n, rows, use, pos3)
    SV* h
    int base
    int n
    SV* rows
    SV* use
    SV* pos3
  CODE:
    /* the same with the image rows alone, one after the other (inference_set_mm_rows): those use marks */
    inference_model_t* m = handle_ptr(aTHX_ h, 0);
    STRLEN rl, ul, pl = 0;
    const char* rp = SvPV(rows, rl);
    const char* up = SvPV(use, ul);
    const char* pp = SV_GIVEN(pos3) ? SvPV(pos3, pl) : NULL;
    const STRLEN rb = (STRLEN)inference_hidden_size(m) * sizeof(float);
    if (n <= 0 || ul != (STRLEN)n || rb == 0 || rl % rb != 0 || (pp && pl != (STRLEN)n * 3 * sizeof(int64_t)))
        croak("ROCm::Inference: set_mm_rows: %d positions, %lu row bytes, %lu use bytes, %lu position bytes", n,
              (unsigned long)rl, (unsigned long)ul, (unsigned long)pl);
    if (inference_set_mm_rows(m, base, n, (const float*)rp, (int)(rl / rb), (const unsigned char*)up,
                              pp ? (const int64_t*)pp : NULL) != 0)
        croak_last(aTHX_ "set_mm_rows", -1);

int
prompt_reuse(h, keys)
    SV* h
    SV* keys
  CODE:
    /* the first position of the prompt (its keys, packed int32) that neither the sequence nor the store holds */
    STRLEN kl;
    const char* kp = SvPV(keys, kl);
    RETVAL = inference_prompt_reuse(handle_ptr(aTHX_ h, 0), (const int32_t*)kp, (int)(kl / sizeof(int32_t)));
    if (RETVAL < 0) croak_last(aTHX_ "prompt_reuse", RETVAL);
  OUTPUT:
    RETVAL

void
prompt_keys(h, keys)
    SV* h
    SV* keys
  CODE:
    /* the next prompt's tokens with its pictures' rows as keys (packed int32; empty: none) */
    STRLEN kl;
    const char* kp = SvPV(keys, kl);
    if (inference_prompt_keys(handle_ptr(aTHX_ h, 0), (const int32_t*)kp, (int)(kl / sizeof(int32_t))) != 0)
        croak_last(aTHX_ "prompt_keys", -1);

int
mm_rope_delta(h)
    SV* h
  CODE:
    RETVAL = inference_mm_rope_delta(handle_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL


# ---- AudioLDM 2 (text to audio): the C API over the pipeline (audioldm2_api.h); the Perl class is ROCm::Inference::AudioLDM2

IV
_aud_open(dir, clap_vocab, clap_merges, t5_pieces, t5_scores)
    const char* dir
    SV* clap_vocab
    SV* clap_merges
    SV* t5_pieces
    SV* t5_scores
  CODE:
    /* the arrays: the CLAP's vocabulary (by id) and merges, the T5's pieces and scores (the tokenizer.json files) */
    AV *cv, *cm, *tp, *ts;
    SSize_t ncv, ncm, ntp, nts, i;
    const char** cvp;
    const char** cmp;
    const char** tpp;
    double* tsp;
    aud_pipe_t* p;
    if (!SvROK(clap_vocab) || SvTYPE(SvRV(clap_vocab)) != SVt_PVAV || !SvROK(clap_merges) || SvTYPE(SvRV(clap_merges)) != SVt_PVAV ||
        !SvROK(t5_pieces) || SvTYPE(SvRV(t5_pieces)) != SVt_PVAV || !SvROK(t5_scores) || SvTYPE(SvRV(t5_scores)) != SVt_PVAV)
        croak("ROCm::Inference: _aud_open: the tokenizers are array references");
    cv = (AV*)SvRV(clap_vocab);
    cm = (AV*)SvRV(clap_merges);
    tp = (AV*)SvRV(t5_pieces);
    ts = (AV*)SvRV(t5_scores);
    ncv = av_len(cv) + 1;
    ncm = av_len(cm) + 1;
    ntp = av_len(tp) + 1;
    nts = av_len(ts) + 1;
    if (ntp != nts) croak("ROCm::Inference: _aud_open: the T5 pieces and scores differ in number");
    cvp = (const char**)malloc(sizeof(char*) * (size_t)(ncv ? ncv : 1));
    cmp = (const char**)malloc(sizeof(char*) * (size_t)(ncm ? ncm : 1));
    tpp = (const char**)malloc(sizeof(char*) * (size_t)(ntp ? ntp : 1));
    tsp = (double*)malloc(sizeof(double) * (size_t)(nts ? nts : 1));
    if (!cvp || !cmp || !tpp || !tsp) croak("ROCm::Inference: out of memory");
    for (i = 0; i < ncv; ++i) cvp[i] = SvPV_nolen(*av_fetch(cv, i, 0));
    for (i = 0; i < ncm; ++i) cmp[i] = SvPV_nolen(*av_fetch(cm, i, 0));
    for (i = 0; i < ntp; ++i) tpp[i] = SvPV_nolen(*av_fetch(tp, i, 0));
    for (i = 0; i < nts; ++i) tsp[i] = SvNV(*av_fetch(ts, i, 0));
    p = aud_open(dir, cvp, (size_t)ncv, cmp, (size_t)ncm, tpp, tsp, (size_t)ntp);
    free(cvp); free(cmp); free(tpp); free(tsp);
    if (!p) croak("ROCm::Inference: %s", aud_last_error());
    RETVAL = PTR2IV(p);
  OUTPUT:
    RETVAL

void
_aud_close(h)
    IV h
  CODE:
    aud_close(INT2PTR(aud_pipe_t*, h));

SV*
_aud_generate(h, prompt, negative, seconds, steps, guidance, seed)
    IV h
    SV* prompt
    SV* negative
    NV seconds
    int steps
    NV guidance
    UV seed
  CODE:
    /* the waveform of the prompt as float32 samples (16 kHz, mono): the Perl side writes the WAV */
    float* wav = NULL;
    size_t n = 0;
    if (aud_generate(INT2PTR(aud_pipe_t*, h), SvPV_nolen(prompt), SV_GIVEN(negative) ? SvPV_nolen(negative) : "", (float)seconds, steps,
                     (float)guidance, (unsigned long long)seed, &wav, &n) != 0)
        croak("ROCm::Inference: aud_generate: %s", aud_last_error());
    RETVAL = newSVpvn((const char*)wav, (STRLEN)(n * sizeof(float)));
    aud_free(wav);
  OUTPUT:
    RETVAL

# ---- AudioLDM 2 by stages (the server's audio jobs): _aud_gen_begin runs the text stage and draws the initial latent (its handle),
# _aud_gen_step runs one sampler step, _aud_gen_finish returns the samples (float32, as _aud_generate) once every step has run

IV
_aud_gen_begin(h, prompt, negative, seconds, steps, guidance, seed)
    IV h
    SV* prompt
    SV* negative
    NV seconds
    int steps
    NV guidance
    UV seed
  CODE:
    /* a generator by stages (audioldm2_api.h): NULL is an error */
    aud_gen_t* g = aud_gen_begin(INT2PTR(aud_pipe_t*, h), SvPV_nolen(prompt), SV_GIVEN(negative) ? SvPV_nolen(negative) : "", (float)seconds,
                                 steps, (float)guidance, (unsigned long long)seed);
    if (!g) croak("ROCm::Inference: aud_gen_begin: %s", aud_last_error());
    RETVAL = PTR2IV(g);
  OUTPUT:
    RETVAL

int
_aud_gen_steps(g)
    IV g
  CODE:
    RETVAL = aud_gen_steps(INT2PTR(const aud_gen_t*, g));
  OUTPUT:
    RETVAL

int
_aud_gen_done(g)
    IV g
  CODE:
    RETVAL = aud_gen_done(INT2PTR(const aud_gen_t*, g));
  OUTPUT:
    RETVAL

void
_aud_gen_step(g)
    IV g
  CODE:
    if (aud_gen_step(INT2PTR(aud_gen_t*, g)) != 0) croak("ROCm::Inference: aud_gen_step: %s", aud_last_error());

SV*
_aud_gen_finish(g)
    IV g
  CODE:
    /* the samples once every step has run: float32, 16 kHz, mono (the Perl side writes the WAV) */
    float* wav = NULL;
    size_t n = 0;
    if (aud_gen_finish(INT2PTR(aud_gen_t*, g), &wav, &n) != 0) croak("ROCm::Inference: aud_gen_finish: %s", aud_last_error());
    RETVAL = newSVpvn((const char*)wav, (STRLEN)(n * sizeof(float)));
    aud_free(wav);
  OUTPUT:
    RETVAL

void
_aud_gen_free(g)
    IV g
  CODE:
    aud_gen_free(INT2PTR(aud_gen_t*, g));

MODULE = ROCm::Inference    PACKAGE = ROCm::Inference::Model

void
DESTROY(h)
    SV* h
  CODE:
    inference_model_t* m = handle_ptr(aTHX_ h, 1);
    if (m) {
        inference_free_model(m);  /* also frees the KV cache */
        sv_setiv(SvRV(h), 0);
    }

MODULE = ROCm::Inference    PACKAGE = ROCm::Inference::Load

int
step(h, budget_ms = 10)
    SV* h
    double budget_ms
  CODE:
    /* reads the next pieces in for about budget_ms: 1 once all is read, 0 while there is more; croaks on a failed read */
    RETVAL = inference_load_step(load_ptr(aTHX_ h, 0), budget_ms);
    if (RETVAL < 0) croak_last(aTHX_ "Load::step", INFERENCE_ERR_MODEL_LOAD);
  OUTPUT:
    RETVAL

double
progress(h)
    SV* h
  CODE:
    RETVAL = inference_load_progress(load_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

double
bytes(h)
    SV* h
  CODE:
    /* the bytes it reads in (not the tensors the CPU reads rows of, such as a PLE table); 0: it reads none ahead */
    RETVAL = (double)inference_load_bytes(load_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

double
small_pages(h)
    SV* h
  CODE:
    /* the bytes read in small pages: no 2 MB pages to be had (direct compactions failing), the rest advised so (0: none) */
    RETVAL = (double)inference_load_small_pages(load_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

int
fd(h)
    SV* h
  CODE:
    /* the io_uring's descriptor, readable when pieces are done (step then); -1: the steps read on this thread */
    RETVAL = inference_load_fd(load_ptr(aTHX_ h, 0));
  OUTPUT:
    RETVAL

SV*
finish(h)
    SV* h
  CODE:
    /* the model (a ROCm::Inference::Model, as load_model's); the load is done with after it */
    inference_model_t* m = inference_load_finish(load_ptr(aTHX_ h, 0));
    if (!m) croak_last(aTHX_ "Load::finish", INFERENCE_ERR_MODEL_LOAD);
    RETVAL = sv_setref_pv(newSV(0), HANDLE_CLASS, (void*)m);
  OUTPUT:
    RETVAL

void
DESTROY(h)
    SV* h
  CODE:
    inference_load_t* l = load_ptr(aTHX_ h, 1);
    if (l) {
        inference_load_free(l);  /* an unfinished model's mapping closed; a prefetch's pages stay cached */
        sv_setiv(SvRV(h), 0);
    }

MODULE = ROCm::Inference    PACKAGE = ROCm::Inference

IV
_whisper_open(path)
    const char* path
  CODE:
    whisper_model_t* wm = whisper_open(path);
    if (!wm) croak("ROCm::Inference: whisper_open: %s", whisper_last_error());
    RETVAL = PTR2IV(wm);
  OUTPUT:
    RETVAL

void
_whisper_close(wm)
    IV wm
  CODE:
    whisper_close(INT2PTR(whisper_model_t*, wm));

void
_whisper_transcribe(wm, wav, language, task)
    IV wm
    SV* wav
    SV* language
    SV* task
  PPCODE:
    /* (text, tokens): a WAV file's bytes (mono float32 at 16 kHz after the decode; any length: long-form), the language's
     * code or undef, the task (transcribe or translate; undef: transcribe) */
    STRLEN len = 0;
    const unsigned char* data = (const unsigned char*)SvPV(wav, len);
    float* samples = NULL;
    size_t n = 0;
    if (whisper_decode_wav(data, len, &samples, &n) != 0) croak("ROCm::Inference: %s", whisper_last_error());
    /* the text: long-form clips are joined from their windows; a buffer of 64 KiB holds an hour of speech's text */
    char* text = (char*)malloc(65536);
    if (!text) { whisper_free_samples(samples); croak("ROCm::Inference: out of memory"); }
    const char* lang = SV_GIVEN(language) ? SvPV_nolen(language) : NULL;
    const char* tsk = SV_GIVEN(task) ? SvPV_nolen(task) : NULL;
    const int k = whisper_transcribe_task(INT2PTR(whisper_model_t*, wm), samples, n, lang, tsk, text, 65536);
    whisper_free_samples(samples);
    if (k < 0) { free(text); croak("ROCm::Inference: whisper_transcribe: %s", whisper_last_error()); }
    SV* out = newSVpv(text, 0);
    free(text);
    SvUTF8_on(out);
    EXTEND(SP, 2);
    PUSHs(sv_2mortal(out));
    PUSHs(sv_2mortal(newSViv(k)));

int
_whisper_start(wm, wav, language, task)
    IV wm
    SV* wav
    SV* language
    SV* task
  CODE:
    /* the transcription on the model's background thread (the WAV is copied and decoded there): 0 started, 1 one is running */
    STRLEN len = 0;
    const unsigned char* data = (const unsigned char*)SvPV(wav, len);
    const char* lang = SV_GIVEN(language) ? SvPV_nolen(language) : NULL;
    const char* tsk = SV_GIVEN(task) ? SvPV_nolen(task) : NULL;
    const int r = whisper_start(INT2PTR(whisper_model_t*, wm), data, (size_t)len, lang, tsk);
    if (r < 0) croak("ROCm::Inference: %s", whisper_last_error());
    RETVAL = r;
  OUTPUT:
    RETVAL

int
_whisper_poll(wm)
    IV wm
  CODE:
    RETVAL = whisper_poll(INT2PTR(whisper_model_t*, wm));
  OUTPUT:
    RETVAL

int
_whisper_cancel(wm)
    IV wm
  CODE:
    /* 0: the running job stops at its next token or window; 1: none runs */
    RETVAL = whisper_cancel(INT2PTR(whisper_model_t*, wm));
  OUTPUT:
    RETVAL

void
_whisper_take(wm)
    IV wm
  PPCODE:
    /* (text, tokens) of the finished job; croaks on its failure, or when none is finished */
    char* text = (char*)malloc(65536);
    int k = 0;
    if (!text) croak("ROCm::Inference: out of memory");
    if (whisper_take(INT2PTR(whisper_model_t*, wm), text, 65536, &k) != 0) {
        free(text);
        croak("ROCm::Inference: %s", whisper_last_error());
    }
    SV* out = newSVpv(text, 0);
    free(text);
    SvUTF8_on(out);
    EXTEND(SP, 2);
    PUSHs(sv_2mortal(out));
    PUSHs(sv_2mortal(newSViv(k)));

# ---- Nemotron speech streaming (src/nemotron_asr.h, PLAN.md item 22). A model is a handle; a live stream is a session on it. A
# push runs on the model's background thread: _nemotron_session_begin starts it (0 started, 1 another push is running),
# _nemotron_session_job says whether it is running (0), done (1), failed (-1) or none (2), _nemotron_session_take gives its
# frames (and dies on a failure).

IV
_nemotron_open(path)
    const char* path
  CODE:
    nemotron_asr_t* m = nemotron_asr_open(path);
    if (!m) croak("ROCm::Inference: nemotron_asr_open: %s", nemotron_asr_last_error());
    RETVAL = PTR2IV(m);
  OUTPUT:
    RETVAL

void
_nemotron_close(m)
    IV m
  CODE:
    nemotron_asr_close(INT2PTR(nemotron_asr_t*, m));

# the language prompts of the 40-locale successor: (the model's prompt count, its default prompt's id; 0 and -1 without one)
void
_nemotron_prompt_info(m)
    IV m
  PPCODE:
    EXTEND(SP, 2);
    PUSHs(sv_2mortal(newSViv(nemotron_asr_prompts(INT2PTR(const nemotron_asr_t*, m)))));
    PUSHs(sv_2mortal(newSViv(nemotron_asr_default_prompt(INT2PTR(const nemotron_asr_t*, m)))));

IV
_nemotron_default_lookahead(m)
    IV m
  CODE:
    RETVAL = nemotron_asr_default_lookahead(INT2PTR(const nemotron_asr_t*, m));
  OUTPUT:
    RETVAL

IV
_nemotron_lookahead_ok(m, lookahead)
    IV m
    IV lookahead
  CODE:
    RETVAL = nemotron_asr_check_lookahead(INT2PTR(const nemotron_asr_t*, m), (int)lookahead);
  OUTPUT:
    RETVAL

void
_nemotron_locale_at(m, i)
    IV m
    IV i
  PPCODE:
    /* the i-th locale and its prompt id; nothing past the table */
    int id = -1;
    const char* loc = nemotron_asr_locale_at(INT2PTR(const nemotron_asr_t*, m), (int)i, &id);
    if (!loc) XSRETURN_EMPTY;
    EXTEND(SP, 2);
    PUSHs(sv_2mortal(newSVpv(loc, 0)));
    PUSHs(sv_2mortal(newSViv(id)));

void
_nemotron_session_set_prompt(m, s, id)
    IV m
    IV s
    IV id
  CODE:
    if (nemotron_session_set_prompt(INT2PTR(nemotron_asr_t*, m), INT2PTR(nemotron_session_t*, s), (int)id) != 0)
        croak("ROCm::Inference: %s", nemotron_asr_last_error());

IV
_nemotron_session_new(m, lookahead)
    IV m
    int lookahead
  CODE:
    nemotron_session_t* s = nemotron_session_new(INT2PTR(nemotron_asr_t*, m), lookahead);
    if (!s) croak("ROCm::Inference: nemotron_session_new: %s", nemotron_asr_last_error());
    RETVAL = PTR2IV(s);
  OUTPUT:
    RETVAL

void
_nemotron_session_free(s)
    IV s
  CODE:
    nemotron_session_free(INT2PTR(nemotron_session_t*, s));

int
_nemotron_session_begin(m, s, samples, last)
    IV m
    IV s
    SV* samples
    int last
  CODE:
    /* samples: float32 in native byte order (16 kHz mono, [-1, 1)) as a string; last: 1 when the clip ends */
    STRLEN len = 0;
    const char* data = SvPV(samples, len);
    if (len % sizeof(float)) croak("ROCm::Inference: nemotron: the samples are not whole floats");
    const int r = nemotron_session_begin(INT2PTR(nemotron_asr_t*, m), INT2PTR(nemotron_session_t*, s),
                                         (const float*)data, len / sizeof(float), last);
    if (r < 0) croak("ROCm::Inference: %s", nemotron_asr_last_error());
    RETVAL = r;
  OUTPUT:
    RETVAL

int
_nemotron_session_job(s)
    IV s
  CODE:
    RETVAL = nemotron_session_job(INT2PTR(const nemotron_session_t*, s));
  OUTPUT:
    RETVAL

int
_nemotron_session_take(s)
    IV s
  CODE:
    const int r = nemotron_session_take(INT2PTR(nemotron_session_t*, s));
    if (r < 0) croak("ROCm::Inference: %s", nemotron_asr_last_error());
    RETVAL = r;
  OUTPUT:
    RETVAL

void
_nemotron_session_poll(s)
    IV s
  PPCODE:
    /* the tokens committed since the last poll, as flat (token id, encoder frame) pairs */
    nemotron_session_t* sess = INT2PTR(nemotron_session_t*, s);
    int ids[256], frames[256];
    int k;
    while ((k = nemotron_session_poll(sess, ids, frames, 256)) > 0) {
        EXTEND(SP, 2 * k);
        for (int i = 0; i < k; ++i) {
            PUSHs(sv_2mortal(newSViv(ids[i])));
            PUSHs(sv_2mortal(newSViv(frames[i])));
        }
    }

void
_nemotron_session_text(m, s)
    IV m
    IV s
  PPCODE:
    /* the text of the committed tokens, UTF-8 */
    const size_t cap = 262144;
    char* text = (char*)malloc(cap);
    if (!text) croak("ROCm::Inference: out of memory");
    const int n = nemotron_session_text(INT2PTR(const nemotron_asr_t*, m), INT2PTR(const nemotron_session_t*, s), text, cap);
    if (n < 0) { free(text); croak("ROCm::Inference: %s", nemotron_asr_last_error()); }
    SV* out = newSVpvn(text, n);
    free(text);
    SvUTF8_on(out);
    XPUSHs(sv_2mortal(out));

void
_nemotron_session_tentative_tokens(m, s)
    IV m
    IV s
  PPCODE:
    /* the tentative tokens as (id, frame) pairs, flattened */
    enum { CAP = 4096 };
    int ids[CAP], frames[CAP];
    const int n = nemotron_session_tentative_tokens(INT2PTR(const nemotron_asr_t*, m), INT2PTR(const nemotron_session_t*, s),
                                                    ids, frames, CAP);
    if (n < 0) croak("ROCm::Inference: %s", nemotron_asr_last_error());
    EXTEND(SP, 2 * n);
    for (int i = 0; i < n; ++i) {
        PUSHs(sv_2mortal(newSViv(ids[i])));
        PUSHs(sv_2mortal(newSViv(frames[i])));
    }

int
_nemotron_token_starts_word(m, id)
    IV m
    IV id
  CODE:
    RETVAL = nemotron_token_starts_word(INT2PTR(const nemotron_asr_t*, m), (int)id);
    if (RETVAL < 0) croak("ROCm::Inference: %s", nemotron_asr_last_error());
  OUTPUT:
    RETVAL

void
_nemotron_tokens_text(m, ...)
    IV m
  PPCODE:
    /* the text of the token ids given after the model, UTF-8 */
    const int n = items - 1;
    int* ids = (int*)malloc(sizeof(int) * (size_t)(n > 0 ? n : 1));
    const size_t cap = 256 * (size_t)n + 256;
    char* text = (char*)malloc(cap);
    if (!ids || !text) { free(ids); free(text); croak("ROCm::Inference: out of memory"); }
    for (int i = 0; i < n; ++i) ids[i] = (int)SvIV(ST(i + 1));
    const int len = nemotron_tokens_text(INT2PTR(const nemotron_asr_t*, m), ids, n, text, cap);
    free(ids);
    if (len < 0) { free(text); croak("ROCm::Inference: %s", nemotron_asr_last_error()); }
    SV* out = newSVpvn(text, len);
    free(text);
    SvUTF8_on(out);
    XPUSHs(sv_2mortal(out));

int
_nemotron_session_ended(s)
    IV s
  CODE:
    RETVAL = nemotron_session_ended(INT2PTR(const nemotron_session_t*, s));
  OUTPUT:
    RETVAL

int
_nemotron_session_frames(s)
    IV s
  CODE:
    RETVAL = nemotron_session_frames(INT2PTR(const nemotron_session_t*, s));
  OUTPUT:
    RETVAL

void
_nemotron_session_set_revision(m, s, window)
    IV m
    IV s
    IV window
  CODE:
    if (nemotron_session_set_revision(INT2PTR(nemotron_asr_t*, m), INT2PTR(nemotron_session_t*, s), (int)window) != 0)
        croak("ROCm::Inference: %s", nemotron_asr_last_error());

void
_nemotron_session_tentative(m, s)
    IV m
    IV s
  PPCODE:
    /* the tentative text (the words after the committed text), UTF-8 */
    const size_t cap = 262144;
    char* text = (char*)malloc(cap);
    if (!text) croak("ROCm::Inference: out of memory");
    const int n = nemotron_session_tentative_text(INT2PTR(const nemotron_asr_t*, m), INT2PTR(const nemotron_session_t*, s), text, cap);
    if (n < 0) { free(text); croak("ROCm::Inference: %s", nemotron_asr_last_error()); }
    SV* out = newSVpvn(text, n);
    free(text);
    SvUTF8_on(out);
    XPUSHs(sv_2mortal(out));

# ---- Speech (Qwen3-TTS: the talker, the codec; src/qwen3tts_speech.{h,cpp}). A handle is the talker and the codec.

IV
_speech_open(talker, codec)
    const char* talker
    const char* codec
  CODE:
    qwen3tts_model_t* m = qwen3tts_open(talker);
    if (!m) croak("ROCm::Inference: qwen3tts_open: %s", qwen3tts_last_error());
    qwen3tts_codec_t* c = qwen3tts_codec_open(codec);
    if (!c) {
        qwen3tts_close(m);
        croak("ROCm::Inference: qwen3tts_codec_open: %s", qwen3tts_codec_last_error());
    }
    speech_handle* h = (speech_handle*)malloc(sizeof(speech_handle));
    if (!h) { qwen3tts_codec_close(c); qwen3tts_close(m); croak("ROCm::Inference: out of memory"); }
    h->m = m;
    h->c = c;
    RETVAL = PTR2IV(h);
  OUTPUT:
    RETVAL

void
_speech_close(h)
    IV h
  CODE:
    speech_handle* s = INT2PTR(speech_handle*, h);
    if (s) {
        qwen3tts_codec_close(s->c);
        qwen3tts_close(s->m);
        free(s);
    }

int
_speech_last_gpu(h)
    IV h
  CODE:
    /* 1 when the last speak on this handle's talker ran on the GPU (the device path), 0 on the CPU */
    speech_handle* s = INT2PTR(speech_handle*, h);
    RETVAL = s ? qwen3tts_last_gpu(s->m) : 0;
  OUTPUT:
    RETVAL

int
_speech_n_embd(h)
    IV h
  CODE:
    speech_handle* s = INT2PTR(speech_handle*, h);
    RETVAL = qwen3tts_n_embd(s->m);
  OUTPUT:
    RETVAL

void
_speech_speak(h, text, ref_text, language, codes, spk, R, temperature, top_k, repetition_penalty, sub_temperature, sub_top_k, seed, max_frames)
    IV h
    const char* text
    const char* ref_text
    const char* language
    SV* codes
    SV* spk
    int R
    double temperature
    int top_k
    double repetition_penalty
    double sub_temperature
    int sub_top_k
    UV seed
    int max_frames
  PPCODE:
    /* (the samples as float32 bytes, the talker's frames): the voice's codes (R x 16 int32) and speaker embedding */
    speech_handle* s = INT2PTR(speech_handle*, h);
    STRLEN cl = 0, sl = 0;
    const char* cb = SvPV(codes, cl);
    const char* sb = SvPV(spk, sl);
    const int ncb = qwen3tts_n_codebooks(s->m), C = qwen3tts_n_embd(s->m);
    if (R < 1 || cl != (STRLEN)R * ncb * 4) croak("ROCm::Inference: the voice's codes: %d frames of %d codebooks, %lu bytes", R, ncb, (unsigned long)cl);
    if (sl != (STRLEN)C * 4) croak("ROCm::Inference: the voice's speaker embedding: %d floats, %lu bytes", C, (unsigned long)sl);
    const int lang = qwen3tts_language_id(s->m, language);
    if (lang < 0) croak("ROCm::Inference: no language '%s'", language);
    int* ids = (int*)malloc(sizeof(int) * (size_t)R * ncb);
    float* spkf = (float*)malloc(sizeof(float) * (size_t)C);
    if (!ids || !spkf) { free(ids); free(spkf); croak("ROCm::Inference: out of memory"); }
    /* little-endian int32 and float32 (the voice files): memcpy on this host's order */
    memcpy(ids, cb, cl);
    memcpy(spkf, sb, sl);
    qwen3tts_sampling_t smp;
    smp.temperature = (float)temperature;
    smp.top_k = top_k;
    smp.repetition_penalty = (float)repetition_penalty;
    smp.sub_temperature = (float)sub_temperature;
    smp.sub_top_k = sub_top_k;
    smp.seed = (uint64_t)seed;
    float* wav = NULL;
    size_t n = 0;
    int frames = 0;
    const int rc = qwen3tts_speak(s->m, s->c, text, ref_text, ids, R, spkf, lang, &smp, max_frames, &wav, &n, &frames);
    free(ids);
    free(spkf);
    if (rc != 0) croak("ROCm::Inference: qwen3tts_speak: %s", qwen3tts_last_error());
    SV* out = newSVpvn((const char*)wav, (STRLEN)(n * sizeof(float)));
    qwen3tts_speech_free_wav(wav);
    EXTEND(SP, 2);
    PUSHs(sv_2mortal(out));
    PUSHs(sv_2mortal(newSViv(frames)));

void
_speech_make_voice(h, samples)
    IV h
    SV* samples
  PPCODE:
    /* (codes packed int32 [R][16], R, speaker embedding packed float32): a voice from the clip's samples at 24 kHz */
    speech_handle* s = INT2PTR(speech_handle*, h);
    STRLEN sl = 0;
    const char* sb = SvPV(samples, sl);
    if (sl % 4) croak("ROCm::Inference: the samples: float32 bytes");
    const size_t n = sl / 4;
    const int C = qwen3tts_speaker_dim(s->m);
    if (C <= 0) croak("ROCm::Inference: the talker GGUF has no speaker encoder (spk.* tensors)");
    float* x = (float*)malloc(sl ? sl : 4);
    float* spk = (float*)malloc(sizeof(float) * (size_t)C);
    if (!x || !spk) { free(x); free(spk); croak("ROCm::Inference: out of memory"); }
    memcpy(x, sb, sl);
    int* codes = NULL;
    int R = 0;
    const int rc = qwen3tts_make_voice(s->m, s->c, x, n, &codes, &R, spk);
    free(x);
    if (rc != 0) { free(spk); croak("ROCm::Inference: qwen3tts_make_voice: %s", qwen3tts_last_error()); }
    const int ncb = qwen3tts_codec_n_quantizers(s->c);
    SV* cs = newSVpvn((const char*)codes, (STRLEN)R * ncb * 4);
    SV* ss = newSVpvn((const char*)spk, (STRLEN)C * 4);
    qwen3tts_codec_free_codes(codes);
    free(spk);
    EXTEND(SP, 3);
    PUSHs(sv_2mortal(cs));
    PUSHs(sv_2mortal(newSViv(R)));
    PUSHs(sv_2mortal(ss));

SV*
_audio_wav_samples(wav, rate)
    SV* wav
    int rate
  CODE:
    /* a WAV file's bytes as mono float32 at rate (the band-limited resampler), packed */
    STRLEN len = 0;
    const unsigned char* data = (const unsigned char*)SvPV(wav, len);
    float* out = NULL;
    size_t n = 0;
    if (audio_decode_wav(data, len, rate, &out, &n) != 0) croak("ROCm::Inference: %s", audio_last_error());
    RETVAL = newSVpvn((const char*)out, (STRLEN)(n * sizeof(float)));
    audio_free(out);
  OUTPUT:
    RETVAL

SV*
_audio_flac16(samples, rate)
    SV* samples
    int rate
  CODE:
    /* float32 samples (packed) at rate: a FLAC stream, 16-bit mono, lossless (audio.cpp) */
    STRLEN len = 0;
    const float* x = (const float*)SvPV(samples, len);
    if (len % sizeof(float)) croak("ROCm::Inference: audio_flac16: the samples are not float32");
    unsigned char* out = NULL;
    size_t n = 0;
    if (audio_flac16(x, len / sizeof(float), rate, &out, &n) != 0) croak("ROCm::Inference: %s", audio_last_error());
    RETVAL = newSVpvn((const char*)out, (STRLEN)n);
    audio_free((float*)out);
  OUTPUT:
    RETVAL

# ---- Images (Stable Diffusion, sd-turbo: src/sd.{h,cpp}). A handle is the model; the PNG is made in the engine.

IV
_sd_open(path)
    const char* path
  CODE:
    sd_model_t* m = sd_open(path);
    if (!m) croak("ROCm::Inference: sd_open: %s", sd_last_error());
    RETVAL = PTR2IV(m);
  OUTPUT:
    RETVAL

void
_sd_close(h)
    IV h
  CODE:
    sd_close(INT2PTR(sd_model_t*, h));

IV
_mm_open(text, dit, pdd, vae)
    const char* text
    const char* dit
    const char* pdd
    const char* vae
  CODE:
    mm_pipe_t* p = mm_open(text, dit, pdd, vae);
    if (!p) croak("ROCm::Inference: mm_open: %s", mm_last_error());
    RETVAL = PTR2IV(p);
  OUTPUT:
    RETVAL

void
_mm_close(h)
    IV h
  CODE:
    mm_close(INT2PTR(mm_pipe_t*, h));

void
_mm_release(h)
    IV h
  CODE:
    /* the DiT is closed (its memory given back); the next image opens it again */
    mm_release(INT2PTR(mm_pipe_t*, h));

void
_mm_set_log(cb)
    SV* cb
  CODE:
    /* the sub that gets the pipeline's events: (event, message); a non-reference clears it */
    if (g_mm_log_cb) {
        SvREFCNT_dec(g_mm_log_cb);
        g_mm_log_cb = NULL;
    }
    if (SvROK(cb)) g_mm_log_cb = newSVsv(cb);
    mm_set_log(g_mm_log_cb ? perl_mm_log : NULL, NULL);

IV
_mm_gen_start(h, prompt, height, width, seed, fast)
    IV h
    SV* prompt
    int height
    int width
    UV seed
    int fast
  CODE:
    /* an image on its own thread: the loop polls it (_mm_gen_poll), takes its PNG when it is done (_mm_gen_png) */
    mm_gen_t* g = mm_gen_start(INT2PTR(mm_pipe_t*, h), SvPV_nolen(prompt), height, width, (unsigned long long)seed, fast);
    if (!g) croak("ROCm::Inference: mm_gen_start: %s", mm_last_error());
    RETVAL = PTR2IV(g);
  OUTPUT:
    RETVAL

IV
_mm_gen_poll(g)
    IV g
  CODE:
    RETVAL = mm_gen_poll(INT2PTR(mm_gen_t*, g));
  OUTPUT:
    RETVAL

SV*
_mm_gen_png(g, width, height)
    IV g
    int width
    int height
  CODE:
    unsigned char* rgb = (unsigned char*)malloc((size_t)3 * width * height);
    uint8_t* png = NULL;
    size_t n = 0;
    if (!rgb) croak("ROCm::Inference: out of memory");
    if (mm_gen_take(INT2PTR(mm_gen_t*, g), rgb) != 0) {
        free(rgb);
        croak("ROCm::Inference: mm_gen_take: %s", mm_gen_error(INT2PTR(mm_gen_t*, g)));
    }
    if (sd_encode_png(rgb, width, height, &png, &n) != 0) {
        free(rgb);
        croak("ROCm::Inference: sd_encode_png: %s", sd_last_error());
    }
    free(rgb);
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    sd_free_png(png);
  OUTPUT:
    RETVAL

void
_mm_gen_cancel(g)
    IV g
  CODE:
    mm_gen_cancel(INT2PTR(mm_gen_t*, g));

SV*
_mm_gen_error(g)
    IV g
  CODE:
    RETVAL = newSVpv(mm_gen_error(INT2PTR(mm_gen_t*, g)), 0);
  OUTPUT:
    RETVAL

void
_mm_gen_logs(g)
    IV g
  PPCODE:
    /* the lines the job's thread wrote since the last call: event, message, event, message ... */
    char ev[64], msg[1024];
    while (mm_gen_next_log(INT2PTR(mm_gen_t*, g), ev, sizeof ev, msg, sizeof msg)) {
        XPUSHs(sv_2mortal(newSVpv(ev, 0)));
        XPUSHs(sv_2mortal(newSVpv(msg, 0)));
    }

void
_mm_gen_free(g)
    IV g
  CODE:
    mm_gen_free(INT2PTR(mm_gen_t*, g));

SV*
_mm_generate_png(h, prompt, seed, width, height, fast)
    IV h
    SV* prompt
    UV seed
    int width
    int height
    int fast
  CODE:
    /* one image of the MiniMax-H3-Image pipeline (the text encoder, the DiT, the VAE), as PNG bytes */
    unsigned char* rgb = (unsigned char*)malloc((size_t)3 * width * height);
    uint8_t* png = NULL;
    size_t n = 0;
    if (!rgb) croak("ROCm::Inference: out of memory");
    if (mm_generate(INT2PTR(mm_pipe_t*, h), SvPV_nolen(prompt), height, width, (unsigned long long)seed, rgb, fast) != 0) {
        free(rgb);
        croak("ROCm::Inference: mm_generate: %s", mm_last_error());
    }
    if (sd_encode_png(rgb, width, height, &png, &n) != 0) {
        free(rgb);
        croak("ROCm::Inference: sd_encode_png: %s", sd_last_error());
    }
    free(rgb);
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    sd_free_png(png);
  OUTPUT:
    RETVAL

IV
_zi_open(dit, vae, te, vocab, merges)
    const char* dit
    const char* vae
    const char* te
    SV* vocab
    SV* merges
  CODE:
    /* the Z-Image-Turbo pipeline (zimage_pipe.h): the vocabulary and the merges are arrays of strings (the Qwen3 tokenizer.json) */
    AV* va;
    AV* ma;
    SSize_t nv, nm, i;
    const char** vp;
    const char** mp;
    zi_pipe_t* p;
    if (!SvROK(vocab) || SvTYPE(SvRV(vocab)) != SVt_PVAV || !SvROK(merges) || SvTYPE(SvRV(merges)) != SVt_PVAV)
        croak("ROCm::Inference: _zi_open: the vocabulary and the merges are array references");
    va = (AV*)SvRV(vocab);
    ma = (AV*)SvRV(merges);
    nv = av_len(va) + 1;
    nm = av_len(ma) + 1;
    vp = (const char**)malloc(sizeof(char*) * (size_t)(nv ? nv : 1));
    mp = (const char**)malloc(sizeof(char*) * (size_t)(nm ? nm : 1));
    if (!vp || !mp) croak("ROCm::Inference: out of memory");
    for (i = 0; i < nv; ++i) vp[i] = SvPV_nolen(*av_fetch(va, i, 0));
    for (i = 0; i < nm; ++i) mp[i] = SvPV_nolen(*av_fetch(ma, i, 0));
    p = zi_open(dit, vae, te, vp, (size_t)nv, mp, (size_t)nm);
    free(vp);
    free(mp);
    if (!p) croak("ROCm::Inference: zi_open: %s", zi_last_error());
    RETVAL = PTR2IV(p);
  OUTPUT:
    RETVAL

void
_zi_close(h)
    IV h
  CODE:
    zi_close(INT2PTR(zi_pipe_t*, h));

IV
_zi_gen_begin(h, prompt, seed, width, height, steps)
    IV h
    SV* prompt
    UV seed
    int width
    int height
    int steps
  CODE:
    /* a Z-Image-Turbo generator by stages (zimage_pipe.h): the text stage and the start noise (the seed's); NULL is an error */
    zi_gen_t* g = zi_gen_begin(INT2PTR(zi_pipe_t*, h), SvPV_nolen(prompt), height, width, steps, (unsigned long long)seed);
    if (!g) croak("ROCm::Inference: zi_gen_begin: %s", zi_last_error());
    RETVAL = PTR2IV(g);
  OUTPUT:
    RETVAL

int
_zi_gen_steps(g)
    IV g
  CODE:
    RETVAL = zi_gen_steps(INT2PTR(const zi_gen_t*, g));
  OUTPUT:
    RETVAL

int
_zi_gen_done(g)
    IV g
  CODE:
    RETVAL = zi_gen_done(INT2PTR(const zi_gen_t*, g));
  OUTPUT:
    RETVAL

void
_zi_gen_step(g)
    IV g
  CODE:
    if (zi_gen_step(INT2PTR(zi_gen_t*, g)) != 0) croak("ROCm::Inference: zi_gen_step: %s", zi_last_error());

int
_zi_gen_part(g, ms)
    IV g
    double ms
  CODE:
    /* the run in pieces: about ms milliseconds of it; 1 when the image is decoded, 0 while more is left */
    RETVAL = zi_gen_part(INT2PTR(zi_gen_t*, g), ms);
    if (RETVAL < 0) croak("ROCm::Inference: zi_gen_part: %s", zi_last_error());
  OUTPUT:
    RETVAL

double
_zi_gen_progress(g)
    IV g
  CODE:
    RETVAL = zi_gen_progress(INT2PTR(const zi_gen_t*, g));
  OUTPUT:
    RETVAL

SV*
_zi_gen_finish_png(g, width, height)
    IV g
    int width
    int height
  CODE:
    /* the decoder's 8-bit RGB once every step has run, as PNG bytes */
    unsigned char* rgb = (unsigned char*)malloc((size_t)3 * width * height);
    uint8_t* png = NULL;
    size_t n = 0;
    if (!rgb) croak("ROCm::Inference: out of memory");
    if (zi_gen_finish(INT2PTR(zi_gen_t*, g), rgb) != 0) {
        free(rgb);
        croak("ROCm::Inference: zi_gen_finish: %s", zi_last_error());
    }
    if (sd_encode_png(rgb, width, height, &png, &n) != 0) {
        free(rgb);
        croak("ROCm::Inference: sd_encode_png: %s", sd_last_error());
    }
    free(rgb);
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    sd_free_png(png);
  OUTPUT:
    RETVAL

void
_zi_gen_free(g)
    IV g
  CODE:
    zi_gen_free(INT2PTR(zi_gen_t*, g));

IV
_qi21_open(dit, vae, te, vocab, merges)
    const char* dit
    const char* vae
    const char* te
    SV* vocab
    SV* merges
  CODE:
    /* the Qwen-Image 2.1 pipeline (qwenimage21_pipe.h): the vocabulary and the merges are arrays of strings (the Qwen tokenizer.json) */
    AV* va;
    AV* ma;
    SSize_t nv, nm, i;
    const char** vp;
    const char** mp;
    qi21_pipe_t* p;
    if (!SvROK(vocab) || SvTYPE(SvRV(vocab)) != SVt_PVAV || !SvROK(merges) || SvTYPE(SvRV(merges)) != SVt_PVAV)
        croak("ROCm::Inference: _qi21_open: the vocabulary and the merges are array references");
    va = (AV*)SvRV(vocab);
    ma = (AV*)SvRV(merges);
    nv = av_len(va) + 1;
    nm = av_len(ma) + 1;
    vp = (const char**)malloc(sizeof(char*) * (size_t)(nv ? nv : 1));
    mp = (const char**)malloc(sizeof(char*) * (size_t)(nm ? nm : 1));
    if (!vp || !mp) croak("ROCm::Inference: out of memory");
    for (i = 0; i < nv; ++i) vp[i] = SvPV_nolen(*av_fetch(va, i, 0));
    for (i = 0; i < nm; ++i) mp[i] = SvPV_nolen(*av_fetch(ma, i, 0));
    p = qi21_open(dit, vae, te, vp, (size_t)nv, mp, (size_t)nm);
    free(vp);
    free(mp);
    if (!p) croak("ROCm::Inference: qi21_open: %s", qi21_last_error());
    RETVAL = PTR2IV(p);
  OUTPUT:
    RETVAL

void
_qi21_close(h)
    IV h
  CODE:
    qi21_close(INT2PTR(qi21_pipe_t*, h));

IV
_qi1_open(dit, vae, te, vocab, merges)
    const char* dit
    const char* vae
    const char* te
    SV* vocab
    SV* merges
  CODE:
    /* the Qwen-Image 1 pipeline (qwenimage1_pipe.h): the vocabulary and the merges are arrays of strings (the Qwen2.5-VL tokenizer.json) */
    AV* va;
    AV* ma;
    SSize_t nv, nm, i;
    const char** vp;
    const char** mp;
    qi1_pipe_t* p;
    if (!SvROK(vocab) || SvTYPE(SvRV(vocab)) != SVt_PVAV || !SvROK(merges) || SvTYPE(SvRV(merges)) != SVt_PVAV)
        croak("ROCm::Inference: _qi1_open: the vocabulary and the merges are array references");
    va = (AV*)SvRV(vocab);
    ma = (AV*)SvRV(merges);
    nv = av_len(va) + 1;
    nm = av_len(ma) + 1;
    vp = (const char**)malloc(sizeof(char*) * (size_t)(nv ? nv : 1));
    mp = (const char**)malloc(sizeof(char*) * (size_t)(nm ? nm : 1));
    if (!vp || !mp) croak("ROCm::Inference: out of memory");
    for (i = 0; i < nv; ++i) vp[i] = SvPV_nolen(*av_fetch(va, i, 0));
    for (i = 0; i < nm; ++i) mp[i] = SvPV_nolen(*av_fetch(ma, i, 0));
    p = qi1_open(dit, vae, te, vp, (size_t)nv, mp, (size_t)nm);
    free(vp);
    free(mp);
    if (!p) croak("ROCm::Inference: qi1_open: %s", qi1_last_error());
    RETVAL = PTR2IV(p);
  OUTPUT:
    RETVAL

void
_qi1_close(h)
    IV h
  CODE:
    qi1_close(INT2PTR(qi1_pipe_t*, h));

int
_qi1_start(h, prompt, negative, height, width, steps, cfg, seed)
    IV h
    SV* prompt
    SV* negative
    int height
    int width
    int steps
    NV cfg
    UV seed
  CODE:
    /* an image on a background thread: 0 started, 1 an image is being made; an error croaks (an option). negative: undef for " " */
    const char* neg = SV_GIVEN(negative) ? SvPV_nolen(negative) : NULL;
    int r = qi1_start(INT2PTR(qi1_pipe_t*, h), SvPV_nolen(prompt), neg, height, width, steps, (float)cfg, (unsigned long long)seed);
    if (r < 0) croak("ROCm::Inference: qi1_start: %s", qi1_last_error());
    RETVAL = r;
  OUTPUT:
    RETVAL

int
_qi1_cancel(h)
    IV h
  CODE:
    /* 1 when an image was being made (its cancel requested: it ends as failed, "cancelled"), else 0 */
    RETVAL = qi1_cancel(INT2PTR(qi1_pipe_t*, h));
  OUTPUT:
    RETVAL

void
_qi1_poll(h)
    IV h
  PPCODE:
    /* (status, step, steps, seconds): status 0 running, 1 done, -1 failed, 2 no job */
    int step = 0, steps = 0;
    double seconds = 0;
    int st = qi1_poll(INT2PTR(qi1_pipe_t*, h), &step, &steps, &seconds);
    EXTEND(SP, 4);
    mPUSHi(st);
    mPUSHi(step);
    mPUSHi(steps);
    mPUSHn(seconds);

SV*
_qi1_take(h)
    IV h
  CODE:
    /* the finished image as RGB PNG bytes (the job is cleared); a failed job croaks with its error */
    unsigned char* png = NULL;
    size_t n = 0;
    if (qi1_take(INT2PTR(qi1_pipe_t*, h), &png, &n) != 0) croak("ROCm::Inference: %s", qi1_last_error());
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    qi1_free(png);
  OUTPUT:
    RETVAL


IV
_ocr_open(shard1, shard2, vocab, merges, rows)
    const char* shard1
    const char* shard2
    SV* vocab
    SV* merges
    IV rows
  CODE:
    /* Nanonets-OCR2-3B (qwen25vl_ocr.h): the vocabulary and the merges are arrays of strings (the tokenizer.json's) */
    AV* va;
    AV* ma;
    SSize_t nv, nm, i;
    const char** vp;
    const char** mp;
    ocr_model_t* m;
    if (!SvROK(vocab) || SvTYPE(SvRV(vocab)) != SVt_PVAV || !SvROK(merges) || SvTYPE(SvRV(merges)) != SVt_PVAV)
        croak("ROCm::Inference: _ocr_open: the vocabulary and the merges are array references");
    va = (AV*)SvRV(vocab);
    ma = (AV*)SvRV(merges);
    nv = av_len(va) + 1;
    nm = av_len(ma) + 1;
    vp = (const char**)malloc(sizeof(char*) * (size_t)(nv ? nv : 1));
    mp = (const char**)malloc(sizeof(char*) * (size_t)(nm ? nm : 1));
    if (!vp || !mp) croak("ROCm::Inference: out of memory");
    for (i = 0; i < nv; ++i) vp[i] = SvPV_nolen(*av_fetch(va, i, 0));
    for (i = 0; i < nm; ++i) mp[i] = SvPV_nolen(*av_fetch(ma, i, 0));
    m = ocr_open(shard1, shard2, vp, (size_t)nv, mp, (size_t)nm, (int)rows);
    free(vp);
    free(mp);
    if (!m) croak("ROCm::Inference: ocr_open: %s", ocr_last_error());
    RETVAL = PTR2IV(m);
  OUTPUT:
    RETVAL

void
_ocr_close(h)
    IV h
  CODE:
    ocr_close(INT2PTR(ocr_model_t*, h));

int
_ocr_start(h, picture, prompt, max_new)
    IV h
    SV* picture
    SV* prompt
    IV max_new
  CODE:
    STRLEN n;
    const char* p = SvPV(picture, n);
    const char* pr = SV_GIVEN(prompt) ? SvPV_nolen(prompt) : NULL;
    int r = ocr_start(INT2PTR(ocr_model_t*, h), (const unsigned char*)p, (size_t)n, pr, (int)max_new);
    if (r < 0) croak("ROCm::Inference: ocr_start: %s", ocr_last_error());
    RETVAL = r;
  OUTPUT:
    RETVAL

int
_ocr_poll(h)
    IV h
  CODE:
    RETVAL = ocr_poll(INT2PTR(ocr_model_t*, h));
  OUTPUT:
    RETVAL

SV*
_ocr_take(h)
    IV h
  CODE:
    char* text = NULL;
    if (ocr_take(INT2PTR(ocr_model_t*, h), &text) != 0) croak("ROCm::Inference: ocr_take: %s", ocr_last_error());
    RETVAL = newSVpv(text, 0);
    SvUTF8_on(RETVAL);  /* the answer's bytes are the Qwen vocabulary's UTF-8 */
    ocr_free(text);
  OUTPUT:
    RETVAL

int
_ocr_cut(h)
    IV h
  CODE:
    RETVAL = ocr_cut(INT2PTR(ocr_model_t*, h));
  OUTPUT:
    RETVAL

void
_ocr_cancel(h)
    IV h
  CODE:
    ocr_cancel(INT2PTR(ocr_model_t*, h));

int
_qi21_start(h, prompt, height, width, steps, seed)
    IV h
    SV* prompt
    int height
    int width
    int steps
    UV seed
  CODE:
    /* an image on a background thread: 0 started, 1 an image is being made; an error croaks (an option) */
    int r = qi21_start(INT2PTR(qi21_pipe_t*, h), SvPV_nolen(prompt), height, width, steps, (unsigned long long)seed);
    if (r < 0) croak("ROCm::Inference: qi21_start: %s", qi21_last_error());
    RETVAL = r;
  OUTPUT:
    RETVAL

int
_qi21_cancel(h)
    IV h
  CODE:
    /* 1 when an image was being made (its cancel requested: it ends as failed, "cancelled"), else 0 */
    RETVAL = qi21_cancel(INT2PTR(qi21_pipe_t*, h));
  OUTPUT:
    RETVAL

int
_qi21_start_edit(h, prompt, image, resolution, steps, seed)
    IV h
    SV* prompt
    SV* image
    int resolution
    int steps
    UV seed
  CODE:
    /* an edit of the condition image (its file's bytes, copied by the library) on a background thread: 0 started, 1 an image is being
     * made; an error croaks (an option, or an image it cannot read) */
    STRLEN n = 0;
    const unsigned char* bytes = (const unsigned char*)SvPV(image, n);
    int r = qi21_start_edit(INT2PTR(qi21_pipe_t*, h), SvPV_nolen(prompt), bytes, (size_t)n, resolution, steps,
                            (unsigned long long)seed);
    if (r < 0) croak("ROCm::Inference: qi21_start_edit: %s", qi21_last_error());
    RETVAL = r;
  OUTPUT:
    RETVAL

void
_qi21_poll(h)
    IV h
  PPCODE:
    /* (status, step, steps, seconds): status 0 running, 1 done, -1 failed, 2 no job */
    int step = 0, steps = 0;
    double seconds = 0;
    int st = qi21_poll(INT2PTR(qi21_pipe_t*, h), &step, &steps, &seconds);
    EXTEND(SP, 4);
    mPUSHi(st);
    mPUSHi(step);
    mPUSHi(steps);
    mPUSHn(seconds);

SV*
_qi21_take(h)
    IV h
  CODE:
    /* the finished image as RGBA PNG bytes (the job is cleared); a failed job croaks with its error */
    unsigned char* png = NULL;
    size_t n = 0;
    if (qi21_take(INT2PTR(qi21_pipe_t*, h), &png, &n) != 0) croak("ROCm::Inference: %s", qi21_last_error());
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    qi21_free(png);
  OUTPUT:
    RETVAL

IV
_qi21_job_begin(h, prompt, width, height, steps, seed)
    IV h
    SV* prompt
    int width
    int height
    int steps
    UV seed
  CODE:
    /* an image by stages on the caller's thread: the text stage here; an error croaks */
    qi21_job_t* j = qi21_job_begin(INT2PTR(qi21_pipe_t*, h), SvPV_nolen(prompt), height, width, steps, (unsigned long long)seed);
    if (!j) croak("ROCm::Inference: qi21_job_begin: %s", qi21_last_error());
    RETVAL = PTR2IV(j);
  OUTPUT:
    RETVAL

IV
_qi21_job_begin_edit(h, prompt, image, resolution, steps, seed)
    IV h
    SV* prompt
    SV* image
    int resolution
    int steps
    UV seed
  CODE:
    /* an edit by stages: the condition image (its file's bytes) through the encoders here; an error croaks */
    STRLEN n = 0;
    const unsigned char* bytes = (const unsigned char*)SvPV(image, n);
    qi21_job_t* j = qi21_job_begin_edit(INT2PTR(qi21_pipe_t*, h), SvPV_nolen(prompt), bytes, (size_t)n, resolution, steps,
                                        (unsigned long long)seed);
    if (!j) croak("ROCm::Inference: qi21_job_begin_edit: %s", qi21_last_error());
    RETVAL = PTR2IV(j);
  OUTPUT:
    RETVAL

int
_qi21_job_steps(j)
    IV j
  CODE:
    RETVAL = qi21_job_steps(INT2PTR(const qi21_job_t*, j));
  OUTPUT:
    RETVAL

int
_qi21_job_done(j)
    IV j
  CODE:
    RETVAL = qi21_job_done(INT2PTR(const qi21_job_t*, j));
  OUTPUT:
    RETVAL

void
_qi21_job_size(j)
    IV j
  PPCODE:
    /* (width, height) of the output */
    int w = 0, h = 0;
    qi21_job_size(INT2PTR(const qi21_job_t*, j), &w, &h);
    XPUSHs(sv_2mortal(newSViv(w)));
    XPUSHs(sv_2mortal(newSViv(h)));

void
_qi21_job_step(j)
    IV j
  CODE:
    if (qi21_job_step(INT2PTR(qi21_job_t*, j)) != 0) croak("ROCm::Inference: qi21_job_step: %s", qi21_last_error());

int
_qi21_job_part(j, ms)
    IV j
    double ms
  CODE:
    /* the run in pieces: about ms milliseconds of it; 1 when the image is decoded, 0 while more is left */
    RETVAL = qi21_job_part(INT2PTR(qi21_job_t*, j), ms);
    if (RETVAL < 0) croak("ROCm::Inference: qi21_job_part: %s", qi21_last_error());
  OUTPUT:
    RETVAL

double
_qi21_job_progress(j)
    IV j
  CODE:
    RETVAL = qi21_job_progress(INT2PTR(const qi21_job_t*, j));
  OUTPUT:
    RETVAL

SV*
_qi21_job_finish_png(j)
    IV j
  CODE:
    /* the image as RGBA PNG bytes (the rest of the run first) */
    unsigned char* png = NULL;
    size_t n = 0;
    if (qi21_job_finish(INT2PTR(qi21_job_t*, j), &png, &n) != 0) croak("ROCm::Inference: qi21_job_finish: %s", qi21_last_error());
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    qi21_free(png);
  OUTPUT:
    RETVAL

void
_qi21_job_free(j)
    IV j
  CODE:
    qi21_job_free(INT2PTR(qi21_job_t*, j));

IV
_sd_gen_begin(h, prompt, seed, width, height)
    IV h
    SV* prompt
    UV seed
    int width
    int height
  CODE:
    /* an image of sd-turbo by stages: the seeded latents times the scheduler's init sigma (the endpoint's noise), then the text stage */
    sd_model_t* m = INT2PTR(sd_model_t*, h);
    const size_t nl = (size_t)4 * (height / 8) * (width / 8);
    float* lat = (float*)malloc(sizeof(float) * nl);
    float sigma = 0.0f;
    sd_gen_t* g;
    if (!lat) croak("ROCm::Inference: out of memory");
    if (sd_random_latents((uint64_t)seed, height, width, lat) != 0 || sd_init_sigma(m, &sigma) != 0) {
        free(lat);
        croak("ROCm::Inference: sd latents: %s", sd_last_error());
    }
    for (size_t i = 0; i < nl; ++i) lat[i] *= sigma;
    g = sd_gen_begin(m, SvPV_nolen(prompt), lat, height, width);
    free(lat);
    if (!g) croak("ROCm::Inference: sd_gen_begin: %s", sd_last_error());
    RETVAL = PTR2IV(g);
  OUTPUT:
    RETVAL

int
_sd_gen_steps(g)
    IV g
  CODE:
    RETVAL = sd_gen_steps(INT2PTR(const sd_gen_t*, g));
  OUTPUT:
    RETVAL

int
_sd_gen_done(g)
    IV g
  CODE:
    RETVAL = sd_gen_done(INT2PTR(const sd_gen_t*, g));
  OUTPUT:
    RETVAL

void
_sd_gen_step(g)
    IV g
  CODE:
    if (sd_gen_step(INT2PTR(sd_gen_t*, g)) != 0) croak("ROCm::Inference: sd_gen_step: %s", sd_last_error());

SV*
_sd_gen_finish_png(g, width, height)
    IV g
    int width
    int height
  CODE:
    /* the decoder's 8-bit RGB once the step has run, as PNG bytes */
    unsigned char* rgb = (unsigned char*)malloc((size_t)3 * width * height);
    uint8_t* png = NULL;
    size_t n = 0;
    if (!rgb) croak("ROCm::Inference: out of memory");
    if (sd_gen_finish(INT2PTR(sd_gen_t*, g), rgb) != 0) {
        free(rgb);
        croak("ROCm::Inference: sd_gen_finish: %s", sd_last_error());
    }
    if (sd_encode_png(rgb, width, height, &png, &n) != 0) {
        free(rgb);
        croak("ROCm::Inference: sd_encode_png: %s", sd_last_error());
    }
    free(rgb);
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    sd_free_png(png);
  OUTPUT:
    RETVAL

void
_sd_gen_free(g)
    IV g
  CODE:
    sd_gen_free(INT2PTR(sd_gen_t*, g));

IV
_t2_open(dir, ss_dec, dinov3, birefnet)
    const char* dir
    const char* ss_dec
    const char* dinov3
    SV* birefnet
  CODE:
    /* TRELLIS.2 (trellis2_api.h): the models opened and registered for the device; birefnet: a path, or undef / '' for none */
    const char* bf = SV_GIVEN(birefnet) ? SvPV_nolen(birefnet) : NULL;
    t2_pipe_t* p = t2_open(dir, ss_dec, dinov3, bf && *bf ? bf : NULL);
    if (!p) croak("ROCm::Inference: t2_open: %s", t2_last_error());
    RETVAL = PTR2IV(p);
  OUTPUT:
    RETVAL

void
_t2_close(h)
    IV h
  CODE:
    t2_close(INT2PTR(t2_pipe_t*, h));

int
_t2_has_background_removal(h)
    IV h
  CODE:
    RETVAL = t2_has_background_removal(INT2PTR(t2_pipe_t*, h));
  OUTPUT:
    RETVAL

void
_t2_set_cache_dir(h, dir)
    IV h
    SV* dir
  CODE:
    /* the stage outputs' directory for the jobs started after this; undef or '': none */
    t2_set_cache_dir(INT2PTR(t2_pipe_t*, h), SV_GIVEN(dir) ? SvPV_nolen(dir) : NULL);

int
_t2_start(h, image, resolution, seed, faces, texture_size, remove_background, format, stl_size_mm, hollow_mm, drain_mm)
    IV h
    SV* image
    int resolution
    UV seed
    int faces
    int texture_size
    int remove_background
    int format
    NV stl_size_mm
    NV hollow_mm
    NV drain_mm
  CODE:
    /* a job on a background thread: 0 started, 1 a job is running; an error croaks (the image, an option, no background removal) */
    STRLEN n;
    const char* bytes = SvPVbyte(image, n);
    int r = t2_start(INT2PTR(t2_pipe_t*, h), (const unsigned char*)bytes, (size_t)n, resolution, (unsigned long long)seed, faces,
                     texture_size, remove_background, format, (double)stl_size_mm, (double)hollow_mm, (double)drain_mm);
    if (r < 0) croak("ROCm::Inference: t2_start: %s", t2_last_error());
    RETVAL = r;
  OUTPUT:
    RETVAL

void
_t2_poll(h)
    IV h
  PPCODE:
    /* (status, stage, step, steps, seconds): status 0 running, 1 done, -1 failed, 2 no job */
    char stage[128];
    int step = 0, steps = 0;
    double seconds = 0;
    int st = t2_poll(INT2PTR(t2_pipe_t*, h), stage, sizeof stage, &step, &steps, &seconds);
    EXTEND(SP, 5);
    mPUSHi(st);
    mPUSHp(stage, strlen(stage));
    mPUSHi(step);
    mPUSHi(steps);
    mPUSHn(seconds);

int
_t2_cancel(h)
    IV h
  CODE:
    /* 1 when a job was running (its cancel requested: it ends as failed, "cancelled"), else 0 */
    RETVAL = t2_cancel(INT2PTR(t2_pipe_t*, h));
  OUTPUT:
    RETVAL

SV*
_t2_take(h)
    IV h
  CODE:
    /* the finished job's GLB bytes (the job is cleared); a failed job croaks with its error */
    unsigned char* glb = NULL;
    size_t n = 0;
    if (t2_take(INT2PTR(t2_pipe_t*, h), &glb, &n) != 0) croak("ROCm::Inference: t2_take: %s", t2_last_error());
    RETVAL = newSVpvn((const char*)glb, (STRLEN)n);
    t2_free(glb);
  OUTPUT:
    RETVAL

UV
_f2dev_registered_bytes()
  CODE:
    /* the bytes the device has registered now, of every model (flux2_dev_api.h): a load's progress */
    RETVAL = (UV)f2dev_registered_bytes();
  OUTPUT:
    RETVAL

IV
_f2dev_open_begin(dit, vae, text, tokenizer)
    const char* dit
    const char* vae
    const char* text
    const char* tokenizer
  CODE:
    /* FLUX.2 dev's open on a thread of its own (flux2_dev_api.h): poll it, then take it */
    f2dev_open_task_t* t = f2dev_open_begin(dit, vae, text, tokenizer);
    if (!t) croak("ROCm::Inference: f2dev_open_begin: %s", f2dev_last_error());
    RETVAL = PTR2IV(t);
  OUTPUT:
    RETVAL

IV
_f2dev_open_poll(task)
    IV task
  CODE:
    RETVAL = f2dev_open_poll(INT2PTR(f2dev_open_task_t*, task));
  OUTPUT:
    RETVAL

IV
_f2dev_open_take(task)
    IV task
  CODE:
    f2dev_t* d = f2dev_open_take(INT2PTR(f2dev_open_task_t*, task));
    if (!d) croak("ROCm::Inference: f2dev_open: %s", f2dev_last_error());
    RETVAL = PTR2IV(d);
  OUTPUT:
    RETVAL

IV
_f2dev_open(dit, vae, text, tokenizer)
    const char* dit
    const char* vae
    const char* text
    const char* tokenizer
  CODE:
    /* FLUX.2 dev (flux2_dev_api.h): the transformer, the VAE, the Mistral text encoder and its tokenizer.json, each registered whole */
    f2dev_t* d = f2dev_open(dit, vae, text, tokenizer);
    if (!d) croak("ROCm::Inference: f2dev_open: %s", f2dev_last_error());
    RETVAL = PTR2IV(d);
  OUTPUT:
    RETVAL

void
_f2dev_close(h)
    IV h
  CODE:
    f2dev_close(INT2PTR(f2dev_t*, h));

SV*
_f2dev_generate_png(h, prompt, seed, width, height, steps, guidance)
    IV h
    SV* prompt
    UV seed
    int width
    int height
    int steps
    NV guidance
  CODE:
    /* one image of the FLUX.2 dev pipeline, as PNG bytes */
    unsigned char* rgb = (unsigned char*)malloc((size_t)3 * width * height);
    uint8_t* png = NULL;
    size_t n = 0;
    if (!rgb) croak("ROCm::Inference: out of memory");
    if (f2dev_generate(INT2PTR(f2dev_t*, h), SvPV_nolen(prompt), height, width, steps, (float)guidance, (unsigned long long)seed, rgb) != 0) {
        free(rgb);
        croak("ROCm::Inference: f2dev_generate: %s", f2dev_last_error());
    }
    if (sd_encode_png(rgb, width, height, &png, &n) != 0) {
        free(rgb);
        croak("ROCm::Inference: sd_encode_png: %s", sd_last_error());
    }
    free(rgb);
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    sd_free_png(png);
  OUTPUT:
    RETVAL

void
_f2dev_lora_load(h, path)
    IV h
    const char* path
  CODE:
    /* the FLUX.2 dev Turbo LoRA (flux2_dev_api.h's f2dev_lora_load): mapped, its tensors registered per block as the blocks run */
    if (f2dev_lora_load(INT2PTR(f2dev_t*, h), path) != 0) croak("ROCm::Inference: f2dev_lora_load: %s", f2dev_last_error());

IV
_f2dev_job_begin_lora(h, prompt, seed, width, height, steps, guidance)
    IV h
    SV* prompt
    UV seed
    int width
    int height
    int steps
    NV guidance
  CODE:
    /* a run with the loaded LoRA on the plain recipe (flux2_dev_api.h's f2dev_job_begin_lora) */
    f2dev_job_t* j = f2dev_job_begin_lora(INT2PTR(f2dev_t*, h), SvPV_nolen(prompt), height, width, steps, (float)guidance,
                                          (unsigned long long)seed, NULL);
    if (!j) croak("ROCm::Inference: f2dev_job_begin_lora: %s", f2dev_last_error());
    RETVAL = PTR2IV(j);
  OUTPUT:
    RETVAL

IV
_f2dev_job_begin_turbo(h, prompt, seed, width, height)
    IV h
    SV* prompt
    UV seed
    int width
    int height
  CODE:
    /* the Turbo run by stages (f2dev_job_begin_turbo): 8 steps, guidance 2.5, the loaded LoRA */
    f2dev_job_t* j = f2dev_job_begin_turbo(INT2PTR(f2dev_t*, h), SvPV_nolen(prompt), height, width, (unsigned long long)seed, NULL);
    if (!j) croak("ROCm::Inference: f2dev_job_begin_turbo: %s", f2dev_last_error());
    RETVAL = PTR2IV(j);
  OUTPUT:
    RETVAL

IV
_f2dev_job_begin(h, prompt, seed, width, height, steps, guidance)
    IV h
    SV* prompt
    UV seed
    int width
    int height
    int steps
    NV guidance
  CODE:
    /* a FLUX.2 dev run by stages (flux2_dev_api.h's f2dev_job_*): the text stage now, the steps and the decode after, one by one */
    f2dev_job_t* j = f2dev_job_begin(INT2PTR(f2dev_t*, h), SvPV_nolen(prompt), height, width, steps, (float)guidance,
                                     (unsigned long long)seed, NULL);
    if (!j) croak("ROCm::Inference: f2dev_job_begin: %s", f2dev_last_error());
    RETVAL = PTR2IV(j);
  OUTPUT:
    RETVAL

IV
_f2dev_job_start(h, recipe, lora, prompt, seed, width, height, steps, guidance)
    IV h
    int recipe
    SV* lora
    SV* prompt
    UV seed
    int width
    int height
    int steps
    NV guidance
  CODE:
    /* a FLUX.2 dev job started on a thread (f2dev_job_start): the LoRA's load (recipe 1 or 2) and the text stage there; poll it,
     * then take the job. lora: the LoRA's file, or undef for recipe 0 */
    f2dev_start_t* t = f2dev_job_start(INT2PTR(f2dev_t*, h), recipe, SV_GIVEN(lora) ? SvPV_nolen(lora) : NULL, SvPV_nolen(prompt),
                                       height, width, steps, (float)guidance, (unsigned long long)seed);
    if (!t) croak("ROCm::Inference: f2dev_job_start: %s", f2dev_last_error());
    RETVAL = PTR2IV(t);
  OUTPUT:
    RETVAL

void
_f2dev_job_start_edit(h, prompt, picture, seed, width, height, steps, guidance)
    IV h
    SV* prompt
    SV* picture
    UV seed
    int width
    int height
    int steps
    NV guidance
  PPCODE:
    /* a FLUX.2 dev edit started on a thread (f2dev_job_start_edit): the picture (PNG, JPEG, GIF or WebP bytes) is decoded here; the
     * output's size as _f2_job_begin_edit's. Returns the task (as _f2dev_job_start's), the output's width and its height */
    STRLEN len = 0;
    const char* bytes = SvPVbyte(picture, len);
    unsigned char* rgb = NULL;
    int rw = 0, rh = 0, ow = 0, oh = 0, rc = 0;
    f2dev_start_t* t = NULL;
    if (image_decode_rgb((const unsigned char*)bytes, (size_t)len, &rgb, &rw, &rh) != 0) croak("ROCm::Inference: cannot decode the image");
    if (width > 0 && height > 0) rc = f2_edit_size_within(rh, rw, height, width, &oh, &ow);
    else rc = f2_edit_size(rh, rw, &oh, &ow);
    if (rc != 0) {
        image_free(rgb);
        croak("ROCm::Inference: f2_edit_size: %s", f2_last_error());
    }
    t = f2dev_job_start_edit(INT2PTR(f2dev_t*, h), SvPV_nolen(prompt), rgb, rh, rw, oh, ow, steps, (float)guidance, (unsigned long long)seed);
    image_free(rgb);
    if (!t) croak("ROCm::Inference: f2dev_job_start_edit: %s", f2dev_last_error());
    EXTEND(SP, 3);
    PUSHs(sv_2mortal(newSViv(PTR2IV(t))));
    PUSHs(sv_2mortal(newSViv(ow)));
    PUSHs(sv_2mortal(newSViv(oh)));

int
_f2dev_start_poll(task, wait_ms)
    IV task
    int wait_ms
  CODE:
    RETVAL = f2dev_start_poll(INT2PTR(f2dev_start_t*, task), wait_ms);
  OUTPUT:
    RETVAL

IV
_f2dev_start_take(task)
    IV task
  CODE:
    f2dev_job_t* j = f2dev_start_take(INT2PTR(f2dev_start_t*, task));
    if (!j) croak("ROCm::Inference: %s", f2dev_last_error());
    RETVAL = PTR2IV(j);
  OUTPUT:
    RETVAL

int
_f2dev_job_steps(j)
    IV j
  CODE:
    RETVAL = f2dev_job_steps(INT2PTR(const f2dev_job_t*, j));
  OUTPUT:
    RETVAL

int
_f2dev_job_done(j)
    IV j
  CODE:
    RETVAL = f2dev_job_done(INT2PTR(const f2dev_job_t*, j));
  OUTPUT:
    RETVAL

void
_f2dev_job_step(j)
    IV j
  CODE:
    if (f2dev_job_step(INT2PTR(f2dev_job_t*, j)) != 0) croak("ROCm::Inference: f2dev_job_step: %s", f2dev_last_error());

int
_f2dev_job_part(j, ms)
    IV j
    double ms
  CODE:
    /* the run in pieces: about ms milliseconds of it; 1 when the image is decoded, 0 while more is left */
    RETVAL = f2dev_job_part(INT2PTR(f2dev_job_t*, j), ms);
    if (RETVAL < 0) croak("ROCm::Inference: f2dev_job_part: %s", f2dev_last_error());
  OUTPUT:
    RETVAL

double
_f2dev_job_progress(j)
    IV j
  CODE:
    RETVAL = f2dev_job_progress(INT2PTR(const f2dev_job_t*, j));
  OUTPUT:
    RETVAL

SV*
_f2dev_job_finish_png(j, width, height)
    IV j
    int width
    int height
  CODE:
    /* the decode of a finished run (every step run) as PNG bytes */
    unsigned char* rgb = (unsigned char*)malloc((size_t)3 * width * height);
    uint8_t* png = NULL;
    size_t n = 0;
    if (!rgb) croak("ROCm::Inference: out of memory");
    if (f2dev_job_finish(INT2PTR(f2dev_job_t*, j), rgb) != 0) {
        free(rgb);
        croak("ROCm::Inference: f2dev_job_finish: %s", f2dev_last_error());
    }
    if (sd_encode_png(rgb, width, height, &png, &n) != 0) {
        free(rgb);
        croak("ROCm::Inference: sd_encode_png: %s", sd_last_error());
    }
    free(rgb);
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    sd_free_png(png);
  OUTPUT:
    RETVAL

void
_f2dev_job_free(j)
    IV j
  CODE:
    f2dev_job_free(INT2PTR(f2dev_job_t*, j));

IV
_f2_job_begin(h, prompt, seed, width, height, steps)
    IV h
    SV* prompt
    UV seed
    int width
    int height
    int steps
  CODE:
    /* a FLUX.2 klein run by stages (flux2_api.h's f2_job_*) */
    f2_job_t* j = f2_job_begin(INT2PTR(f2_pipe_t*, h), SvPV_nolen(prompt), height, width, steps, (unsigned long long)seed, NULL);
    if (!j) croak("ROCm::Inference: f2_job_begin: %s", f2_last_error());
    RETVAL = PTR2IV(j);
  OUTPUT:
    RETVAL

void
_f2_job_begin_edit(h, prompt, picture, seed, width, height, steps)
    IV h
    SV* prompt
    SV* picture
    UV seed
    int width
    int height
    int steps
  PPCODE:
    /* a FLUX.2 klein edit by stages: the picture (PNG, JPEG, GIF or WebP bytes) is decoded here. Its output is the picture's shape at the
     * pixel budget width x height, or, with width or height 0, the picture's own edit size (diffusers' default). Returns the job, its
     * width and its height */
    STRLEN len = 0;
    const char* bytes = SvPVbyte(picture, len);
    unsigned char* rgb = NULL;
    int rw = 0, rh = 0, ow = 0, oh = 0, rc = 0;
    f2_job_t* j = NULL;
    if (image_decode_rgb((const unsigned char*)bytes, (size_t)len, &rgb, &rw, &rh) != 0) croak("ROCm::Inference: cannot decode the image");
    if (width > 0 && height > 0) rc = f2_edit_size_within(rh, rw, height, width, &oh, &ow);
    else rc = f2_edit_size(rh, rw, &oh, &ow);
    if (rc != 0) {
        image_free(rgb);
        croak("ROCm::Inference: f2_edit_size: %s", f2_last_error());
    }
    j = f2_job_begin_edit(INT2PTR(f2_pipe_t*, h), SvPV_nolen(prompt), rgb, rh, rw, oh, ow, steps, (unsigned long long)seed, NULL);
    image_free(rgb);
    if (!j) croak("ROCm::Inference: f2_job_begin_edit: %s", f2_last_error());
    EXTEND(SP, 3);
    PUSHs(sv_2mortal(newSViv(PTR2IV(j))));
    PUSHs(sv_2mortal(newSViv(ow)));
    PUSHs(sv_2mortal(newSViv(oh)));

int
_f2_job_steps(j)
    IV j
  CODE:
    RETVAL = f2_job_steps(INT2PTR(const f2_job_t*, j));
  OUTPUT:
    RETVAL

int
_f2_job_done(j)
    IV j
  CODE:
    RETVAL = f2_job_done(INT2PTR(const f2_job_t*, j));
  OUTPUT:
    RETVAL

void
_f2_job_step(j)
    IV j
  CODE:
    if (f2_job_step(INT2PTR(f2_job_t*, j)) != 0) croak("ROCm::Inference: f2_job_step: %s", f2_last_error());

int
_f2_job_part(j, ms)
    IV j
    double ms
  CODE:
    /* the run in pieces: about ms milliseconds of it; 1 when the image is decoded, 0 while more is left */
    RETVAL = f2_job_part(INT2PTR(f2_job_t*, j), ms);
    if (RETVAL < 0) croak("ROCm::Inference: f2_job_part: %s", f2_last_error());
  OUTPUT:
    RETVAL

double
_f2_job_progress(j)
    IV j
  CODE:
    RETVAL = f2_job_progress(INT2PTR(const f2_job_t*, j));
  OUTPUT:
    RETVAL

SV*
_f2_job_finish_png(j, width, height)
    IV j
    int width
    int height
  CODE:
    unsigned char* rgb = (unsigned char*)malloc((size_t)3 * width * height);
    uint8_t* png = NULL;
    size_t n = 0;
    if (!rgb) croak("ROCm::Inference: out of memory");
    if (f2_job_finish(INT2PTR(f2_job_t*, j), rgb) != 0) {
        free(rgb);
        croak("ROCm::Inference: f2_job_finish: %s", f2_last_error());
    }
    if (sd_encode_png(rgb, width, height, &png, &n) != 0) {
        free(rgb);
        croak("ROCm::Inference: sd_encode_png: %s", sd_last_error());
    }
    free(rgb);
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    sd_free_png(png);
  OUTPUT:
    RETVAL

void
_f2_job_free(j)
    IV j
  CODE:
    f2_job_free(INT2PTR(f2_job_t*, j));

IV
_f2_text_open(te)
    const char* te
  CODE:
    /* the FLUX.2 text encoder (flux2_api.h): one Qwen3 file or a sharded set's index, registered once; shared by the pipelines */
    f2_text_t* t = f2_text_open(te);
    if (!t) croak("ROCm::Inference: f2_text_open: %s", f2_last_error());
    RETVAL = PTR2IV(t);
  OUTPUT:
    RETVAL

void
_f2_text_close(h)
    IV h
  CODE:
    f2_text_close(INT2PTR(f2_text_t*, h));

IV
_f2_open(dit, vae, text, vocab, merges, window)
    const char* dit
    const char* vae
    IV text
    SV* vocab
    SV* merges
    int window
  CODE:
    /* the FLUX.2 klein pipeline (flux2_api.h): the vocabulary and the merges are arrays of strings (the Qwen3 tokenizer.json) */
    AV* va;
    AV* ma;
    SSize_t nv, nm, i;
    const char** vp;
    const char** mp;
    f2_pipe_t* p;
    if (!SvROK(vocab) || SvTYPE(SvRV(vocab)) != SVt_PVAV || !SvROK(merges) || SvTYPE(SvRV(merges)) != SVt_PVAV)
        croak("ROCm::Inference: _f2_open: the vocabulary and the merges are array references");
    va = (AV*)SvRV(vocab);
    ma = (AV*)SvRV(merges);
    nv = av_len(va) + 1;
    nm = av_len(ma) + 1;
    vp = (const char**)malloc(sizeof(char*) * (size_t)(nv ? nv : 1));
    mp = (const char**)malloc(sizeof(char*) * (size_t)(nm ? nm : 1));
    if (!vp || !mp) croak("ROCm::Inference: out of memory");
    for (i = 0; i < nv; ++i) vp[i] = SvPV_nolen(*av_fetch(va, i, 0));
    for (i = 0; i < nm; ++i) mp[i] = SvPV_nolen(*av_fetch(ma, i, 0));
    p = f2_open(dit, vae, INT2PTR(f2_text_t*, text), vp, (size_t)nv, mp, (size_t)nm, window);
    free(vp);
    free(mp);
    if (!p) croak("ROCm::Inference: f2_open: %s", f2_last_error());
    RETVAL = PTR2IV(p);
  OUTPUT:
    RETVAL

void
_f2_close(h)
    IV h
  CODE:
    f2_close(INT2PTR(f2_pipe_t*, h));

SV*
_f2_generate_png(h, prompt, seed, width, height, steps)
    IV h
    SV* prompt
    UV seed
    int width
    int height
    int steps
  CODE:
    /* one image of the FLUX.2 klein pipeline, as PNG bytes */
    unsigned char* rgb = (unsigned char*)malloc((size_t)3 * width * height);
    uint8_t* png = NULL;
    size_t n = 0;
    if (!rgb) croak("ROCm::Inference: out of memory");
    if (f2_generate_steps(INT2PTR(f2_pipe_t*, h), SvPV_nolen(prompt), height, width, steps, (unsigned long long)seed, rgb) != 0) {
        free(rgb);
        croak("ROCm::Inference: f2_generate: %s", f2_last_error());
    }
    if (sd_encode_png(rgb, width, height, &png, &n) != 0) {
        free(rgb);
        croak("ROCm::Inference: sd_encode_png: %s", sd_last_error());
    }
    free(rgb);
    RETVAL = newSVpvn((const char*)png, (STRLEN)n);
    sd_free_png(png);
  OUTPUT:
    RETVAL

int
health_start(dir = &PL_sv_undef)
    SV* dir
  CODE:
    /* the sampler's thread: the records saved in DIR (undef: memory only); croaks with the library's reason when it cannot start */
    char err[512] = "";
    const char* d = SV_GIVEN(dir) ? SvPVbyte_nolen(dir) : NULL;
    if (inference_health_start(d, err, sizeof err) != 0)
        croak("health_start: %s", err[0] ? err : "failed");
    RETVAL = 1;
  OUTPUT:
    RETVAL

void
health_stop()
  CODE:
    /* a clean stop: the sampler writes its stop line and joins */
    inference_health_stop();

void
health_activity(text)
    SV* text
  CODE:
    /* what the server does now (at most 120 bytes; the library cuts it); "" when idle. Cheap: callable any time */
    STRLEN len;
    const char* p = SvPVbyte(text, len);
    char* buf = (char*)malloc(len + 1);
    if (!buf) croak("health_activity: out of memory");
    memcpy(buf, p, len);
    buf[len] = 0;
    inference_health_activity(buf);
    free(buf);

SV*
health_now()
  CODE:
    /* the last sample and the sampler's state (GET /v1/health/now), as JSON bytes; undef when it cannot be read */
    char* s = inference_health_now_json();
    if (!s) XSRETURN_UNDEF;
    RETVAL = newSVpv(s, 0);
    inference_health_free(s);
  OUTPUT:
    RETVAL

SV*
health_history(since, until, step, max)
    double since
    double until
    double step
    int max
  CODE:
    /* the records from SINCE to UNTIL (GET /v1/health/history): raw when STEP is 0, else buckets of STEP seconds, at most MAX rows */
    char* s = inference_health_history_json(since, until, step, max);
    if (!s) XSRETURN_UNDEF;
    RETVAL = newSVpv(s, 0);
    inference_health_free(s);
  OUTPUT:
    RETVAL

SV*
health_crashes()
  CODE:
    /* the crashes kept, newest first (GET /v1/health/crashes), as JSON bytes */
    char* s = inference_health_crashes_json();
    if (!s) XSRETURN_UNDEF;
    RETVAL = newSVpv(s, 0);
    inference_health_free(s);
  OUTPUT:
    RETVAL
