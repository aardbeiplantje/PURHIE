#!/usr/bin/env python3
"""Reference transcripts and stage dumps for NVIDIA Nemotron speech streaming (English, cache-aware FastConformer RNN-T),
from the checkpoint's own Transformers implementation (AutoModelForRNNT, transformers >= 5.13). PLAN.md item 22, L0.

  tools/nemotron_oracle.py <checkpoint-dir> <clip.wav> <out-dir>

<out-dir> receives:
  offline.json          the transcript of the whole clip, decoded in one pass
  stream_r<R>.json      for each right context R (80 ms frames): the text pieces the streamer yields, in order; the token
                        ids the streamed generate hands it ("ids", blanks included); and "text", the decode of those ids
                        (the partial hypotheses a live client would show). The streamer's own joined pieces ("streamer_text")
                        can drop a letter (HF's incremental decode streamed "middle" as "midle"), so the text is not theirs.
  mel.npy               the input features of the whole clip, [frames, mel bins] (the engine's front end is checked against it)
  encoder.npy           the encoder's output for the whole clip, [frames, hidden] (when the model exposes its encoder)
  chunks_r<R>/          for each right context: mel_000.npy, mel_001.npy, ... the input features of each streamed chunk
                        ([frames, mel bins]) and enc_000.npy, enc_001.npy, ... the encoder's output for it
                        ([frames, hidden]), as the engine's per-chunk check compares them

CPU only: the desktop shares the GPU with the engine. The clip must be 16 kHz mono.

The 40-locale successor (nvidia/nemotron-3.5-asr-streaming-0.6b, PLAN.md item 22) is conditioned on a language: NEMO_LANG
(a locale such as en-US, or auto) is passed to the processor. NEMO_RIGHT lists its right contexts (default "0 1 6 13"; the
successor's are "0 3 6 13"). Unset, both are the English model's, as before."""
import json
import os
import sys
from threading import Thread

import numpy as np

if len(sys.argv) != 4:
    sys.exit(__doc__)
ckpt, clip, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForRNNT, AutoProcessor, TextIteratorStreamer  # noqa: E402


class IdStreamer(TextIteratorStreamer):
    """The streamer, and the ids it is handed (each decoder step's token, blanks included)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ids = []

    def put(self, value):
        self.ids.extend(value.reshape(-1).tolist())
        return super().put(value)

torch.set_num_threads(max(1, os.cpu_count() or 1))
processor = AutoProcessor.from_pretrained(ckpt)
model = AutoModelForRNNT.from_pretrained(ckpt, dtype=torch.float32, device_map="cpu").eval()
rate = processor.feature_extractor.sampling_rate
lang = os.environ.get("NEMO_LANG")  # the successor's language prompt; unset for the English model
lang_kw = {"language": lang} if lang else {}
rights = [int(r) for r in os.environ.get("NEMO_RIGHT", "0 1 6 13").split()]

audio, sr = sf.read(clip, dtype="float32")
if audio.ndim != 1 or sr != rate:
    sys.exit(f"{clip}: need {rate} Hz mono, got {sr} Hz with shape {audio.shape}")


def dump(name, obj):
    with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


# 1. the whole clip in one pass
with torch.inference_mode():
    inputs = processor(audio, sampling_rate=rate, return_tensors="pt", **lang_kw)
    inputs = inputs.to(model.device, dtype=model.dtype)
    np.save(os.path.join(out, "mel.npy"), inputs.input_features[0].float().cpu().numpy())
    try:
        enc = model.get_encoder()(inputs.input_features).last_hidden_state
        np.save(os.path.join(out, "encoder.npy"), enc[0].float().cpu().numpy())
    except Exception as err:  # the encoder's call differs by Transformers version; the transcript still matters
        print(f"encoder.npy not written: {err}", file=sys.stderr)
    try:  # the successor's fused features: the prompt projector's output through encoder_projector ([frames, 640])
        if "prompt_ids" in inputs:
            fused = model.get_audio_features(
                input_features=inputs.input_features, prompt_ids=inputs["prompt_ids"].long()).pooler_output
            np.save(os.path.join(out, "fused.npy"), fused[0].float().cpu().numpy())
            print("prompt id:", int(inputs["prompt_ids"][0]))
    except Exception as err:
        print(f"fused.npy not written: {err}", file=sys.stderr)
    output = model.generate(**inputs, return_dict_in_generate=True)
    text = processor.decode(output.sequences, skip_special_tokens=True)
dump("offline.json", {"clip": os.path.basename(clip), "text": text})
print("offline:", text)

# 2. the streamed transcript at each right context (README: the first chunk, then chunks of the configured size)
# every encoder call of a stream (one per chunk) is captured with its input features, for the engine's per-chunk check
encoder_outputs, chunk_mels = [], []
model.get_encoder().register_forward_hook(
    lambda module, args, output: encoder_outputs.append(output.last_hidden_state[0].float().cpu().numpy()))
for right in rights:
    processor.set_num_lookahead_tokens(right)
    print(f"right context {right}: streaming latency {processor.streaming_latency_ms} ms")
    first = processor(
        audio[: processor.num_samples_first_audio_chunk], sampling_rate=rate, is_streaming=True,
        is_first_audio_chunk=True, return_tensors="pt", **lang_kw,
    ).to(model.device, dtype=model.dtype)
    encoder_outputs.clear()
    chunk_mels.clear()

    def features():
        chunk_mels.append(first.input_features[0, : processor.num_mel_frames_first_audio_chunk].float().cpu().numpy())
        yield first.input_features[:, : processor.num_mel_frames_first_audio_chunk, :]
        mel_idx = processor.num_mel_frames_first_audio_chunk
        hop, n_fft = processor.feature_extractor.hop_length, processor.feature_extractor.n_fft
        start = mel_idx * hop - n_fft // 2
        while True:
            end = start + processor.num_samples_per_audio_chunk
            # a window outside the clip is zero-padded: before its start (right context 0: the first frame's window
            # reaches back n_fft // 2 samples, as the centred STFT pads) and after its end (the last window, so the
            # final words get their right context, as an end of stream sends it)
            chunk = np.zeros(end - start, dtype=audio.dtype)
            lo, hi = max(start, 0), min(end, audio.shape[0])
            chunk[lo - start:hi - start] = audio[lo:hi]
            piece = processor(chunk, sampling_rate=rate, is_streaming=True, is_first_audio_chunk=False,
                              return_tensors="pt", **lang_kw).to(model.device, dtype=model.dtype)
            chunk_mels.append(piece.input_features[0].float().cpu().numpy())
            yield piece.input_features
            if end >= audio.shape[0]:
                break
            mel_idx += processor.num_mel_frames_per_audio_chunk
            start = mel_idx * hop - n_fft // 2

    streamer = IdStreamer(processor.tokenizer, skip_special_tokens=True)
    kwargs = {**first, "input_features": features(), "streamer": streamer}
    errors = []

    def run():  # a failure ends the stream, so the reader below does not wait for it forever
        try:
            model.generate(**kwargs)
        except Exception as err:
            errors.append(err)
        finally:
            streamer.end()

    thread = Thread(target=run)
    thread.start()
    pieces = [piece for piece in streamer]
    thread.join()
    if errors:
        sys.exit(f"right context {right}: generate failed: {errors[0]!r}")
    ids = streamer.ids
    text = processor.decode(ids, skip_special_tokens=True)
    dump(f"stream_r{right}.json", {"right_context_frames": right, "pieces": pieces, "ids": ids, "text": text,
                                   "streamer_text": "".join(pieces)})
    if text != "".join(pieces):
        print(f"  (the streamer's joined text differs from the decode of its ids: {''.join(pieces)!r})")
    chunk_dir = os.path.join(out, f"chunks_r{right}")
    os.makedirs(chunk_dir, exist_ok=True)
    for i, m in enumerate(chunk_mels):
        np.save(os.path.join(chunk_dir, f"mel_{i:03d}.npy"), m.astype(np.float32))
    for i, e in enumerate(encoder_outputs):
        np.save(os.path.join(chunk_dir, f"enc_{i:03d}.npy"), e.astype(np.float32))
    print(f"  final: {''.join(pieces)}; {len(chunk_mels)} chunks, {len(encoder_outputs)} encoder calls")
