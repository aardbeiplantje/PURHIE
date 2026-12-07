#!/usr/bin/env python3
"""Reference transcripts and stage dumps for NVIDIA Nemotron speech streaming (English, cache-aware FastConformer RNN-T),
from the checkpoint's own Transformers implementation (AutoModelForRNNT, transformers >= 5.13). PLAN.md item 22, L0.

  tools/nemotron_oracle.py <checkpoint-dir> <clip.wav> <out-dir>

<out-dir> receives:
  offline.json          the transcript of the whole clip, decoded in one pass
  stream_r<R>.json      for each right context R in 0, 1, 6, 13 (80 ms frames): the text pieces the streamer yields, in
                        order, and the joined text (the partial hypotheses a live client would show)
  mel.npy               the input features of the whole clip, [frames, mel bins] (the engine's front end is checked against it)
  encoder.npy           the encoder's output for the whole clip, [frames, hidden] (when the model exposes its encoder)

CPU only: the desktop shares the GPU with the engine. The clip must be 16 kHz mono."""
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

torch.set_num_threads(max(1, os.cpu_count() or 1))
processor = AutoProcessor.from_pretrained(ckpt)
model = AutoModelForRNNT.from_pretrained(ckpt, dtype=torch.float32, device_map="cpu").eval()
rate = processor.feature_extractor.sampling_rate

audio, sr = sf.read(clip, dtype="float32")
if audio.ndim != 1 or sr != rate:
    sys.exit(f"{clip}: need {rate} Hz mono, got {sr} Hz with shape {audio.shape}")


def dump(name, obj):
    with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


# 1. the whole clip in one pass
with torch.inference_mode():
    inputs = processor(audio, sampling_rate=rate, return_tensors="pt")
    inputs = inputs.to(model.device, dtype=model.dtype)
    np.save(os.path.join(out, "mel.npy"), inputs.input_features[0].float().cpu().numpy())
    try:
        enc = model.get_encoder()(inputs.input_features).last_hidden_state
        np.save(os.path.join(out, "encoder.npy"), enc[0].float().cpu().numpy())
    except Exception as err:  # the encoder's call differs by Transformers version; the transcript still matters
        print(f"encoder.npy not written: {err}", file=sys.stderr)
    output = model.generate(**inputs, return_dict_in_generate=True)
    text = processor.decode(output.sequences, skip_special_tokens=True)
dump("offline.json", {"clip": os.path.basename(clip), "text": text})
print("offline:", text)

# 2. the streamed transcript at each right context (README: the first chunk, then chunks of the configured size)
for right in (0, 1, 6, 13):
    processor.set_num_lookahead_tokens(right)
    print(f"right context {right}: streaming latency {processor.streaming_latency_ms} ms")
    first = processor(
        audio[: processor.num_samples_first_audio_chunk], sampling_rate=rate, is_streaming=True,
        is_first_audio_chunk=True, return_tensors="pt",
    ).to(model.device, dtype=model.dtype)

    def features():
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
                              return_tensors="pt").to(model.device, dtype=model.dtype)
            yield piece.input_features
            if end >= audio.shape[0]:
                break
            mel_idx += processor.num_mel_frames_per_audio_chunk
            start = mel_idx * hop - n_fft // 2

    streamer = TextIteratorStreamer(processor.tokenizer, skip_special_tokens=True)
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
    dump(f"stream_r{right}.json", {"right_context_frames": right, "pieces": pieces, "text": "".join(pieces)})
    print(f"  final: {''.join(pieces)}")
