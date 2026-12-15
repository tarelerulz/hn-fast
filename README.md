# hn-fast: fast text-to-speech for the Raspberry Pi 4 / 400

A fast CPU build of the **sanoTTS heart-nano** text-to-speech voice for 64-bit ARM, tuned for the Cortex-A72 (Raspberry Pi 4 / 400).
It reads the same model files and takes the same command line as `audiocpp_cli`, and writes the same speech (raw output differs by at most 1 LSB).

On a Raspberry Pi 400 (4 cores, CPU only, original heart-nano model) it is **1.9-2.5x faster than upstream audio.cpp main as of 2026-11-25** (`94d78026`) for one-shot runs on 4 threads;
measured with [tts-bench](https://github.com/tarelerulz/tts-bench): a 42.6 s email-length text takes 162 ms instead of 411 ms.
(Against an older Sep 2026 audio.cpp build the gap was 2.2-4.2x; upstream has since improved.)
**audio.cpp has merged more sanoTTS speed-ups after that commit, so the gap with today's version is smaller.** On a text of about 92 minutes of speech (3 threads, 2026-11-27, builds containing the then-pending long-text fixes) the two were about tied: audio.cpp 17468 ms, hn-fast 17599 ms. Short texts have not been re-measured with tts-bench against today's version.
Please run that benchmark on your own hardware and send the JSON back.

## What it does differently (all FP32, no quantization)
- espeak voice is set once at startup instead of for every punctuation chunk.
- NEON duration / acoustic front end with packed weights and fused SiLU.
- 8x12 NEON matrix kernels (zero register spills on A72), fused ConvNeXt block that stays in L1.
- Fused final head + exp/sincos + radix-8x8x8 4-frame NEON inverse FFT; direct NEON overlap-add and DC filter.
- Persistent worker thread pool (no thread creation per request), optional `--finish` post-processing in NEON, direct int16 WAV output.
- `--serve SOCKET` keeps the model loaded (Unix socket; request = `text\0out.wav\0words.json[\0finish]`).

## Build
hn-fast links against audio.cpp (Apache-2.0, https://github.com/0xShug0/audio.cpp) and needs a few small hooks in its sanotts code:
```
git clone https://github.com/0xShug0/audio.cpp && cd audio.cpp
git checkout ff1bcc45                      # the commit this was built and tested against
git apply /path/to/hn-fast/patches/audio.cpp-hn-fast-hooks.patch
# build audio.cpp as usual (cmake, Release) so build/libengine_runtime.a and the ggml libs exist
cd /path/to/hn-fast && make AUDIOCPP=/path/to/audio.cpp
```
Run it exactly like `audiocpp_cli --task tts --family sanotts --model <sanoTTS-heart-nano-GGUF> --session-option sanotts.espeak_library_path=... --session-option sanotts.espeak_data_path=... --text "..." --out out.wav`.
Use `--threads N` (default 3). Other ARM cores: pass `CPUFLAG=-mcpu=native`; kernels were tuned only on Cortex-A72.

## Status / honesty
- Tested: Raspberry Pi 400, heart-nano model, CPU path. Not tested: other boards, the heart (large) voice, other audio.cpp commits.
- The experimental Vulkan/GPU stages of the original project are not included here; `hn_fast.cpp` still contains optional GPU hooks that stay off unless `HNFAST_GPU_PLAN` is set.
- `host_copy.h` and `noise_copy.h` are copied from audio.cpp's sanotts code (Apache-2.0).

License: Apache-2.0 (same as audio.cpp). The sanoTTS model has its own license; check it before redistributing.

## Related projects

More from [tarelerulz](https://github.com/tarelerulz) (offline speech and AI on the Raspberry Pi 400):

- [heart-tts](https://github.com/tarelerulz/heart-tts): fast offline Read Aloud text-to-speech for the Raspberry Pi
- [tts-bench](https://github.com/tarelerulz/tts-bench): repeatable speed test for command-line text-to-speech engines
- [pi400-ai-notes](https://github.com/tarelerulz/pi400-ai-notes): measured results for local speech, text-to-speech and LLMs on a Pi 400
- [oido](https://github.com/tarelerulz/oido): offline speech-to-text for the Raspberry Pi 400 and Android phones
