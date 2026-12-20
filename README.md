# AI Transcriber

Batch audio/video transcription via the [gpu-broker](/opt/brain/src/gpu-broker/)-managed whisperx-server container. No local whisperx, torch, or CUDA install required — the script POSTs each file to the broker's `/transcribe` endpoint and writes the standard 5 output formats from the response.

## Layout

```
transcribe_via_broker.py     client: acquire the transcribe role, POST each file (path or --upload), write 5 output formats
whisper-batch-transcribe.sh  same-host dispatcher (GPU host, path mode) → transcribe_via_broker.py
transcribe_remote.sh         other-host dispatcher: opens its own SSH tunnel, then --upload
requirements.txt             requests (the only dependency)
```

Everything model-side (whisperx large-v3, float16, pyannote, CUDA 12.8, batch_size) lives in the broker's `whisperx-server` image and `config/roles.yaml`; the client never touches the GPU.

## Requirements

- A reachable gpu-broker: same host (`127.0.0.1:8090`), or over an SSH tunnel that also forwards the worker port 8083 (`transcribe_remote.sh` opens one; MIKASA's `gpu-broker-tunnel@<host>` units forward both).
- Python with `requests`, and a gpu-broker checkout for its client (`GPU_BROKER_SRC`, default `/opt/brain/src/gpu-broker`).
- `ffmpeg` on the client for `--upload` (it extracts the audio track). Path mode needs none.
- No CUDA, torch or `HF_TOKEN` host-side; `HF_TOKEN` lives in the broker container's env.

## Provisioning the venv (one-time)

```bash
python3 -m venv /opt/fast/venvs/ai-transcriber
/opt/fast/venvs/ai-transcriber/bin/pip install -r /opt/brain/src/ai-transcriber/requirements.txt
```

## Usage

```bash
./whisper-batch-transcribe.sh [options] <input_folder> [model_size] [language] [extension_filter] [diarize]
```

Same CLI contract as the legacy bash script — the `/transcribe` skill keeps working without changes.

### Options

| Option | Description |
|--------|-------------|
| `-o`, `--output-dir <path>` | Custom output directory (default: auto-generated in script dir) |

### Parameters

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| input_folder | path | required | Folder containing media files (subfolders included) |
| model_size | (any of the legacy names) | large-v3 | **Ignored** — broker pins large-v3 server-side via image; a different value logs a WARN |
| language | en, es, auto | auto | `auto` detects **one** language for the whole file; `multi` is a legacy alias for it. See § Language handling |
| extension_filter | file extension (e.g. m4v) | all | Process only files with this extension (use "" to skip) |
| diarize | true, false | false | Enable speaker diarization (requires HF_TOKEN on broker container) |

### Examples

```bash
# English content
./whisper-batch-transcribe.sh ~/Videos/lectures small en

# Spanish content
./whisper-batch-transcribe.sh ~/Videos/spanish medium es

# Unknown language (auto-detects ONE language per file; not a mixed-language mode)
./whisper-batch-transcribe.sh ~/Videos/mixed large-v3 auto

# Process only .m4v files
./whisper-batch-transcribe.sh ~/Videos/meetings medium auto m4v

# English with speaker diarization
./whisper-batch-transcribe.sh ~/Videos/interviews medium en "" true

# Custom output directory
./whisper-batch-transcribe.sh -o ~/my-transcripts ~/Videos/lectures medium en
```

### From another host (`transcribe_remote.sh`)

On a machine without the GPU (COLETTE), run `./transcribe_remote.sh` with the same arguments. It opens an SSH tunnel to the GPU host's broker (8090) and worker (8083), streams each file's audio track to `/transcribe_upload`, and writes outputs locally; nothing is written on the GPU host. Needs 127.0.0.1:8090 and :8083 free locally, a gpu-broker checkout for its client (`GPU_BROKER_SRC`, default `/opt/brain/src/gpu-broker`), and `python3` with `requests`. **Routing by duration (2026-12-20):** with `TRANSCRIBE_GPU_HOST` unset, the script sums the audio still to transcribe (`transcribe_via_broker.py --pending-seconds`: files without a `.txt` yet) and sends up to 30 min (`TRANSCRIBE_MIKASA_MAX_MIN`) to MIKASA, longer to Scully, falling back to SASHA if Scully does not wake. The 30 min is the energy break-even: a wake costs ~2–4 Wh, after which the big cards are cheaper per audio minute (brain vault `self-hosted-brain-sovereignty/context/transcription-energy-per-host-2026-12.md`, two of whose wall draws are still estimates). Setting `TRANSCRIBE_GPU_HOST` pins the host: the default target when it is which is always on and transcribes on its T1000 (17.5-min meeting, large-v3 int8 + diarization: 219 s wall, ~4.8x realtime) or forwards to whichever big card its `gpu_job.sh` has switched to, so the wake/power logic below never fires on the default route. Set it to `scully` or `sasha` to target a big card directly (~35x realtime on the 3090). One caveat: on the T1000, acquiring transcribe evicts embed/rerank, so a transcription during MIKASA's 02:00 nightly ingest would interrupt it, and RAG searches fall back to the CPU while a transcription runs. If that host does not answer ssh, the script wakes it with `~/bin/wake --wait` (WoL; copy MIKASA's `~/bin/wake` to a new client) and powers it off on exit, success or failure, unless it was already up, another client still holds a broker handle, or `TRANSCRIBE_KEEP_ON=1`. First real run 2026-10-30: 31m17s four-speaker meeting, diarized, ~54 s wall on the 3090 (~35x realtime, half of it diarization).

**Power lease, for several runs against one boot.** Waking costs ~40 s and the poweroff takes the worker container and its resident weights with it, so back-to-back runs each paid that ~40 s plus ~13 s of cold start. Measured 2026-11-05 transcribing one 27-minute meeting twice (auto-detect, then forced `en`): 51 s and 58 s wall for 19 s of real transcription either time, and two cold starts identical to the millisecond.

Set `TRANSCRIBE_KEEP_ON=1` on the first run of a chain and `TRANSCRIBE_RELEASE=1` on the last; runs in between need neither flag.

```bash
TRANSCRIBE_KEEP_ON=1 ./transcribe_remote.sh -o out/auto  in/ m auto "" true
TRANSCRIBE_RELEASE=1 ./transcribe_remote.sh -o out/en    in/ m en   "" true
```

The lease (`$TRANSCRIBE_LEASE_DIR/transcribe-lease-$HOST`, default under `$XDG_RUNTIME_DIR`) stores the host's boot id, so it is never honoured across a reboot, and it is only taken by a run that did the waking: a host that was already up belongs to whoever turned it on, and `TRANSCRIBE_KEEP_ON=1` there takes no lease and says so. `TRANSCRIBE_RELEASE=1` without a matching lease powers nothing off. If the broker still has other clients' handles open at release time, the host stays up **and the lease is kept**, so a later release can finish the job. The two flags together are refused with exit 2.

Decision table, with ssh/wake/python stubbed: `tests/power-lease/run.sh` (11 cases, no GPU host needed).

⚠️ **The lease assumes it is the only client deciding power for that host.** It holds client-local state (a file under `$XDG_RUNTIME_DIR`) about a shared remote resource, and the `active_handles` check that is meant to cover other clients samples an instant, so a batch job that releases between units of work reads as idle. With a second client against the same host this can power the box off mid-job. Design discussion and the options: `gpu-broker/docs/power-orchestration.md`.

**On MIKASA**, which already holds `127.0.0.1:8090` with its `gpu-broker-tunnel@<host>` unit (so `transcribe_remote.sh` refuses to start there), call the client directly through the brain repo's job runner, which wakes Scully (or SASHA when Scully is off), swaps the tunnel, and powers the host off afterwards if it woke it:

```bash
/opt/brain/repo/Mind/tools/host/gpu_job.sh -- \
  python3 /opt/brain/src/ai-transcriber/transcribe_via_broker.py --upload -o "<out>" "<in>" large-v3 en "" true
```

### Language handling

Whisper decodes **one language per file**. Nothing in the output marks when that assumption broke, so know these before trusting a transcript of mixed-language audio (found 2026-10-30, detail and measurements in `FEEDBACK-forced-language-translates-2026-10-30.md`):

| Setting | What happens to speech in another language |
|---|---|
| `en` (forced) | **Dropped** when it overlaps speech in the forced language. No gap in the `.srt`, no marker, fluent text around it: the transcript reads as complete. |
| `es` (forced) on English speech | **Translated** into fluent Spanish and emitted as if transcribed. Tell: English product/UI names left untranslated mid-sentence. |
| `auto` (`multi`) | Detects one language for the file, then behaves exactly like forcing it (byte-identical to `en` on the 2026-10-30 file). |

The log prints each file's resolved language and whether it was forced or detected. **For mixed-language audio, clip and re-run:** transcribe the whole file in its dominant language, cut each foreign-language span with `ffmpeg -ss <start> -to <end>`, transcribe each clip alone with its own language, and splice by timestamp (offset the clip's times by `<start>`). This only works when you know the span exists, so ask the person who was there. A diarizer-vs-transcript cross-check that would flag speaker turns with no text is open in the vault (`gpu-broker-upgrade` checklist § Transcription).

### Supported Formats

- Video: `.mkv`, `.mp4`, `.m4v`, `.webm`
- Audio: `.mp3`, `.wav`, `.m4a`, `.ogg`

### Path constraints

The broker's whisperx-server container bind-mounts `/home/mario`, `/opt/brain`, and `/mnt/bigrepo` (all read-only) — audio paths under any of these resolve directly inside the container. **Symlink gotcha:** the client canonicalizes via `Path.resolve()` before POSTing, so `~/bigrepo/...` (which symlinks to `/mnt/bigrepo/bigrepo/...` on FATEBURN) shows up as the canonical `/mnt/bigrepo/...` path. The `/mnt/bigrepo` mount covers this. Audio elsewhere (e.g. `/tmp/...` or other host trees) needs either:

- a `cp` / `mv` to bring it under one of the mounted trees, OR
- adding the source tree to `volumes` in `/opt/brain/src/gpu-broker/broker/docker_mgr.py` + restarting the broker.

The script warns on non-resolvable paths before POSTing.

### Env overrides

| Var | Default | Purpose |
|---|---|---|
| `GPU_BROKER_URL` | `http://127.0.0.1:8090` | broker base URL (override for remote brokers) |
| `WHISPERX_BATCH_SIZE` | broker default (`roles.yaml`, 16 on the 3090) | per-file batch_size override; rarely needed |
| `TRANSCRIBE_TIMEOUT` | 1800 | per-file timeout seconds |

## Output

Same 5 formats as before, mirrored from input folder structure:

- `.txt` — plain text, one segment per line (with `[SPEAKER_NN]` prefix when diarized)
- `.srt` — SubRip subtitles
- `.vtt` — WebVTT subtitles
- `.json` — full broker `TranscribeResponse` (segments, language, duration, transcribe_ms, align_ms, diarize_ms)
- `.tsv` — tab-separated (start, end, [speaker], text)
- `transcription_<timestamp>.log` — processing log

Already-transcribed files are skipped (existence check on the `.txt`).

## Speaker Diarization

`diarize=true` enables pyannote speaker labels. Requires `HF_TOKEN` to be set in the **broker container's** environment (`/opt/brain/src/gpu-broker/.env` or per docker-compose); the host doesn't need it.

| Use Case | Recommended |
|----------|-------------|
| 2-person interviews/screenings | Yes |
| Podcast with hosts | Yes |
| Solo recordings | No |
| Large group calls (5+) | Maybe (less accurate) |
| Quick bulk transcription | No (slower) |

Resource usage:

| Mode | VRAM (broker-side) | Speed |
|------|---------------------|-------|
| Transcription only | ~5.8 GiB (whisperx large-v3 float16) | 1x |
| Transcription + Diarization | adds pyannote pipeline | 1.5-2x slower |

## Troubleshooting

**"venv not found at /opt/fast/venvs/ai-transcriber/bin/python"**
Provision per the section above.

**"broker infeasible — role disabled in roles.yaml: transcribe"**
The broker has `transcribe.enabled: false` in `config/roles.yaml` — flip to `true` and `systemctl --user restart gpu-broker.service`.

**"broker — acquire transport error"**
The broker isn't running. `systemctl --user start gpu-broker.service`, then `curl http://127.0.0.1:8090/health`.

**"HTTP 400 — audio_path not found inside container"**
Audio path is outside the broker's bind mounts. Move under `/home/mario/` or `/opt/brain/`, or extend `docker_mgr.py` to add the source tree.

**Already-transcribed files re-processed**
Check `.txt` exists at the mirrored output path. The auto-skip is based solely on `.txt`'s existence; `.srt`/`.vtt`/`.json`/`.tsv` are regenerated if `.txt` is missing.
