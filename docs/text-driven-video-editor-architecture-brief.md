# Text-Driven Video Editor — Architecture & Feasibility Brief

**For:** developer team building a personal, CPU-only, local-first video analysis + editing tool
**Status:** pre-build planning document. Not for commercial release; licensing notes are informational only.

---

## 1. Concept in one paragraph

A Descript-style editor — write/cut a video by editing its transcript — but built on a from-scratch, fully decomposed pipeline instead of a black box. Every model in the chain (transcription, forced alignment, diarization, scene/person/face analysis) is independently swappable from the UI, runs on CPU only, and exposes its own configuration knobs rather than being baked into one "transcribe" button. The diarization layer is video-aware: it uses on-screen face identity (from a parallel computer-vision pipeline) to correct and disambiguate who's speaking, including flagging off-screen/narrator voices. The export layer reimplements Descript's actual mechanism: a word-level-timestamped transcript that *is* the edit decision list, with cut-awareness so edits never silently bridge across a real scene cut.

## 2. Feasibility verdict (read this first)

**Feasible, on CPU, entirely with existing open-source components.** No part of this requires inventing new ML — the engineering effort is in integration, data modeling, and UI, not research. Two things are worth knowing going in:

- **The genuinely novel piece is the editor's data model** (§4.1–4.3) — non-destructive, word-granular, cut-aware text-as-EDL. Nothing off-the-shelf does this exactly the way you want it; budget the most design time here.
- **Everything else is recombination of mature tools.** Transcription, alignment, diarization, scene detection, person/face tracking, and even the "video-corrects-audio" fusion idea all have established open-source implementations or named research precedents (cited throughout). You are integrating, not pioneering.

## 3. System architecture — four independent pipelines feeding one shared timeline

```
[Video file]
     ├── Video analysis pipeline ──────────────────────► scene-cut timeline + face-presence timeline
     │   (scene detect → person track → face embed/cluster)
     │
     └── Audio pipeline (3 independently configurable levels)
           Level 1: Transcription  ──► coarse segments
           Level 2: Alignment      ──► word/char timestamps
           Level 3: Diarization    ──► speaker labels, fused with face-presence timeline
                                                │
                                                ▼
                                  Unified transcript+timeline data model
                                                │
                                                ▼
                                     Editor UI  +  Export (EDL → media)
```

### 3.1 Level 1 — Transcription (coarse, swappable engine)

Decoupled ASR step, output is plain segments (`text`, `start`, `end`, `avg_logprob`, `language`) — no word timestamps required here, that's Level 2's job. Mirror **SubtitleEdit 5**'s proven UX pattern exactly: a single "Engine" dropdown (Whisper CPP / faster-whisper / Qwen3 ASR / other CTranslate2 backends), each with its own advanced-settings panel that persists independently. This is the same decoupling you're asking for, already shipped and field-tested.

Per your note: allow an explicit "segment-level transcription with ~0.5s spacing" mode for surfacing transcription errors before alignment runs — implement as a transcription-engine setting (max segment length), not a separate code path.

- **Tool:** `faster-whisper` (CTranslate2 backend) — what WhisperX itself uses; runs on CPU with `compute_type=int8`.

### 3.2 Level 2 — Alignment (word + character timestamps)

This is where you extract from `whisperx/whisperx/alignment.py`. Confirmed from current source:

- The core algorithm is CTC forced alignment via dynamic programming — `get_trellis()` builds a probability trellis from the wav2vec2 model's emissions, `backtrack()` finds the optimal path, `merge_repeats()` collapses it into character segments. This is self-contained and has no dependency on the rest of WhisperX — extract these three functions plus `align()` as a standalone module.
- **Word-level output is the default**: `align()` returns a `word_segments` list with per-word `start`/`end`/`score` out of the box — no extra flag needed. This is the granularity the editor's data model (§4.1) is built on. (Character-level alignment is also available later via the `return_char_alignments` flag if finer granularity is ever wanted, but it isn't required for the current design.)
- **Language → model registry**: the file defines `DEFAULT_ALIGN_MODELS_TORCH` (5 languages via torchaudio pipelines: en/fr/de/es/it) and `DEFAULT_ALIGN_MODELS_HF` (~35 languages, each a plain `{lang_code: huggingface_repo_id}` entry, e.g. `"ar": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"`). **Amharic ("am") is not in either dict** — this is precisely the gap you flagged. Build a third, user-editable registry on top of these two, stored as simple JSON (`{lang_code: hf_repo_id}`), with an "Add language" UI that lets someone paste any HF repo id. Validate on save by attempting `Wav2Vec2Processor.from_pretrained()` + `Wav2Vec2ForCTC.from_pretrained()` — this is literally the same try/except pattern `load_align_model()` already uses internally, so you're just exposing its existing failure mode as a friendly UI error instead of a crash.
  - Your example (`agkphysics/wav2vec2-large-xlsr-53-amharic`) is verified to be a real, working CTC model — finetuned from `facebook/wav2vec2-large-xlsr-53` on the Amharic Speech Corpus, 26% WER / 7% CER on validation. Good first registry entry to ship with.
- **On the "VAD and space-between threshold" ask** — important clarification for the dev team: the forced-alignment math in `alignment.py` itself has **no silence/gap threshold parameter** — it aligns whatever segment window it's given. The configurable "how much silence before we treat this as a gap" behavior you're remembering lives **upstream**, in WhisperX's VAD pre-segmentation stage (`whisperx/vads/` — Silero or pyannote VAD) and the segment-merging logic that decides how to chunk audio before transcription/alignment ever runs. Don't extract that logic from `alignment.py` — extract it from the VAD module and the ASR chunking step instead. **Verify exact parameter names against current source before implementing**, since this isn't the file you linked and upstream code shifts. The one alignment-stage knob worth exposing is `interpolate_method` (`align()`'s parameter for filling in timestamps on words that had zero alignable characters).

### 3.3 Level 3 — Diarization (your own, video-aware version)

Don't treat pyannote's raw output as the answer — treat it as one input signal into a fusion layer, same decoupling principle as Levels 1–2. Three-tier approach (full rationale already covered earlier in this project's research — summarized here for the build doc):

1. **Constraint relabeling (cheapest, do first):** for each pyannote-diarized turn, check the face-presence timeline from the video pipeline (§3.4). If exactly one identity was on screen for the whole turn, anchor the diarization cluster to that identity directly — fixes labeling and a class of diarization errors for free.
2. **Active speaker detection when multiple faces overlap a turn:** TalkNet-ASD (CPU-capable — repo documents a one-line cuda→cpu swap; use the TalkSet-trained checkpoint, not raw AVA, for better generalization outside the AVA domain) or LASER (2025, more robust to audio/lip desync via explicit lip landmarks). Only invoke on the specific windows where ≥2 faces are present — not the whole video.
3. **Off-screen/narrator flagging:** maintain a running voiceprint per diarization cluster; if a cluster speaks substantial time but never uniquely co-occurs with one consistently-present face, flag as a candidate off-screen voice. This is the same heuristic the AVA-AVD benchmark (audio-visual diarization "in the wild," explicitly built around documentary/movie narrator + off-screen-phone-call scenarios) was built to formalize — you're implementing a validated pattern, not guessing.

### 3.4 Video analysis pipeline (recap — full detail covered earlier)

`PySceneDetect` (shot/scene cuts) → `YOLO11n` + `ByteTrack`/`Norfair` (person detect+track) → `InsightFace` buffalo_s (face embed + cast clustering) → optional `OSNet` (body-appearance re-id fallback when no face is visible). Produces the two timelines Level 3 and the editor both consume: **scene-cut boundaries** and **per-frame face-presence/identity**.

## 4. Editor & export — rebuilding what Descript actually does

### 4.1 Core data model

Single source of truth: a **word-level-timestamped transcript list**. Every word carries:

```json
{ "word": "...", "start": 12.340, "end": 12.401,
  "score": 0.93, "segment_id": 7, "speaker_id": "P2",
  "scene_id": 14, "ignored": false }
```

- Editing operations (delete, cut, reorder) **toggle `ignored`**, they never physically delete the underlying media. This is the actual mechanism behind Descript's "delete a word, it disappears from the video" trick, confirmed from their own documentation: deleting removes only that word *and its corresponding media snippet* from playback/export, while a separate "Ignore Text" mode hides ranges from export while leaving the source media untouched. Same primitive, two UI affordances — implement it once.
- **Why this still requires running the aligner on every file, not just relying on uploaded subtitles:** subtitle files only carry one coarse start/end per line — there's no way to ignore a single word from a subtitle file alone. Word-level alignment from §3.2 is what makes the ignore/cut model possible at all.
- Playback and export both work the same way: walk the list, take contiguous runs where `ignored=false`, and concatenate the corresponding `[start,end]` ranges of source media → this run *is* your EDL. No separate timeline data structure needed; the transcript and the timeline are the same object viewed two ways (exactly how Descript's transcript view and multi-track timeline view stay in sync — they're rendering the same underlying edit list).

### 4.2 Gap/pacing controls

Model inter-word and inter-segment silence as synthetic items in the *same* list (`{"word": null, "start":..., "end":..., "is_gap": true}`), not as implicit space. This turns Descript's "Shorten word gaps" (global max-gap clamp) and filler-word removal (match a configurable word list like um/uh/like, set `ignored=true` in bulk) into plain operations over one list — no special-cased video logic required.

### 4.3 Cut-awareness (the part with no off-the-shelf equivalent)

When a contiguous non-ignored run spans more than one `scene_id`, the export step must **split it into separate EDL clips at the scene boundary** rather than treat it as one continuous media range — otherwise a text edit could silently bridge across a real cut and produce a corrupted/jumpy export. Surface this in the UI too: render scene-cut boundaries as a visible vertical marker inline in the transcript text itself (not only on the waveform), so editing decisions are cut-aware by construction, not by the editor remembering to check.

## 5. UI/UX patterns to take from SubtitleEdit (reference only — see §7 on stack)

| Feature | Why it's relevant | Note |
|---|---|---|
| Waveform + spectrogram view, draggable sync markers | The exact visual workflow you referenced | Reuse the *interaction pattern*, not the code — SubtitleEdit is C#/.NET (GPL v3); this app should be Python/web |
| Per-pipeline-stage engine dropdown (Whisper CPP / Qwen3 ASR / Crisp ASR / etc.), each with its own settings panel — *plus a separate forced-aligner picker* (built-in / Canary CTC / Qwen3 / 12 wav2vec2 aligners) | This is the **same 3-independent-levels architecture** you're asking for, already shipped in SE5 | Copy this exact interaction pattern for your Levels 1–3 |
| One internal subtitle model, 300+ import/export format adapters | "Normalize on import, render on export" — avoids format support rippling through the rest of the app | Adopt the same normalize/render boundary for your character-level model |
| "Shot Changes — detect and manage" tool | Validates that pairing scene-cut detection with a subtitle/transcript editor is an established, expected feature | You're not inventing this combination |
| Cut Video / Re-encode Video tools | Minimum viable export-side ffmpeg feature set | Implement as thin ffmpeg wrappers, same as SE does |

## 6. Tooling & feasibility matrix

| Component | Recommended tool | License | CPU-feasible? |
|---|---|---|---|
| Scene/shot detection | PySceneDetect (ContentDetector/AdaptiveDetector) | BSD-3 | Yes — faster than real-time on a 4-core CPU at 1080p |
| Person detect + track | YOLO11n + ByteTrack (or Norfair) | YOLO: AGPL-3.0 (fine for personal/non-distributed use) | Yes, at reduced sampling fps |
| Face detect + embed | InsightFace `buffalo_s` via ONNX Runtime | Mostly permissive, check model card | Yes — ONNX Runtime is CPU-native; INT8 quantization available |
| Body re-id fallback | OSNet | MIT-ish (verify exact repo) | Yes, lightweight |
| Transcription | faster-whisper (CTranslate2) | MIT | Yes — `compute_type=int8`, `device=cpu` |
| Alignment | Extracted `whisperx/alignment.py` | BSD-style (verify exact clause in repo LICENSE) | Yes — one wav2vec2 forward pass per segment |
| Diarization (base) | pyannote.audio 3.1 | Free but gated on HuggingFace (accept terms once) | Yes — lightweight relative to vision pipeline |
| Active speaker detection | TalkNet-ASD (TalkSet checkpoint) or LASER | Research-code licenses, check each repo | Yes — repo documents CPU mode; only runs on overlap windows |
| Off-screen voice flagging | Your own heuristic over the above outputs | N/A | Negligible cost |

## 7. Suggested stack

- **Backend:** Python (FastAPI), each pipeline stage as an independently callable service. Personal-scale storage — JSON-on-disk or SQLite is enough; no database server needed.
- **Frontend:** local web app (React) for the waveform/transcript/timeline UI. Gives you full layout freedom without a Windows/.NET lock-in. Run as `local FastAPI + browser tab`; package as Tauri/Electron later only if you want a double-clickable app icon — not needed for personal use.
- **Media I/O:** ffmpeg for all decode/encode/cut/re-encode, as the implementation behind the Descript-style export and the SubtitleEdit-style cut/re-encode tools.

*(Assumption flagged: Python+React is recommended because every ML component above is Python-native and a local web UI is the lowest-friction way to get the waveform/canvas interactions you want; revisit only if there's a strong reason to prefer a native desktop framework.)*

## 8. Suggested build order

1. **Levels 1+2 only** (transcription + alignment) behind a bare waveform+transcript view, with the SubtitleEdit-style engine picker. Everything downstream depends on accurate word/char timestamps — get this solid first.
2. **Video pipeline in parallel** (§3.4) — independent of the audio work, can be built simultaneously by a second engineer.
3. **Editor data model** (§4.1–4.3) once both timelines exist. No off-the-shelf substitute — this is where to spend the most design review time.
4. **Level 3 fusion** (diarization + face timeline) — depends on outputs of steps 1–2.
5. **Export polish:** gap/filler controls, format adapters, cut-aware EDL splitting, ffmpeg cut/re-encode wrappers.

## 9. Licensing notes (informational — not a blocker for personal use)

- YOLO (AGPL-3.0): fine to use without restriction for a personal, non-distributed tool. Only becomes relevant if this is ever shared/sold as closed-source.
- pyannote.audio models: free, but gated on Hugging Face — accept the model terms once per model.
- SubtitleEdit (GPL v3): referenced here for UX/feature patterns only, not as a dependency — no licensing exposure since no code is being reused.

## 10. Sources for the dev team to read first

- WhisperX repo + `alignment.py`: https://github.com/m-bain/whisperX
- PySceneDetect: https://github.com/Breakthrough/PySceneDetect
- InsightFace: https://github.com/deepinsight/insightface
- TalkNet-ASD: https://github.com/TaoRuijie/TalkNet-ASD
- AVA-AVD (audio-visual diarization benchmark/rationale): https://arxiv.org/abs/2111.14448
- SubtitleEdit (UX reference): https://github.com/SubtitleEdit/subtitleedit and https://subtitleedit.github.io/subtitleedit/
- Descript's own description of its edit mechanism: https://help.descript.com/hc/en-us/articles/15726742913933-Edit-like-a-doc
