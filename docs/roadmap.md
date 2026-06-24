# Audio-Visual Annotator & Text-Driven Video Editor — Build Roadmap

**Status:** Approved planning document. Drives the standalone build; designed to merge into Recomposer later.
**Companion docs:** [`text-driven-video-editor-architecture-brief.md`](text-driven-video-editor-architecture-brief.md) · [`recomposer_repo_index.md`](recomposer_repo_index.md) · [`comments.md`](comments.md) · [`discussions.md`](discussions.md)
**Decisions locked:** separate clean repo mirroring Recomposer conventions · SQLite persistence · start with the audio MVP · manual inspect/correct/regenerate is a core principle · character profiler gets a full review UI.

---

## 0. How to read this

§1 product · §2 principles (read these — they constrain everything) · §3 cross-cutting infrastructure · §4 data contracts (**the spine — build first**) · §5 module catalog · §6 dependency graph · §7 phased roadmap with acceptance criteria · §8 tooling matrix · §9 risks · §10 sources.

---

## 1. Product in one paragraph

A Descript-style editor — write/cut a video by editing its transcript — assembled from a fully decomposed, swappable, CPU-default pipeline instead of a black box. Four independent pipelines (video: shot→scene→person→face→cast; audio: transcribe→align→diarize) emit time-indexed annotations that **fuse into one word-level transcript model**, which the editor renders two ways (transcript + timeline) and the exporter walks as an EDL — cut-aware, non-destructive, with face-aware vertical reframing for shorts. Every stage exposes its models and knobs in the UI, and every output is inspectable, hand-correctable, and independently re-runnable.

---

## 2. Core principles

1. **Decoupling by contract.** Each stage is a swappable engine behind a Protocol. Any engine honoring the contract (§4) is interchangeable from the UI. (Mirrors Recomposer `engines/`.)
2. **Inspect / correct / regenerate everywhere.** *Elevated to a first-class principle.* For every stage the user can: see all available engines + their run options, run with chosen settings, view the output in a dedicated inspector, edit the output by hand, and re-run. This is one reusable UI pattern (the **Stage Inspector**, §3.1) plus a data rule (§3.2), not per-stage bespoke code.
3. **Provenance + override layer.** Every annotated field carries `(value, source)`. Human edits are stored separately, keyed to logical entities, and **re-applied after any regeneration** — so re-running alignment never wipes your speaker corrections, and re-running diarization never wipes your face-ID fixes. (Generalizes Recomposer's `gender / gender_source` pattern.)
4. **Cache + re-run by `config_hash`.** Every stage output is keyed by `(media, stage, engine, config_hash)` and versioned as a *run*; multiple runs can coexist and be compared; one is "active." (Mirrors Recomposer `segment_embeddings`, `cut_clusters.config_hash`.)
5. **Fusion is the spine, and it is steerable.** The AV-fusion annotator (A4) that stamps each word with `shot/scene/speaker/character` is the core module; its result is itself inspectable and user-tunable, and downstream corrections flow back into it.
6. **CPU-default, not CPU-only.** `device` + `compute_type` are knobs on every engine, defaulting to CPU/int8 for low-spec hardware; heavy stages (diarization, full video pipeline) offer "run locally vs. send to remote worker." (Reuses Recomposer's remote worker.)

---

## 3. Cross-cutting infrastructure (built in Phase 0, used by all)

### 3.1 Stage / Engine registry → the Stage Inspector
A declarative registry: each **stage** lists its available **engines**; each engine declares a **config schema** (run options: labels, types, defaults, ranges/options). The frontend renders the model picker + options panel + run button automatically from this schema — one component for all stages. (Same idea as Recomposer's `/api/settings/schema`.)

### 3.2 Provenance + override store
- **Machine output** lives per *run* (immutable once produced).
- **The active annotation** is derived: active-run values, with manual overrides layered on top.
- **Overrides** table: `(entity_type, entity_key, field, value, source='manual', created_at)`. On regeneration of any stage, overrides are re-applied by `entity_key`; entries that no longer map are **flagged for review** rather than silently dropped or kept.
- Every annotated field surfaces its `source` in the UI (machine engine id vs. "manual") so corrections are visible.

### 3.3 Artifact cache & jobs
- `config_hash = hash(engine_id + normalized_config + input_artifact_ids)`. Cache hit → reuse; miss → enqueue job.
- Job worker mirrors Recomposer `jobs.py`: `queued→running→done/failed/cancelled/paused`, `ctx.report(detail, progress)`, cooperative cancel, lease heartbeat, and **remote-worker offload** for heavy kinds.

### 3.4 Device / compute config
Global defaults (`device=cpu`, `compute_type=int8`) overridable per stage/engine and per run. Surfaced in every Stage Inspector.

---

## 4. Data contracts — the spine (design & freeze first)

SQLite, append-only migrations (Recomposer style). Core entities:

```
Media        { id, path, duration, fps, width, height, status }

StageRun     { id, media_id, stage, engine, config_json, config_hash,
               status, is_active, created_at }            # §3.3/§3.4

# ---- AUDIO ----
Segment(L1)  { id, media_id, run_id, idx, start, end, text, avg_logprob, lang }
Token(L2)    { id, media_id, run_id, segment_id, idx, word, start, end,
               score, is_gap }                            # word-level; gaps are real items
SpeakerTurn  { id, media_id, run_id, start, end, cluster_id,
               character_id, off_screen, source }         # L3 base + fused

# ---- VIDEO ----
Shot         { id, media_id, run_id, start, end, scene_id, place_label }  # PySceneDetect + Places365
Scene        { id, media_id, run_id, background_cluster, summary }        # grouped shots
PersonTrack  { id, media_id, run_id, shot_id, bbox_series, character_id } # YOLO11n+ByteTrack
FaceTrack    { id, media_id, run_id, shot_id, person_track_id,
               embedding, character_id, review_flag }                    # InsightFace
Character    { id, media_id, label, gender, gender_source,
               embedding_centroid, review_status }        # the cast list (C5)
Presence     { character_id, shot_id, start, end }        # where each character appears
Speaking     { character_id, start, end, confidence }     # ASD output

# ---- UNIFIED MODEL (what the editor edits) ----
# A Token, enriched by fusion, with per-field (value, source):
AnnotatedToken { token_id, word, start, end, score,
                 segment_id, shot_id, scene_id,
                 speaker_id, character_id,
                 is_gap, ignored,                         # editor state
                 <each annotated field has a source> }

Override     { id, entity_type, entity_key, field, value, source, created_at }  # §3.2
```

The **unified model** is `AnnotatedToken` viewed two ways: transcript (read top-to-bottom) and timeline (read left-to-right). Editing toggles `ignored` / adjusts `start,end` / reassigns `speaker_id` — it never deletes source media. Export walks contiguous `ignored=false` runs, splitting at `scene_id` boundaries.

---

## 5. Module catalog (22 modules)

Format: **ID Name** — purpose · *in → out* · tools · **Inspect/Correct** surface · → Recomposer seam.

### A — Spine
- **A1 Scaffold + jobs/offload** — app skeleton + background worker + remote-offload hooks. → `jobs.py`, `executor/worker.py`.
- **A2 Data contracts + registry + device config** — §3.1/§3.4 + §4 schema. *Freeze first.* → `db.py` migrations, `settings.py` schema.
- **A3 Artifact cache + provenance/override store** — §3.2/§3.3. → `vectors.py`/cache patterns, `gender_source` pattern.
- **A4 AV-fusion annotator** — joins all timelines into `AnnotatedToken` (resolves which shot/scene/speaker/character covers time *t*). · *Tokens + Turns + Shots/Scenes + Presence/Speaking → AnnotatedToken* · **Inspect:** view fused result, override any field, re-run fusion with different join rules/weights. → new module + new table.

### B — Audio
- **B1 VAD / segmentation** — pre-stage; silence/gap-merge thresholds + "~0.5s spacing" error mode. · *audio → speech windows* · Silero / pyannote VAD. **Inspect:** thresholds as knobs; preview windows on waveform. → engine.
- **B2 Transcription (L1)** — coarse segments. · *audio → Segment[]* · **faster-whisper** (default, int8) + **Parakeet-TDT** engine. **Inspect:** engine + model + options; edit segment text. → upgrades current WhisperX use.
- **B3 Alignment (L2)** — word timestamps. · *audio + Segment[] → Token[]* · extracted whisperX CTC (`get_trellis`/`backtrack_beam`/`merge_repeats`/`align`, pinned commit) + **editable HF language→model registry** (ships Amharic `agkphysics/wav2vec2-large-xlsr-53-amharic`). **Inspect:** add/remove languages, paste HF repo id (validate on save), drag word boundaries on waveform. → engine + registry table. *(Backlog: "WhisperX word-level alignment as default.")*
- **B4 Diarization base (L3)** — speaker clusters. · *audio → SpeakerTurn[]* · **pyannote 3.1** (CPU ~2.2×RT → offer remote offload); `wespeaker` lighter fallback. **Inspect:** view turns, merge/split/relabel clusters. → engine; offload via worker.
- **B5 Video-aware diarization fusion** — corrects L3 with face presence. *(needs C4/C5)* · constraint-relabel → ASD on ≥2-face windows → off-screen flag. · **LR-ASD/Light-ASD** (light default) / **LASER** (robust) / TalkNet. **Inspect:** see why each turn got its speaker; override; toggle off-screen. → new module.

### C — Video
- **C1 Sampling + shot detection** — shot boundaries. · *video → Shot[]* · **PySceneDetect** (Content/Adaptive); 3–5 fps sampling, downscale. **Inspect:** adjust detector + threshold, add/remove cut markers. → new pipeline. *(Backlog: "face/scene detection pipeline.")*
- **C2 Scene grouping + background tags** — group shots→scenes (podcast back-and-forth = one scene). · *Shot[] → Scene[]* · cluster by CLIP/background embedding + recurring face id; **Places365** per-shot tag. **Inspect:** merge/split scenes, edit tags.
- **C3 Person detect + track** — per-shot person tracks + body boxes. · *video → PersonTrack[]* · **YOLO11n + ByteTrack** (Norfair alt). **Inspect:** view/fix boxes & track IDs.
- **C4 Face embed + cast clustering + gender** — identities across cuts. · *video + PersonTrack[] → FaceTrack[]* · **InsightFace `buffalo_l`** (genderage head) ONNX/int8; cosine-cluster to cast; near-threshold → `review_flag`. **Inspect:** ID-switch/merge fixes.
- **C5 Character profiler** — the cast list. · *FaceTrack[] + Speaking[] → Character[] + Presence + Speaking* · gender fused with audio-pitch gender. · **Inspect (major UI):** CVAT-style review — boxes on the player, clickable face thumbnails for one-click reassignment, per-character presence/speaking timeline, gender override, confirm/flag. → `gender.py` fuse; new tables. *(Backlog: short-form face detection.)*
- **C6 Body re-id fallback** *(optional)* — same-scene tiebreaker when no face. · **OSNet**. **Inspect:** weight vs. face embedding.

### D — Editor & export
- **D1 EDL/transcript engine** — non-destructive edit core: `ignored` toggle, synthetic gap items, the "walk contiguous non-ignored runs" primitive. → Studio region on cuts/recompositions. *(Backlog: "Descript-style", "per-segment word silencing".)*
- **D2 Cut-aware export** — walk runs → ffmpeg clips, **split at `scene_id` boundaries**. *(v1: time-based before scenes exist; cut-aware once C1/C2 land.)* → `compose.py`/`media_ops.py`.
- **D3 Short/vertical reframe export** — face-aware crop + multi-speaker stacked layouts (TikTok vertical). · *AnnotatedToken + PersonTrack + FaceTrack + Shot → reframed render* · reuses C3/C4 tracks + saliency solver (ref: `auto-vertical-reframe`; AutoFlip deprecated). **Inspect:** choose subject(s), crop box, layout, preview camera path. *(Backlog: "face detection for short-form export / vertical crop.")*
- **D4 Gap/pacing + filler ops** — global gap clamp, filler-word bulk-ignore over the same list. *(Backlog: "Descript-style silence removal".)*
- **D5 Format adapters** — normalize-on-import / render-on-export; srt/vtt + more (SubtitleEdit-style breadth). → `srt_parser.py` extends.

### E — Interface
- **E1 Backend API** — FastAPI, each stage independently callable + jobs + registry/schema endpoints. → `main.py`.
- **E2 Frontend** — wavesurfer.js v7 waveform (+ precomputed peaks via bbc/audiowaveform); Descript transcript editor; timeline with **inline scene-cut markers**; the **Stage Inspector** component (§3.1) reused across stages; the **C5 cast/ID correction screen**. → new tab in `App.jsx`, reuse `ui.jsx` + appearance system.

---

## 6. Dependency graph

```
A2 contracts ─► gates everything ;  A1, A3 foundation ;  E1 wraps all

AUDIO:  B1 → B2 → B3 ─────────────────────────────┐
                         B4 ───────────────────────┤
VIDEO:  C1 → C2 ;  C3 → C4 → C5 ───────────────────┤─► A4 fusion ─► editor reads it
                                  B5 (needs C4/C5) ─┘
EDITOR: B3 ─► D1 → D2 (cut-aware needs C1/C2) → D4 ;  C3/C4 ─► D3 ;  D5 standalone
E2 needs E1 + Stage-Inspector pattern + (per phase) the stages it surfaces
```

---

## 7. Phased roadmap

Optimal solo-dev ordering: audio inspect/correct → early editor payoff → video + profiler review → fusion → shorts/polish. Each phase ends with a demoable, acceptance-tested deliverable.

### Phase 0 — Spine
**Build:** A1, A2, A3, E1 skeleton, and the reusable **Stage Inspector** shell (E2 seed).
**Done when:** schema migrates; a stub engine runs through registry → job → cached run → inspectable output → manual override that survives a re-run of a *different* stub stage. No ML yet.

### Phase 1 — Audio MVP with full inspect/correct  ◄ START HERE
**Build:** B1, B2, B3 + their Stage Inspectors + editable word-level transcript on the wavesurfer waveform.
**Done when:** open a video → pick ASR engine/options → transcribe → align → see word-accurate transcript on the waveform; swap engines; **add Amharic from the UI**; drag a word boundary and re-run alignment without losing the edit; surface transcription errors via the 0.5s-spacing mode.

### Phase 2 — Descript editor core (early payoff)
**Build:** D1 (ignored/gaps), D4 (filler/gap clamp), D2 v1 (time-based export).
**Done when:** delete/ignore words and word-gaps in the transcript and export a video where exactly those words/snippets are gone; filler-word list bulk-ignores; source media untouched.

### Phase 3 — Video pipeline + character profiler review (independent track)
**Build:** C1, C2, C3, C4, C5 (+ C6 optional) + the CVAT-style cast/ID correction screen.
**Done when:** analyze a video → shot + scene timeline (podcast back-and-forth grouped into one scene) → cast list with per-character gender, appearance spans, and speaking spans; boxes render on the player; one-click reassign a misidentified face; corrections persist across re-runs.

### Phase 4 — AV fusion (the spine pays off)
**Build:** A4 annotator + B5 video-aware diarization; upgrade D2 to **cut-aware** splitting.
**Done when:** each word carries scene + video-corrected speaker; single-on-screen-face turns auto-anchor to a character; off-screen/narrator voices flagged; export splits runs at real scene cuts; the fused result is inspectable and its join rules/weights are user-tunable, with corrections feeding back.

### Phase 5 — Shorts + polish
**Build:** D3 vertical reframe, D5 format adapters, C6 OSNet, remote-offload for B4/C-pipeline, performance pass.
**Done when:** export a vertical short with two speakers stacked and face-tracked framing; import/export multiple subtitle formats; heavy stages offload to a remote worker; an hour of footage processes within the validated CPU budget.

---

## 8. Tooling decision matrix

| Stage | Default | Alternatives / notes | License (personal use OK) |
|---|---|---|---|
| Transcription | faster-whisper (int8) | Parakeet-TDT (fast, ~25 langs, no Amharic); whisper.cpp | MIT |
| Alignment | extracted whisperX CTC (pinned commit) | char-level dropped; word-level only | BSD-style |
| VAD/threshold | Silero / pyannote VAD | knobs live here, not in alignment math | MIT / gated |
| Diarization | pyannote 3.1 (offer offload) | wespeaker (lighter); Sortformer = GPU-only | gated HF |
| ASD (fusion) | LR-ASD / Light-ASD | LASER (robust to desync); TalkNet (TalkSet) | research |
| Shot detect | PySceneDetect | Content / Adaptive detectors | BSD-3 |
| Scene group | CLIP/background cluster + Places365 | recurring-face signal | permissive |
| Person track | YOLO11n + ByteTrack | Norfair; YOLOX/YOLO-NAS if license matters | AGPL |
| Face/gender | InsightFace buffalo_l (ONNX int8) | genderage head; fuse w/ audio gender | non-commercial research |
| Body re-id | OSNet | same-scene tiebreaker only | MIT-ish |
| Vertical reframe | own solver on our tracks | ref: auto-vertical-reframe (AutoFlip deprecated) | — |
| Waveform | wavesurfer.js v7 + bbc/audiowaveform peaks | BBC react-transcript-editor = reference | BSD/Apache |

---

## 9. Risks & open items

- **Diarization CPU cost** (~2.2× realtime) is the heaviest audio stage — validate remote-offload early; consider wespeaker default on low-spec.
- **whisperX alignment churn** — pin a commit; add a regression test on a known clip.
- **Override re-apply conflicts** — define the conflict-flag UX in Phase 0; it's the trickiest part of the provenance design.
- **CPU throughput** — "1h footage ≈ 1–few h wall-clock" is a planning estimate; benchmark on real footage in Phase 3.
- **Scene-grouping accuracy** — the shot→scene clustering is the least off-the-shelf video step; budget review-UI time.
- **buffalo_l gender** — verify genderage head accuracy on your footage; fuse with audio-pitch gender to disambiguate.

---

## 10. Sources

faster-whisper / Parakeet CPU 2026 · whisperX forced-alignment (DeepWiki) · pyannote 3.1 + CPU benchmark (vast.ai) · LASER (WACV 2026) · LR-ASD/Light-ASD · AutoFlip (deprecated) + auto-vertical-reframe · PySceneDetect + Places365 scene grouping · InsightFace buffalo · wavesurfer.js + BBC react-transcript-editor · Descript edit mechanism · AVA-AVD (off-screen diarization). Full URLs in the chat research log.
