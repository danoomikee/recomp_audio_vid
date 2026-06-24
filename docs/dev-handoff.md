# Dev Handoff — As-Built State & Next Steps

**Read this first after a context reset.** It captures what's built (Phases 0–2), the
conventions, the exact stage contracts, and what Phase 3+ needs. Plan of record is
[roadmap.md](roadmap.md); this is the bridge between it and the code.

---

## 1. Where we are (validated)

| Phase | What | Status |
|---|---|---|
| 0 | Backend spine: registry, jobs, cache/provenance, settings | done |
| 1 | Audio MVP: `vad → transcribe → align`, editable HF language registry, subtitle-import | done, validated on real media |
| 2 | Descript editor core: editable word document, EDL walk, ffmpeg export | done, real export round-trip green |
| 3 | Video pipeline: **`shot` stage (PySceneDetect) — done**; `scene`/`person`/`face`/`character` next | in progress |

- **Tests:** `33 passing` (run `python -m pytest app/tests -q`). No model downloads (fakes);
  the one real-video test is gated on ffmpeg+scenedetect and runs PySceneDetect on a generated
  hard-cut clip.
- **Git:** clean history, ~8 commits, branch `main`. ffmpeg + ffprobe present at `C:\ffmpeg\bin`.
- **Validated live** (see [TerminalOutput.md](TerminalOutput.md)): WhisperX pipeline fixed
  hallucination/mega-segments; **~5× real-time on CPU** (base model, 3:45 clip = 45s);
  **Amharic works via subtitle-import → align** (Whisper itself can't do Amharic).

---

## 2. Repo map (`app/`)

```
backend/
  db.py          SQLite, WAL, thread-local conn, append-only MIGRATIONS (_m1 langreg, _m2 documents)
  settings.py    device/compute defaults (cpu/int8) + KV store
  registry.py    stage->engine registry; schema() backs the (future) Stage Inspector UI
  cache.py       config_hash caching, active runs, provenance overrides, 'stage' job handler
  jobs.py        queued->running->done worker (+ run_all drain for tests)
  langreg.py     editable language->HF wav2vec2 registry (seeds incl. Amharic)
  document.py    editable word+gap document; ignore/edit/filler/clamp; compute_edl  (Phase 2)
  export.py      ffmpeg trim+concat over the EDL; 'export' job handler              (Phase 2)
  subtitles.py   .srt/.vtt parser
  main.py        FastAPI: all routes
  engines/
    base.py                  Engine Protocol + Field config-schema primitives
    fakes.py                 stub transcribe/align engines (tests, UI dev)
    vad_silero.py            VAD stage: Silero (faster-whisper bundled) + merge_chunks
    transcribe_fasterwhisper.py   faster-whisper, per-chunk (WhisperX pipeline)
    subtitle_import.py       transcribe engine: manual .srt/.vtt -> segments
    alignment_core.py        vendored whisperX CTC DP (get_trellis/backtrack/merge/interp)
    align_whisperx.py        align engine: faithful port of whisperX align()
    shot_pyscenedetect.py    shot stage: PySceneDetect content/adaptive (Phase 3)
scripts/
  smoke_audio.py   live: vad->transcribe->align (or --subtitle) on real media
  smoke_edit.py    live: edit transcript (fillers/gaps/drop) -> ffmpeg export
  smoke_video.py   live: shot detection on real video                          (Phase 3)
tests/             33 tests; conftest.py uses temp DB + AVA_NO_WORKER, drains via /api/jobs/run
```

WhisperX is cloned for reference in the session scratchpad (not in repo); re-clone if needed:
`git clone --depth 1 https://github.com/m-bain/whisperX`.

---

## 3. Stage pipeline & contracts (the integration spine)

Each stage is a swappable engine that emits a JSON artifact `{"kind", "items":[...], ...}`,
cached per `(media, stage, engine, config_hash)`; exactly one run per `(media, stage)` is
`is_active=1`. Downstream stages read the active upstream run. Per-engine `inputs`:

```
vad (silero-vad, inputs=[])
  -> {kind:"chunks", items:[{id,idx,start,end,regions:[[s,e]]}], duration}

transcribe (faster-whisper inputs=["vad"]  |  subtitle-import inputs=[])
  -> {kind:"segments", items:[{id:"seg-i",idx,start,end,text,avg_logprob,language}], language, duration}

align (whisperx-ctc, inputs=["transcribe"])
  -> {kind:"tokens", items:[{id:"seg-i-tok-j",word,start,end,score,segment_id,is_gap}], language, model_repo}

document.build_document(media)  # materializes the editable model from the active align run
  -> tokens table rows (word + synthetic gap), then export walks compute_edl()
```

**`tokens` table (the editable unified model, `_m2`):**
`id, document_id, idx, kind('word'|'gap'), word, start_s, end_s, score, segment_id, speaker_id, scene_id, ignored, edited`.
**`speaker_id` and `scene_id` are already present and NULL — Phase 3/4 fills them.**

Editing is non-destructive (`ignored` toggle / clamp / edit); `compute_edl` coalesces
contiguous non-ignored token ranges → the source ranges export concatenates.

---

## 4. Conventions (how to extend)

**Add an engine/stage:** implement the `Engine` Protocol (`engines/base.py`):
`id, stage, label, inputs:list, available()->bool, config_schema()->[Field], run(ctx, media, config, inputs)->{kind,items}`.
`ctx` gives `.db`, `.settings` (device/compute), `.report(detail,progress)`, `.check_cancel()`.
Lazy-import heavy libs inside `run()`/`_load()`. Register in `registry.load_builtin()`
(append your module's `builtin_engines()`).

**Run/cache:** `cache.request_run(db, media_id, stage, engine, config, force)` → resolves
cache (hash includes upstream active run ids) and enqueues a `stage` job; the handler runs
the engine, stores the artifact, sets it active, and **clears that stage's manual overrides
(regenerate-forgets-edits — owner's explicit choice).**

**Migrations:** append `(version, sql_or_callable)` to `db.MIGRATIONS` (never edit old ones).

**Settings:** `cpu`/`int8` defaults; engines read `config.get(x) or ctx.settings[x]` so device
is a per-run override with a global default. Heavy stages should offer remote-worker offload
(reuse the jobs model; Recomposer has a remote worker to mirror later).

**Tests:** fakes only, temp DB per test, `AVA_NO_WORKER=1`, drain with `POST /api/jobs/run`.
Gate real-binary tests on availability (e.g. `shutil.which("ffmpeg")`).

---

## 5. Next: Phase 3 — Video pipeline (the immediate task)

Independent of audio. Build as new stages emitting cached, inspectable, **correctable**
artifacts. Design decisions already locked from research (roadmap §5, §8):

| Stage (new) | Engine / tools | inputs | Emits |
|---|---|---|---|
| `shot` (C1) ✅ | PySceneDetect (content/adaptive) `pyscenedetect`; auto-downscale + min-shot + frame-skip levers; `fake-shots` stub for tests | [] | `{kind:"shots", items:[{id,idx,start,end,start_frame,end_frame}], duration, fps}` |
| `scene` (C2) | cluster shots → scenes via CLIP/background embedding + recurring face; Places365 per-shot tag | ["shot"] | scenes grouping shots (podcast back-and-forth = one scene) |
| `person` (C3) | YOLO11n + ByteTrack | ["shot"] | per-shot person tracks + body boxes |
| `face` (C4) | InsightFace `buffalo_l` (ONNX/int8, has gender-age head); cosine cast-clustering, near-threshold → review flag | ["person","shot"] | face tracks + embeddings + gender |
| `character` (C5) | profiler: cast list = identity × gender × presence-spans × speaking-spans | ["face"] | **typed tables + CVAT-style review UI (big — owner priority)** |

**Critical owner requirements (from comments.md/discussions.md):**
- **Two-level structure:** PySceneDetect gives *shots*; cluster them into *scenes* (a scene
  has many shots — camera cutting between Mr X / Mrs Y in a podcast is ONE scene).
- **Character profiler must have a first-class inspect/correct UI** (boxes on the player,
  click a face thumbnail to reassign identity, per-character presence/speaking timelines,
  gender override). Manual correction matters a lot to the owner. CVAT is the UX reference.
- Inspect/correct/regenerate is a cross-cutting principle for **every** stage, audio + video.

**CPU efficiency levers:** sample 3–5 fps for detect/track; compute face embeddings once per
track; downscale to ~640px; ONNX + INT8; run scene detect first and let shot boundaries drive
sampling windows. Plan: ~1h footage ≈ 1–few h wall-clock — validate on real video early.

**Licenses (personal use OK):** YOLO11n AGPL-3.0 (swap to YOLOX/YOLO-NAS only if distributing);
InsightFace buffalo packs = non-commercial research; both fine for personal/non-distributed.

**Storage:** store raw shot/person/face outputs as JSON artifacts (like other stages); give
the **character profiler typed tables** (it's the queryable, correctable cast list), mirroring
how `document`/`tokens` is typed. Add via migration `_m3+`.

**Progress:** `shot` stage shipped (`pyscenedetect` engine + `fake-shots` stub + `smoke_video.py`
+ gated real roundtrip test). **Next slice:** `person`+`face` tracks, then `scene` grouping
(cluster shots), then the `character` profiler + review UI.

---

## 6. Then: Phase 4 (fusion) & Phase 5 (shorts) — pointers

- **A4 fusion + B5 video-aware diarization:** stamp each `tokens.scene_id` (which scene covers
  the token's time) and `tokens.speaker_id` (pyannote diarization corrected by face presence:
  constraint relabel → ASD on ≥2-face windows via LR-ASD/Light-ASD or LASER → off-screen flag).
  pyannote ~2.2× real-time on CPU → wire remote-offload. Tokens columns already exist.
- **D2 cut-aware export upgrade:** once tokens carry `scene_id`, split an EDL run wherever
  consecutive kept tokens cross a scene boundary (don't bridge a real cut). Hook in `export.py`
  `compute_edl`/range building.
- **D3 vertical reframe (shorts):** reuse `person`/`face` tracks + scene cuts as a crop/layout
  solver (Google AutoFlip is deprecated; ref impl = `auto-vertical-reframe`). Stacked 2-speaker
  vertical layout is the owner's target.

---

## 7. Quick commands

```
python -m pytest app/tests -q                      # 29 tests, no downloads
python app/run.py                                  # FastAPI on :8077 (worker auto-starts)
python app/scripts/smoke_audio.py "CLIP" --model base
python app/scripts/smoke_edit.py "CLIP" --model base --drop someword
python app/scripts/smoke_audio.py "AUDIO" --subtitle file.srt --language am   # Amharic path
python app/scripts/smoke_video.py "CLIP.mp4"                                  # shot detection
python app/scripts/smoke_video.py "CLIP.mp4" --detector adaptive --threshold 3
```

UI does not exist yet (backend-first by owner's choice). The `registry.schema()` endpoint
(`GET /api/stages/schema`) is already the contract a future Stage Inspector UI will render.
