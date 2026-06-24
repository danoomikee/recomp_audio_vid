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
| 3 | Video pipeline: `shot`→`scene`→`person`→`face`→`character` profiler — **all built, fakes-tested** | done; live model runs validated by owner |
| D | **Web UI** (`app/frontend/`): Stage Inspector (run any engine+config) · video player · Descript transcript editor · cast review · scene/shot timeline | v1 built; owner browser-testing |
| 4 | **Fusion**: `diarize` stage + `fusion.py` — stamps `tokens.speaker_id`/`scene_id`, links speakers↔cast (on-screen correlation) | done (ASD lip-sync refinement still future) |

- **Tests:** `81 passing` (run `python -m pytest app/tests -q`). No model downloads (fakes);
  real-video tests are gated on ffmpeg+scenedetect (PySceneDetect on a generated hard-cut clip,
  and scene grouping on a b/w/b clip). YOLO/InsightFace/pyannote paths are fakes-tested only —
  the owner runs those live.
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
  profile.py     character profiler: aggregate face run -> characters/spans; edit/merge/reassign (Phase 3)
  fusion.py      stamps tokens.speaker_id/scene_id; links speakers<->cast; speakers table (Phase 4)
  subtitles.py   .srt/.vtt parser
  main.py        FastAPI: all routes + serves frontend/ + /api/media/{id}/file + /exports  (Phase D)
  engines/
    base.py                  Engine Protocol + Field config-schema primitives
    fakes.py                 stub engines incl. fake-shots/scenes/person/face (tests, UI dev)
    vad_silero.py            VAD stage: Silero (faster-whisper bundled) + merge_chunks
    transcribe_fasterwhisper.py   faster-whisper, per-chunk (WhisperX pipeline)
    subtitle_import.py       transcribe engine: manual .srt/.vtt -> segments
    alignment_core.py        vendored whisperX CTC DP (get_trellis/backtrack/merge/interp)
    align_whisperx.py        align engine: faithful port of whisperX align()
    video_core.py            pure video helpers: IoU, cosine, clustering, spans, track-split (Phase 3)
    shot_pyscenedetect.py    shot stage: PySceneDetect content/adaptive            (Phase 3 C1)
    scene_histogram.py       scene stage: HSV-hist embedding (fallback)            (Phase 3 C2)
    scene_clip.py            scene stage: CLIP image embedding                     (Phase 3 C2)
    scene_places365.py       scene stage: Places365 place features                 (Phase 3 C2)
    person_yolo.py           person stage: YOLO11n + ByteTrack (lazy)              (Phase 3 C3)
    face_insightface.py      face stage: InsightFace buffalo_l + cast cluster (lazy)(Phase 3 C4)
    diarize_pyannote.py      diarize stage: pyannote speaker turns (lazy, HF-gated)  (Phase 4)
scripts/
  smoke_audio.py   live: vad->transcribe->align (or --subtitle) on real media
  smoke_edit.py    live: edit transcript (fillers/gaps/drop) -> ffmpeg export
  smoke_video.py   live: shot->scene->person->face->profile on real video         (Phase 3)
frontend/          Phase D web UI (no build step): index.html (React+Babel via CDN) + ui.jsx
                   (Stage Inspector · video player · transcript editor · cast review · timeline)
tests/             81 tests; conftest.py uses temp DB + AVA_NO_WORKER, drains via /api/jobs/run
                   test_video_core.py (pure), test_video_pipeline.py (scene/face/profiler+spine),
                   test_ui_backend.py (media file / job / static serving),
                   test_fusion_phase4.py (token stamping / speaker-cast link + spine)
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

# --- video pipeline (Phase 3), independent of audio ---
shot (pyscenedetect | fake-shots, inputs=[])
  -> {kind:"shots", items:[{id,idx,start,end,start_frame,end_frame}], duration, fps}

scene (scene-histogram | fake-scenes, inputs=["shot"])
  -> {kind:"scenes", items:[{id,idx,start,end,shots:[shot_idx],n_shots}], duration}

person (yolo-bytetrack | fake-person, inputs=["shot"])
  -> {kind:"person_tracks", items:[{id,track_id,shot_idx,start,end,n,box,frames:[{t,box,conf}]}], duration, fps}

face (insightface-buffalo | fake-face, inputs=["person","shot"])
  -> {kind:"face_tracks", items:[{id,person_track_id,shot_idx,identity_id,gender,gender_conf,age,review,embedding}], identities:[{identity_id,n_tracks,gender,review}], duration}

profile.build_profile(media)  # materializes the cast list from the active face run (like document)
  -> characters + character_spans tables (_m3); GET/PATCH/merge/reassign via /api/.../profile/*

# --- fusion (Phase 4), joins audio + video ---
diarize (pyannote | fake-diarize, inputs=[])
  -> {kind:"diarization", items:[{id,speaker,start,end}], speakers:[labels], duration}

fusion.build_fusion(media)  # stamps the document from active diarize + scene + face runs
  -> tokens.speaker_id (max-overlap turn) + tokens.scene_id (covering scene); speakers table
     (_m4): each diarization speaker linked to the face identity most on-screen while talking
     (onscreen_ratio flags off-screen voices). POST/GET via /api/.../fusion[/build]
```

**`tokens` table (the editable unified model, `_m2`):**
`id, document_id, idx, kind('word'|'gap'), word, start_s, end_s, score, segment_id, speaker_id, scene_id, ignored, edited`.
**`speaker_id` and `scene_id` are already present and NULL — Phase 4 fusion fills them.**

**`speakers` table (the audio↔video link, `_m4`):** `id, media_id, speaker_label, identity_key,
character_id, character_label, speaking_time_s, n_turns, onscreen_ratio, created_at`. Built by
`fusion.build_fusion` from the active diarize+face runs; rebuilt fresh each fusion run.

**`characters` / `character_spans` tables (the cast list, `_m3`):** `characters(id, media_id,
source_run_id, identity_key, label, gender, gender_source, n_tracks, screen_time_s,
thumb_track_id, review, edited, created_at)`; `character_spans(id, character_id, start_s, end_s,
shot_idx, scene_id, source_track_id)`. Built from the active `face` run; `scene_id` reserved for fusion.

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

## 5. Phase 3 — Video pipeline (BUILT, fakes-tested; live model runs pending)

Independent of audio. New stages emit cached, inspectable, **correctable** artifacts. All
five sub-stages are built with real engines (heavy models lazy-imported + `available()`-gated)
plus `fake-*` stubs, and the algorithmic cores are unit-tested. **Owner will do the live
model-download runs** (YOLO/InsightFace) once the editor UI exists to view results.

| Stage | Engine(s) | inputs | Emits | Status |
|---|---|---|---|---|
| `shot` (C1) | `pyscenedetect` (content/adaptive; auto-downscale/min-shot/frame-skip) · `fake-shots` | [] | `{kind:"shots", items:[{id,idx,start,end,start_frame,end_frame}], duration, fps}` | ✅ real roundtrip tested |
| `scene` (C2) | `scene-clip` (CLIP) · `scene-places365` (place features) · `scene-histogram` (HSV fallback) · `fake-scenes`; grouping = **OSG (DP, default)** or centroid | ["shot"] | `{kind:"scenes", items:[{id,idx,start,end,shots:[],n_shots}], duration}` | ✅ OSG+real split tested; CLIP/Places weights owner-run |
| `person` (C3) | `yolo-bytetrack` (YOLO11n+ByteTrack, self-decoded frames @ sample_fps) · `fake-person` | ["shot"] | `{kind:"person_tracks", items:[{id,track_id,shot_idx,start,end,n,box,frames:[{t,box,conf}]}], duration, fps}` | ✅ fakes; model run pending |
| `face` (C4) | `insightface-buffalo` (buffalo_l ONNX; embedding+gender+age; cosine cast-cluster, review flag) · `fake-face` | ["person","shot"] | `{kind:"face_tracks", items:[{id,person_track_id,identity_id,gender,gender_conf,age,review,embedding,...}], identities:[...], duration}` | ✅ fakes; model run pending |
| `character` (C5) | **profiler module** `profile.py` (not a swappable engine — mirrors `document.py`) | active `face` run | typed tables `characters` + `character_spans` (`_m3`); presence timeline, gender vote, screen time | ✅ build/edit/merge/reassign tested |

**Key as-built design choices:**
- **C5 is a profiler module, not a stage engine** (there's one cast list; the point is query +
  manual correction). Built from the active `face` run like `document` is from `align`.
  API: `POST /profile/build`, `GET /profile`, `PATCH .../characters/{id}/label|gender`,
  `POST .../characters/{id}/merge`, `POST /profile/reassign`. Rebuild = regenerate-forgets-edits.
- **Shared pure core `engines/video_core.py`** (mirrors `alignment_core.py`): IoU/containment,
  cosine, `cluster_embeddings` (greedy, review-margin flag), `weighted_vote`, `coalesce_spans`/
  `total_span`, `split_tracks_by_shot` (identity must not cross a cut). All unit-tested.
- **Two-level structure satisfied:** `shot` = cuts (PySceneDetect); `scene` = same-place groups.
  `group_shots_into_scenes` is **centroid-linkage** (a shot joins the current scene if cosine
  sim to the scene's running-mean embedding ≥ threshold; contiguous; chaining-free — the old
  single-linkage window collapsed real footage into 1 scene). Default embedding is **CLIP**
  (`scene-clip`), since HSV histograms can't separate obviously-different places (validated:
  a dark "different scene" still merged under HSV; a 9-person/2-scene clip → 1 scene). HSV kept
  as a zero-download fallback. **Research-backed next steps (owner asked):** Places365 "place"
  features as the background descriptor + Optimal Sequential Grouping (DP) — see §8.
- **C3 self-decodes frames** with OpenCV at `sample_fps` (exact timestamps) and calls
  `model.track(frame, persist=True)`; tracks then split at shot boundaries.
- **C4 attaches one face per person box** (`pick_face_for_person` by containment), summarizes a
  track (mean embedding, weighted gender vote), then clusters track means into cast identities.

**Still TODO for the CVAT-style review UI** (owner priority, deferred with the rest of the UI):
boxes-on-player, click-face-to-reassign, per-character presence/speaking timelines, gender
override. The *data layer* for all of it now exists (profiler typed tables + reassign/merge/
gender endpoints); only the React surface is missing.

**CPU levers wired:** `sample_fps` (person/face), `imgsz`/`det_size` downscale, per-track face
embedding computed once, histogram downscale for scene. ~1h footage ≈ 1–few h wall-clock —
validate on real video when running models.

**Licenses (personal use OK):** PySceneDetect BSD-3; YOLO11n AGPL-3.0 (swap to YOLOX/YOLO-NAS
only if distributing); InsightFace buffalo packs = non-commercial research. All fine for
personal/non-distributed use. Install for live runs: `pip install ultralytics insightface onnxruntime`.

---

## 6. Then: Phase 4 (fusion) & Phase 5 (shorts) — pointers

- **A4 fusion + B5 video-aware diarization:** ✅ DONE (v1, `fusion.py` + `diarize` stage).
  Stamps `tokens.scene_id` (covering scene) and `tokens.speaker_id` (max-overlap diarization
  turn), and links each speaker to the face identity most on-screen while talking
  (`onscreen_ratio` flags off-screen voices). **Still future:** active-speaker lip-sync
  refinement (LR-ASD/Light-ASD on ≥2-face windows) to disambiguate who's speaking when several
  faces share the frame, and pyannote remote-offload (~2× real-time on CPU).
- **D2 cut-aware export upgrade:** once tokens carry `scene_id`, split an EDL run wherever
  consecutive kept tokens cross a scene boundary (don't bridge a real cut). Hook in `export.py`
  `compute_edl`/range building.
- **D3 vertical reframe (shorts):** reuse `person`/`face` tracks + scene cuts as a crop/layout
  solver (Google AutoFlip is deprecated; ref impl = `auto-vertical-reframe`). Stacked 2-speaker
  vertical layout is the owner's target.

---

## 8. Scene-detection research roadmap (owner-requested; "background context")

Scene segmentation (shot→scene) is well-studied. Two orthogonal axes; we have the cheap end
of each and should climb both:

**(a) Shot representation — the "background/place" descriptor:** ✅ three engines now ship.
- HSV histogram (`scene-histogram`) — weak fallback; conflates different palettes-similar places.
- CLIP image features (`scene-clip`) — semantic, separates places well. Needs `open_clip_torch`.
- **Places365-trained CNN features (`scene-places365`)** — purpose-built *place/scene*
  descriptor; the "place" stream of LGSS (Rao et al., CVPR 2020). ResNet18-Places365, small +
  CPU-friendly; weights download once from an overridable URL. Needs `torchvision`.
- (Still future: self-supervised shot embeddings ShotCoL CVPR'21 / BaSSL '22 — SOTA, need their
  pretrained nets.)

**(b) Grouping algorithm:** ✅ both ship as a `grouping` knob on every scene engine.
- `centroid` — fast greedy single-pass (threshold knob).
- `osg` (**default**) — **Optimal Sequential Grouping**, Rotman et al. (IEEE ISM 2016): DP that
  minimises total within-scene centroid distortion → globally optimal contiguous scenes, no
  chaining. Block cost uses the closed form `blocklen − ‖Σ emb‖` (L2-normed) via prefix sums,
  so it's O(n²·d), no new dependency. Auto scene-count via an `osg_penalty` knob (default 0.3 =
  min distortion drop to justify a new scene; lower → more scenes) or set `num_scenes` to force
  an exact count. Verified on the owner's failing case (3 shots place-A + 1 place-B → 2 scenes).
  Learnable OSG (Rotman 2022) is a future extension.

**(c) Multimodal (the SOTA direction, still future):** LGSS fuses **place + cast + action + audio**
and detects scene boundaries from all four. We are uniquely positioned: `face`/cast (C4) and
audio (Phase 1) already exist — a future fusion scene engine can score a boundary where place,
on-screen cast, AND audio all change. Natural Phase-4 tie-in.

Refs: LGSS — arxiv.org/abs/2004.02678 ; OSG — IBM Research / ISM 2016, Learnable OSG
arxiv.org/abs/2205.08249 ; BaSSL — arxiv.org/abs/2201.05277.

---

## 7. Quick commands

```
python -m pytest app/tests -q                      # 81 tests, no downloads
python app/run.py                                  # FastAPI + web UI on :8077 (open in browser)
python app/scripts/smoke_audio.py "CLIP" --model base
python app/scripts/smoke_edit.py "CLIP" --model base --drop someword
python app/scripts/smoke_audio.py "AUDIO" --subtitle file.srt --language am   # Amharic path
python app/scripts/smoke_video.py "CLIP.mp4"                                  # full video chain
python app/scripts/smoke_video.py "CLIP.mp4" --detector adaptive --threshold 3
python app/scripts/smoke_video.py "CLIP.mp4" --scene-engine scene-places365 --num-scenes 6
python app/run.py                                  # FastAPI on :8077 (worker auto-starts)
python app/scripts/smoke_audio.py "CLIP" --model base
python app/scripts/smoke_edit.py "CLIP" --model base --drop someword
python app/scripts/smoke_audio.py "AUDIO" --subtitle file.srt --language am   # Amharic path
python app/scripts/smoke_video.py "CLIP.mp4"                                  # shot detection
python app/scripts/smoke_video.py "CLIP.mp4" --detector adaptive --threshold 3
```

**Phase D web UI** lives in `app/frontend/` (served by `main.py` at `/`). No build step — a
single `ui.jsx` transformed in-browser by Babel standalone (React via CDN; needs internet on
first load). It renders the Stage Inspector from `GET /api/stages/schema` (every stage's
engines + config fields → run buttons), a video player, the Descript transcript editor
(`/document/*` + export to `/exports/`), the cast review (`/profile/*`: rename/gender/merge),
and a scene/shot timeline (seek + force-`num_scenes` re-group). Run `python app/run.py` and
open the printed URL. Next: harden per owner's visual feedback; CVAT-style box overlays + face
thumbnails + scene-boundary editing are the obvious follow-ups.
