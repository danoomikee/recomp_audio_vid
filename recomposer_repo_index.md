# Recomposer — Codebase Index for AI Agent Integration

> **Purpose:** This document is a navigational map of the Recomposer repo intended for an AI agent that is building a new feature to be integrated into this codebase. It covers folder structure, every significant file with line-range pointers into the repo dump, the DB schema, the jobs system, the API surface, and the frontend architecture.

---

## 1. High-Level Overview

**Recomposer** is a local-first, self-hosted studio for turning videos, podcasts, and lectures into searchable subtitle segments, cutting those segments into named "Cuts", and sequencing cuts from multiple sources into "Recompositions" — with full dubbing, translation, background audio, semantic search, and AI-assisted clustering.

**Stack:**
- **Backend:** Python (FastAPI + Uvicorn), SQLite (FTS5 + trigram), ffmpeg
- **Frontend:** React + Vite + Tailwind CSS
- **AI/ML:** WhisperX (transcription), MiniLM / sentence-transformers (embeddings), networkx Louvain (theme clustering), provider-agnostic LLM layer (Anthropic/OpenAI/Gemini/Ollama/GPT4All), Demucs (vocal separation), Edge-TTS (dubbing)
- **Entry point:** `app/run.py` — starts the FastAPI app, prints LAN URL
- **Single DB:** `recomposer.db` (SQLite, WAL mode, 16-migration versioned schema)
- **Media storage:** `media_store/<media_id>/` (one folder per media item)

---

## 2. Folder Structure

```
letpastorspeakinyourlanguage-linger/
├── adds.md                    # Owner's ongoing feature requests / notes (lines 101–181)
├── app/
│   ├── README.md              # User-facing quickstart + project layout (lines 184–301)
│   ├── requirements.txt       # Python deps with commentary (lines 307–350)
│   ├── run.py                 # App entry point (lines 354–372)
│   │
│   ├── backend/               # All server-side Python
│   │   ├── __init__.py
│   │   ├── main.py            # FastAPI app: ALL REST routes + static file serving
│   │   ├── db.py              # SQLite schema, migrations, get_db() (lines 941–1504)
│   │   ├── jobs.py            # Background job worker + HANDLERS registry
│   │   ├── ai_ops.py          # AI-powered cut creation + commit
│   │   ├── ass_writer.py      # .ass subtitle overlay builder (lines 677–771)
│   │   ├── compose.py         # Timeline/composition helpers + ffmpeg bg-audio (lines 776–936)
│   │   ├── gender.py          # Speaker gender estimation (pitch + resemblyzer) (lines 1507–1687)
│   │   ├── ingest.py          # Bulk folder scanner / ingest pipeline (lines 1691–1818)
│   │   ├── llm.py             # Provider-agnostic LLM engine (lines 1822–2004)
│   │   ├── media_ops.py       # ffmpeg probe/remux/encode + media_dir paths
│   │   ├── overlay_ops.py     # Subtitle overlay rendering
│   │   ├── quiet_logs.py      # Suppress noisy third-party log output
│   │   ├── search.py          # FTS5 exact + trigram fuzzy search engine
│   │   ├── segmentation.py    # Semantic topic-segmentation (divisive, embedding-based) (lines 2006–3157)
│   │   ├── settings.py        # Key-value app settings store (lines 3161–3271)
│   │   ├── srt_parser.py      # .srt/.vtt parser (lines 3275–3330)
│   │   ├── storage.py         # Media file location abstraction (lines 3334–3360)
│   │   ├── themes.py          # Cross-cut theme clustering via Louvain (lines 3363–3410+)
│   │   ├── translation_ops.py # Translation pipeline (segments → translated cuts)
│   │   ├── vectors.py         # Numpy-backed embedding vector store
│   │   └── engines/           # Swappable AI engine implementations
│   │       ├── __init__.py
│   │       ├── embeddings.py  # Embedding engine (transformers / sentence-transformers)
│   │       ├── fakes.py       # Fake engines for tests (no model downloads needed)
│   │       ├── separation.py  # Vocal separation: Demucs (preferred) or center-cancel (lines 4230–4350)
│   │       ├── translate.py   # Translation engine: GoogleTranslate with fallbacks (lines 4352–4514)
│   │       └── tts.py         # TTS engine: EdgeTTS with WordBoundary events (lines 4518–4600)
│   │
│   ├── frontend/              # React + Vite app (pre-built into dist/)
│   │   ├── index.html
│   │   ├── package.json
│   │   ├── vite.config.js
│   │   ├── tailwind.config.js
│   │   └── src/
│   │       ├── main.jsx       # React root mount (lines 6342–6356)
│   │       ├── App.jsx        # Root component: tab routing + header (lines ~5900–6181)
│   │       ├── api.js         # Fetch wrapper: api.get/post/patch/delete helpers
│   │       ├── appearance.js  # Theme/accent/density token system (lines 6186–6220)
│   │       ├── index.css      # CSS variable token system + Tailwind base (lines 6225–6338)
│   │       └── components/
│   │           ├── AudioStudio.jsx      # Background-bed library (3-panel) (lines 6360–~7200)
│   │           ├── CutBrowser.jsx       # Shared cut browser w/ filter engine
│   │           ├── Cutter.jsx           # Media cutter: video + transcript + cut maker
│   │           ├── ForgeCutModal.jsx    # Modify cut segment boundaries to forge new cut
│   │           ├── JobsPage.jsx         # Full Jobs management page (multi-column, filters)
│   │           ├── JobsPanel.jsx        # Jobs overlay panel (header button)
│   │           ├── Library.jsx          # Media library + add-media dialog
│   │           ├── MediaView.jsx        # Media preview with subtitle editor
│   │           ├── SearchPanel.jsx      # Cross-library subtitle search panel
│   │           ├── Settings.jsx         # App settings UI (Whisper, LLM, languages, etc.)
│   │           ├── SubtitleEditor.jsx   # Subtitle track line editor + regex batch ops
│   │           ├── TranslationPanel.jsx # Translation + dub generation UI
│   │           └── ui.jsx               # Shared primitive components (Picker, Spinner, DragBar, etc.)
│   │
│   ├── docs/                  # Design notes and discussion logs
│   │   ├── dicussions.md      # Owner UX feedback log — early feature discussions (lines 4604–4660+)
│   │   ├── Note.md / Notes.md / Old Notes.md
│   │   ├── Recomposer - Phase 1 Concept.md  # Original vision doc
│   │   └── Recomposer.md                    # Expanded feature roadmap
│   │
│   ├── temp/                  # Scratch / prototype scripts (not integrated)
│   │   ├── bro_chi_complete_dubber.py
│   │   ├── bro_chi_transcription.py
│   │   ├── dub_phase_i.py / dub_phase_ii.py
│   │   └── maincode.py
│   │
│   └── tests/                 # pytest suite (~80 tests, all use fakes — no model downloads)
│       ├── conftest.py        # Shared fixtures: test client, fake engines, temp DB
│       ├── test_ai.py         # AI ops (semantic cut, compose)
│       ├── test_assembler.py  # Assembler scope/sample APIs
│       ├── test_background.py # Background audio layers
│       ├── test_bulk.py       # Bulk AI cut commit
│       ├── test_cut_to_bg.py  # Cut-to-background export
│       ├── test_dubbing.py    # Translation + dub pipeline
│       ├── test_folders.py    # Nested folder management
│       ├── test_jobs.py       # Job queue + worker protocol
│       ├── test_llm.py        # LLM engine provider switching
│       ├── test_overlays.py   # .ass overlay rendering
│       ├── test_relink.py     # Media relink
│       ├── test_scan.py       # Bulk folder scan ingest
│       ├── test_segmentation.py # Semantic topic segmentation
│       ├── test_semantic.py   # Semantic search + similar cuts
│       ├── test_settings.py   # App settings store
│       ├── test_themes.py     # Theme clustering (Louvain)
│       └── test_worker_protocol.py  # Remote worker HTTP protocol (lines 15490–15558)
│
└── executor/
    └── worker.py              # Standalone remote worker (Colab/GPU host) (lines 15570–15668)
```

---

## 3. Database Schema (SQLite — `recomposer.db`)

**Core schema defined at:** lines 955–1068 (db.py)  
**Migrations (_m1 through _m16) at:** lines 1100–1433  
**Migration runner + `get_db()` at:** lines 1437–1503

### Tables (in dependency order)

| Table | Purpose | Key Columns |
|---|---|---|
| `users` | Named users (shared over LAN) | `id, name, color` |
| `media` | Video/audio source files | `id, title, type, filename, duration, status, added_by` |
| `tracks` | Subtitle tracks per media (multiple per media) | `id, media_id, name, lang_code` |
| `segments` | Individual subtitle lines | `id, media_id, track_id, idx, start_s, end_s, text, gender, gender_source` |
| `folders` | Nested cut folders (parent_id self-ref) | `id, name, parent_id` |
| `cuts` | Named cuts (spans of segments) | `id, media_id, title, note, folder_id, created_by, created_at` |
| `cut_segments` | Ordered segments within a cut | `cut_id, segment_id, position` |
| `tags` | Tag names | `id, name` |
| `cut_tags` | Cut↔tag joins | `cut_id, tag_id` |
| `recompositions` | Sequenced recompositions | `id, title, status (draft/final), created_by` |
| `recomp_cuts` | Ordered cuts in a recomposition | `recomp_id, cut_id, position, audio_mode, dub_id` |
| `jobs` | Background job queue | `id, kind, media_id, status, detail, payload, progress, priority, cancel_requested` |
| `languages` | Dub-capable language registry | `code, name, tts_engine, tts_voice, tts_voice_female, tts_voice_male` |
| `cut_translations` | Translated subtitle sets per cut/language | `id, cut_id, lang_code, source` |
| `translation_segments` | Per-segment translated text | `translation_id, segment_id, text` |
| `dubs` | Generated TTS audio artifacts | `id, translation_id, engine, voice, status, filename, duration_s, voice_gender` |
| `audio_assets` | Background bed audio files | `id, name, filename, folder, tags_json, trim_start_s, loop_start_s/end_s, default_fit, default_gain` |
| `bg_layers` | Per-recomposition background audio layers | `recomp_id, asset_id, from_pos, to_pos, gain, fit` |
| `overlay_tracks` | Subtitle overlays per recomposition | `id, recomp_id, name, style_json` |
| `overlay_events` | Timed text events in overlay tracks | `id, track_id, start_s, end_s, text` |
| `segment_embeddings` | Cached embedding vectors per segment | `segment_id, media_id, text, model, vector_blob` |
| `media_sources` | Relinkable media paths/URLs | `id, media_id, kind, locator, status` |
| `app_settings` | Key-value settings store | `key, value, updated_at` |
| `cut_clusters` | Cached theme cluster results per cut | `cut_id, cluster_id, config_hash, score` |
| `scanned_files` | Idempotency ledger for folder scans | `path, kind, ref_id` |

**Virtual tables:** `segments_fts` (FTS5 exact), `segments_tri` (FTS5 trigram fuzzy)

---

## 4. The Jobs System

**File:** `app/backend/jobs.py` (not shown in full but referenced extensively)  
**Job kinds registered via `@handler(kind)`:** `prepare`, `transcribe`, `export`, `separate`, `dub`, `scan`, `translate_auto`, plus remote-capable kinds  
**Worker executor:** `executor/worker.py` (lines 15570–15668) — polls host over HTTP, runs same handlers

### Job Lifecycle

```
queued → running → done / failed / cancelled / paused
```

- Jobs enqueued via `enqueue(kind, media_id, payload)` from API routes
- Worker claims highest-priority-first: `status=queued ORDER BY priority DESC, id ASC`
- `ctx.report(detail, progress)` → updates `jobs.detail` and `jobs.progress`
- `ctx.check_cancel()` → raises if `cancel_requested=1` (cooperative cancel)
- Heartbeat lease system prevents zombie jobs (lease_until, worker_id)
- Remote worker HTTP endpoints: `POST /api/worker/claim`, `/api/worker/{id}/heartbeat`, `/api/worker/{id}/complete`, `/api/worker/{id}/fail` — protected by `RECOMPOSER_WORKER_TOKEN`
- Remote job kinds controlled by `RECOMPOSER_REMOTE_KINDS` env var
- Pause/resume supported via `_m16_job_pause` migration

---

## 5. API Surface (backend/main.py)

All routes are in `app/backend/main.py`. The frontend calls them via `src/api.js`.

### Media
```
GET  /api/media                          list all media
POST /api/media                          add media (upload / local path / link)
GET  /api/media/{id}                     media detail + tracks
DELETE /api/media/{id}                   delete (owner only)
GET  /api/media/{id}/stream              video/audio streaming (range requests)
POST /api/media/{id}/relink              relink media to a new source path
POST /api/media/{id}/tracks              add subtitle track (upload / path / whisper)
DELETE /api/media/{id}/tracks/{tid}      delete track (protected: must not be last / have cuts)
GET  /api/media/{id}/tracks/{tid}/segments  get segments for a track
PATCH /api/media/{id}/tracks/{tid}/segments/{sid}  edit a segment
DELETE /api/media/{id}/tracks/{tid}/segments/{sid}  delete a segment
POST /api/media/{id}/tracks/{tid}/segments  insert a new segment
```

### Segments / Search
```
GET  /api/search?q=...&media_id=...&track_id=...&smart=true  search segments
GET  /api/media/{id}/tracks/{tid}/segment-vectors            embedding status
```

### Cuts
```
GET  /api/cuts?folder_id=&tag=&media_id=&limit=  list cuts (filterable, limit default 500)
POST /api/cuts                                    create cut from segment range
GET  /api/cuts/{id}                               cut detail
PATCH /api/cuts/{id}                              update title/note/folder/tags
DELETE /api/cuts/{id}                             delete
POST /api/cuts/{id}/favorite                      toggle favorite
GET  /api/cuts/{id}/translations                  list translations
POST /api/cuts/{id}/translations                  create translation
PATCH /api/cuts/{id}/translations/{tid}           update translation
POST /api/cuts/{id}/translations/{tid}/dub        enqueue dub generation
GET  /api/cuts/{id}/translations/{tid}/dubs       list dubs
```

### Folders
```
GET  /api/folders                        list folders
POST /api/folders                        create folder
PATCH /api/folders/{id}                  rename / reparent
DELETE /api/folders/{id}                 delete (cascades to cut folder_id → NULL)
```

### Recompositions
```
GET  /api/recompositions                 list (includes draft/final status)
POST /api/recompositions                 create
GET  /api/recompositions/{id}            detail + sequence
PATCH /api/recompositions/{id}           update title/status
DELETE /api/recompositions/{id}
POST /api/recompositions/{id}/cuts       add cut to sequence
DELETE /api/recompositions/{id}/cuts/{pos}  remove
PATCH /api/recompositions/{id}/cuts/{pos}   update (audio_mode, dub_id)
POST /api/recompositions/{id}/reorder    reorder sequence
POST /api/recompositions/{id}/export     enqueue export job
GET  /api/recompositions/{id}/export/status  poll export status / download link
```

### Assembler
```
GET  /api/assembler/scope?...            scoped cut-ids + breakdowns by folder/tag/media
GET  /api/assembler/sample?cut_ids=...  sample cuts for preview
```

### AI / Semantic
```
GET  /api/ai/status                      embedding + LLM engine availability
POST /api/ai/rank                        rank cuts by semantic similarity to a prompt
POST /api/ai/similar                     recommend cuts similar to a draft set (centroid)
POST /api/ai/compose                     semantic compose: semantic rank → optional LLM ordering
POST /api/ai/cut                         AI-driven topic-segment + propose plan
POST /api/ai/cut/commit                  commit a proposed plan (bulk cut creation)
POST /api/ai/themes                      theme cluster cuts via Louvain (returns clusters)
```

### Segmentation
```
POST /api/segmentation/propose           propose semantic segments (no DB write)
POST /api/segmentation/commit            commit a proposed plan
```

### Background Audio
```
GET  /api/audio-assets                   list beds
POST /api/audio-assets                   upload bed
GET  /api/audio-assets/{id}/audio        stream audio
GET  /api/audio-assets/{id}/preview      render preview at given length/fit
PATCH /api/audio-assets/{id}             update trim/loop/gain/fit/folder/tags
DELETE /api/audio-assets/{id}
GET  /api/recompositions/{id}/bg-layers  list layers
POST /api/recompositions/{id}/bg-layers  add layer
PATCH /api/recompositions/{id}/bg-layers/{lid}  update
DELETE /api/recompositions/{id}/bg-layers/{lid}
```

### Overlay Tracks
```
GET/POST/DELETE /api/recompositions/{id}/overlay-tracks
GET/POST/PATCH/DELETE /api/recompositions/{id}/overlay-tracks/{tid}/events
```

### Jobs
```
GET  /api/jobs                           list jobs (filterable by status, day)
GET  /api/jobs/{id}                      job detail
POST /api/jobs/{id}/cancel               request cancel
POST /api/jobs/{id}/retry                re-queue failed job
POST /api/jobs/{id}/pause                pause job
POST /api/jobs/{id}/resume               resume paused job
POST /api/jobs/reorder                   reprioritise queued jobs
```

### Scan Folders
```
GET  /api/scan-folders                   list registered scan folders
POST /api/scan-folders                   register a new scan folder
DELETE /api/scan-folders/{id}            unregister
POST /api/scan-folders/{id}/scan         enqueue scan job
```

### Settings / Users / Languages
```
GET/POST /api/settings                   read/write app settings
GET  /api/settings/schema                full settings schema (labels, types, options)
GET/POST/DELETE /api/users
GET/POST/DELETE /api/languages
```

### Remote Worker (protected by RECOMPOSER_WORKER_TOKEN)
```
POST /api/worker/claim
POST /api/worker/{id}/heartbeat
POST /api/worker/{id}/complete
POST /api/worker/{id}/fail
```

---

## 6. Key Backend Modules — Detail

### `backend/db.py` (lines 941–1503)
- `SCHEMA` const: base DDL for all core tables (lines 955–1068)
- `TRI_SCHEMA`: trigram FTS5 virtual table + triggers (lines 1071–1087)
- Migrations `_m1`–`_m16` (lines 1100–1433): always append-only, tracked by `PRAGMA user_version`
- `get_db()` (line 1446): thread-local SQLite connection, WAL mode, 30s busy timeout
- `init_db()` (line 1467): called at startup; creates schema + runs pending migrations

### `backend/llm.py` (lines 1822–2004)
- `LLMEngine` Protocol: `complete_json(system, prompt) → dict`
- Providers: `AnthropicEngine`, `OpenAIEngine`, `GeminiEngine`, `OllamaEngine`, `GPT4AllEngine`
- Auto-selection: `get_llm_engine()` picks first configured provider
- Default models (line 1849): `anthropic→claude-opus-4-8`, `openai→gpt-4o-mini`, etc.
- All go through `requests` — no vendor SDKs required

### `backend/segmentation.py` (lines 2006–3157)
- `SegmentationConfig` dataclass (tunable params + presets: `fine/balanced/broad`)
- `propose(db, media_id, track_id, cfg)` → plan dict (no DB writes)
- Divisive algorithm: `_split()` recursively finds highest-cosine-distance boundary
- `embeddings_for_track()`: fetches/upserts cached segment vectors

### `backend/themes.py` (lines 3363+)
- `ThemeConfig`: `similarity_threshold`, `max_edges_per_cut`, `resolution`, etc.
- `_cut_vectors()`: mean of member-segment vectors → cut-level embedding
- Cosine kNN graph → Louvain community detection → theme clusters
- `find_themes(db, cut_ids, cfg)` → list of clusters with representative text

### `backend/ai_ops.py`
- `rank_cuts(db, prompt, cut_ids, limit)`: cosine similarity to a text prompt (lines ~572–587)
- `similar_cuts(db, seed_cut_ids, candidate_cut_ids, limit)`: centroid-based recommendation (lines 590–613)
- `compose(db, prompt, limit, media_ids)`: semantic rank + optional LLM ordering (lines 624–673)

### `backend/ingest.py` (lines 1691–1818)
- `scan(db, folder_row, ctx, enqueue)`: walks registered scan folder
  - Media kind: ingests video/audio, pairs sibling `.srt`/`.vtt` files, enqueues `prepare` job (+ `then_transcribe` if no subs)
  - Audio kind: ingests bg beds, mirrors subdirectory structure into `folder` string
- `scanned_files` ledger ensures idempotent re-scans

### `backend/settings.py` (lines 3161–3271)
- `SCHEMA` dict: all known setting keys, types, defaults, env fallbacks (lines 3179–3225)
- `get(key)`: DB → env var → default resolution order
- `set_many(updates)`: batch write + return all effective values

### `backend/compose.py` (lines 776–936)
- `timeline(cut_durations)` → `[Segment(index, offset_s, dur_s)]`: single source of truth for export timeline
- `render_layer(asset_path, target_dur, fit, gain, out, ...)`: ffmpeg audio bed fitting (loop/stretch/trim)
- `apply_background(base_file, has_video, layers, out)`: mix fitted layers onto export audio

### `backend/engines/separation.py` (lines 4230–4350)
- `SeparationEngine` Protocol: `separate_vocals(input_audio, out_dir) → SeparationResult(vocals, accompaniment)`
- `DemucsEngine`: preferred, uses Demucs model
- `CenterCancelEngine`: stereo-only fallback (degrades quality, refuses mono)
- `get_separation_engine()`: auto-selects based on `demucs` import availability

---

## 7. Frontend Architecture

### Routing (App.jsx — lines 6084–6181)
Tab-based SPA with no URL router. State: `{ tab, mediaId?, recompId?, seg? }`

| Tab ID | Component | Purpose |
|---|---|---|
| `library` | `Library` | Media list + add-media |
| `media` | `MediaView` | Subtitle viewer + editor |
| `cutter` | `Cutter` | Cut-making workspace |
| `cuts` | `CutsPage` (in App.jsx) | All cuts + cross-library search |
| `assembler` | `Assembler` (in App.jsx) | Multi-draft recomposition builder |
| `studio` | `Studio` (in App.jsx) | Sequence editor + export |
| `audio` | `AudioStudio` | Background bed manager |
| `jobs` | `JobsPage` | Job queue management |
| `settings` | `Settings` | App config |

Navigation functions passed as props: `openMedia(id, seg?)`, `openCutter(mediaId, trackId)`, `openStudio(recompId)`

### API Layer (`src/api.js`)
Thin fetch wrapper: `api.get(path)`, `api.post(path, body)`, `api.patch(path, body)`, `api.delete(path)`. Automatically includes the logged-in user's name as a header.

### Theming (`src/appearance.js` + `src/index.css` — lines 6186–6338)
- Three axes: **theme** (dark/light), **accent** (indigo/violet/cyan/emerald/rose), **density** (comfortable/dense)
- Applied via `data-theme`, `data-accent`, `data-density` attributes on `<html>`
- CSS variables: `--z-{50..950}` (zinc scale, inverts in light mode), `--i-{200..700}` (accent scale)
- Tailwind classes like `bg-zinc-900` and `text-indigo-400` map to these variables
- Persisted to `localStorage` as `recomposer_appearance`

### Shared UI Primitives (`src/components/ui.jsx`)
Key exports used everywhere:
- `Picker`: searchable dropdown (used for folder/tag/media filter chips)
- `Spinner`: loading indicator
- `DragBar`: resizable panel divider
- `useResizable(defaultPx)`: hook for draggable panel widths
- `btnCls`, `btnGhost`, `inputCls`: Tailwind class strings for consistent styling

### Component Patterns
- All data fetching done with `useEffect` + `api.get()` (no SWR/React Query)
- Resizable panels via `useResizable` + `DragBar` from `ui.jsx`
- Filter state managed locally per page with chips for active filters
- Jobs polled every 5s from `App.jsx` for the badge count

---

## 8. Adding a New Feature — Integration Points

When building a new feature, follow these integration points:

### Backend: Add a new route
1. Add handler function in `app/backend/main.py`
2. If it needs a new table: add migration `_mN` in `db.py`, append to `MIGRATIONS` list (line 1417–1433)
3. If it spawns background work: register a handler with `@handler('kind_name')` in `jobs.py`
4. Add tests in `app/tests/` using the existing `client` fixture from `conftest.py`

### Frontend: Add a new page/panel
1. Add tab to `TABS` array in `App.jsx` (line 6084)
2. Add conditional render in the `<main>` block (line 6161+)
3. Import your component at the top of `App.jsx`
4. Call `api.get/post/patch/delete` from your component for data access
5. Use primitives from `ui.jsx` for consistent look: `Picker`, `DragBar`, `useResizable`, `btnCls`, `inputCls`
6. Use Tailwind classes mapped to CSS variables (e.g. `bg-zinc-900`, `text-zinc-400`, `border-indigo-500`)

### If the feature needs embeddings
- Use `vectors.py` for storage: `vectors.upsert(seg_id, media_id, text, vector, model)`, `vectors.fetch(ids)`
- Use `engines/embeddings.py`: `get_embedding_engine().embed([texts])` → list of float arrays
- Check `get_embedding_engine() is None` and return a graceful error if unavailable

### If the feature needs an LLM
- Use `llm.py`: `get_llm_engine().complete_json(system, prompt)` → dict
- Will raise if no provider configured; always check `get_llm_engine() is not None`

### If the feature needs media processing
- Use `media_ops.py` for ffmpeg wrappers: `duration(path)`, `_run_ffmpeg(cmd, check_cancel)`
- `media_ops.media_dir(media_id)` → `Path` to that media's folder
- `media_ops.BG_AUDIO_DIR` → background audio storage root
- `bg_audio_path(filename)` → full path to a bg audio file

---

## 9. Testing

Run from `app/`: `python -m pytest tests/`

- **No model downloads needed**: all ML engines swapped with fakes via `conftest.py`
- `conftest.py` provides: `client` (TestClient), `db` (test database), `fake_engine`, `fake_tts`, `fake_translate`, `fake_llm`
- Tests are fast (seconds), use synthetic ffmpeg media
- Pattern: each test file maps to one feature area; test files at lines ~9000–15558 in the dump
- `test_worker_protocol.py` (lines 15490–15558): tests remote worker HTTP auth + job lifecycle

---

## 10. Owner Feature Requests (Current Backlog)

The `adds.md` file (lines 101–181) and `docs/dicussions.md` (lines 4604+) contain extensive owner notes. Key themes relevant to new features:

- **Cutter:** segment boundary control (gap inclusion), favorite cuts + tags, keyboard shortcuts refinement
- **Assembler:** fully dynamic layout (panel drag/resize), basic search panel alongside themes, transcript-style cut view (Descript-like)
- **Studio/Export:** word-level timing control, Descript-style silence removal, face detection for short-form export (vertical crop), per-segment word silencing
- **Jobs:** pause/resume from continuable stages, better progress details
- **Audio:** tag-based filtering in AudioStudio already requested and partially implemented
- **General:** face/scene detection pipeline, WhisperX word-level alignment as default
