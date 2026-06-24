/* Audio-Visual Annotator — single-file React UI (no build step; Babel-transformed in browser).
   Surfaces the whole pipeline: run any stage with any engine+config (Stage Inspector), then
   inspect/correct results — the Descript-style transcript editor, the character cast review,
   and the scene/shot timeline. Mirrors the backend's inspect/run/edit/regenerate loop. */
const { useState, useEffect, useRef, useCallback } = React;

// --- api helpers --------------------------------------------------------------------
async function api(method, url, body) {
  const opt = { method, headers: {} };
  if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const r = await fetch(url, opt);
  if (!r.ok) { let t; try { t = await r.text(); } catch (e) { t = r.statusText; } throw new Error(`${r.status}: ${t}`); }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("application/json") ? r.json() : r.text();
}
const fmt = (s) => (s == null ? "—" : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`);
const cls = (...a) => a.filter(Boolean).join(" ");
const PALETTE = ["#5b9dff", "#7ee0a8", "#ffcc66", "#ff9d76", "#c792ea", "#66d9d9", "#f78fb3", "#9ccc65"];

const AUDIO_STAGES = ["vad", "transcribe", "align", "diarize"];
const VIDEO_STAGES = ["shot", "scene", "person", "face"];
const speakerColor = (label, speakers) => {
  const i = speakers.findIndex((s) => s.speaker_label === label);
  return i < 0 ? null : PALETTE[i % PALETTE.length];
};
const SIDEBAR_STORAGE_KEY = "ava.sidebarWidth";
const DEFAULT_SIDEBAR_WIDTH = 360;
const SIDEBAR_MIN_WIDTH = 260;
const SIDEBAR_MAX_WIDTH = 620;

function clampSidebarWidth(width) {
  const pageMax = Math.max(SIDEBAR_MIN_WIDTH, Math.min(SIDEBAR_MAX_WIDTH, window.innerWidth - 420));
  return Math.min(Math.max(width, SIDEBAR_MIN_WIDTH), pageMax);
}

function readSidebarWidth() {
  try {
    const saved = Number(window.localStorage.getItem(SIDEBAR_STORAGE_KEY));
    if (Number.isFinite(saved) && saved > 0) return clampSidebarWidth(saved);
  } catch (e) {}
  return clampSidebarWidth(DEFAULT_SIDEBAR_WIDTH);
}

// --- generic config form from a stage engine's schema -------------------------------
function ConfigForm({ fields, value, onChange }) {
  if (!fields || !fields.length) return <div className="muted" style={{ fontSize: 12 }}>no options</div>;
  const set = (k, v) => onChange({ ...value, [k]: v });
  return (
    <div className="cfg">
      {fields.map((f) => {
        const v = value[f.key] ?? f.default;
        return (
          <React.Fragment key={f.key}>
            <label title={f.help || ""}>{f.label}</label>
            {f.type === "enum" ? (
              <select value={v} onChange={(e) => set(f.key, e.target.value)}>
                {(f.options || []).map((o) => <option key={o} value={o}>{o}</option>)}
              </select>
            ) : f.type === "bool" ? (
              <input type="checkbox" checked={!!v} onChange={(e) => set(f.key, e.target.checked)} />
            ) : (f.type === "int" || f.type === "float") ? (
              <input type="number" value={v} min={f.min} max={f.max}
                step={f.type === "float" ? "any" : 1}
                onChange={(e) => set(f.key, e.target.value === "" ? "" : Number(e.target.value))} />
            ) : (
              <input type="text" value={v} onChange={(e) => set(f.key, e.target.value)} />
            )}
          </React.Fragment>
        );
      })}
    </div>
  );
}

// --- one stage row in the sidebar ---------------------------------------------------
function StagePanel({ stage, schema, activeRun, onRun }) {
  const engines = schema ? schema.engines : {};
  const ids = Object.keys(engines);
  const firstAvail = ids.find((i) => engines[i].available) || ids[0];
  const [engine, setEngine] = useState(firstAvail);
  const [cfg, setCfg] = useState({});
  const [open, setOpen] = useState(false);
  const eng = engines[engine] || engines[firstAvail];
  const status = activeRun ? activeRun.status : null;
  const meta = activeRun ? `${activeRun.engine} · run ${activeRun.id}` : (eng ? eng.label : "No engine");

  return (
    <div className="stage">
      <div className="stage-head">
        <div>
          <div className="stage-title">{stage}</div>
          <div className="stage-meta" title={meta}>{meta}</div>
        </div>
        {status && <span className={cls("pill", status)}>{status}</span>}
      </div>
      <div className="stage-controls">
        <select value={engine || ""} onChange={(e) => { setEngine(e.target.value); setCfg({}); }}>
          {ids.map((i) => <option key={i} value={i} disabled={!engines[i].available}>
            {engines[i].label}{engines[i].available ? "" : " (not installed)"}
          </option>)}
        </select>
        <button className="icon-button" onClick={() => setOpen(!open)} title="Options" aria-label={`${stage} options`}>⚙</button>
        <button className="primary" disabled={!eng || !eng.available}
          onClick={() => onRun(stage, engine, cfg)}>Run</button>
      </div>
      {open && eng && <div className="stage-options">
        <ConfigForm fields={eng.config} value={cfg} onChange={setCfg} />
        {eng.inputs && eng.inputs.length > 0 &&
          <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>needs: {eng.inputs.join(", ")}</div>}
      </div>}
    </div>
  );
}

// --- transcript editor (transcript == EDL) ------------------------------------------
function TranscriptTab({ mediaId, currentTime, seek, toast }) {
  const [doc, setDoc] = useState(null);
  const [fusion, setFusion] = useState(null);
  const [err, setErr] = useState(null);
  const [maxGap, setMaxGap] = useState(0.3);
  const load = useCallback(() => {
    api("GET", `/api/media/${mediaId}/document`).then(setDoc).catch(() => setDoc(null));
    api("GET", `/api/media/${mediaId}/fusion`).then(setFusion).catch(() => setFusion(null));
  }, [mediaId]);
  useEffect(() => { load(); }, [load]);

  const build = () => api("POST", `/api/media/${mediaId}/document/build`).then(setDoc)
    .catch((e) => setErr(String(e)));
  const buildFusion = () => api("POST", `/api/media/${mediaId}/fusion/build`)
    .then((r) => { setFusion(r); load(); toast(`fusion: ${r.tokens_with_speaker} words labelled, ${r.speakers.length} speakers`); })
    .catch((e) => toast(String(e)));
  const toggle = (t) => api("POST", `/api/media/${mediaId}/document/tokens/${t.id}/ignore`,
    { ignored: !t.ignored }).then((r) => setDoc((d) => ({
      ...d, edl: r.edl,
      tokens: d.tokens.map((x) => x.id === t.id ? { ...x, ignored: x.ignored ? 0 : 1 } : x),
    })));
  const fillers = () => api("POST", `/api/media/${mediaId}/document/fillers`, {}).then(() => load());
  const clamp = () => api("POST", `/api/media/${mediaId}/document/clamp-gaps`, { max_gap_s: Number(maxGap) }).then(() => load());
  const doExport = () => api("POST", `/api/media/${mediaId}/export`, {}).then((r) => {
    toast("Export started…");
    const poll = setInterval(() => api("GET", `/api/jobs/${r.job_id}`).then((j) => {
      if (j.status === "done") {
        clearInterval(poll);
        const m = (j.detail || "").split("->").pop().trim();
        const base = m.split(/[\\/]/).pop();
        toast(<span>Exported: <a href={`/exports/${base}`} target="_blank">{base}</a></span>);
      } else if (j.status === "failed") { clearInterval(poll); toast("Export failed: " + j.error); }
    }), 1000);
  });

  if (!doc) return (
    <div className="card">
      <p className="muted">No transcript document yet. Run <b>align</b> (audio pipeline) then build it.</p>
      <button className="primary" onClick={build}>Build transcript document</button>
      {err && <p style={{ color: "var(--danger)" }}>{err}</p>}
    </div>
  );

  const kept = (doc.edl || []).reduce((a, [s, e]) => a + (e - s), 0);
  const words = doc.tokens.filter((t) => t.kind === "word");
  const speakers = (fusion && fusion.speakers) || [];
  const spkLabel = {};
  speakers.forEach((s) => { spkLabel[s.speaker_label] = s.character_label || s.speaker_label; });
  return (
    <div>
      <div className="card row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
        <div className="wrap">
          <button onClick={build} title="re-materialize from the active align run">↻ Rebuild</button>
          <button onClick={fillers}>Remove fillers</button>
          <button onClick={clamp}>Shorten gaps &gt;</button>
          <input type="number" step="0.05" value={maxGap} style={{ width: 64 }}
            onChange={(e) => setMaxGap(e.target.value)} /> s
          <button onClick={buildFusion} title="stamp speaker + scene on every word (needs diarize/face)">⛓ Fuse speakers+scenes</button>
        </div>
        <div className="wrap" style={{ alignItems: "center" }}>
          <span className="muted">{words.length} words · {(doc.edl || []).length} ranges · {kept.toFixed(1)}s kept</span>
          <button className="primary" onClick={doExport}>Export clip</button>
        </div>
      </div>
      {speakers.length > 0 && (
        <div className="card wrap" style={{ alignItems: "center", gap: 12 }}>
          {speakers.map((s, i) => (
            <span key={s.speaker_label} className="row" style={{ gap: 5 }}>
              <span style={{ width: 10, height: 10, borderRadius: 3, background: PALETTE[i % PALETTE.length] }} />
              {spkLabel[s.speaker_label]}
              <span className="muted" style={{ fontSize: 12 }}>{s.speaking_time_s}s</span>
              {s.onscreen_ratio < 0.5 && <span className="pill" title="rarely on screen while speaking">off-screen</span>}
            </span>
          ))}
        </div>
      )}
      <div className="card transcript">
        <div className="muted" style={{ fontSize: 12, marginBottom: 8 }}>
          click a word to cut / restore it · double-click to play from there{speakers.length > 0 ? " · underline = speaker" : ""}
        </div>
        {doc.tokens.map((t) => {
          if (t.kind === "gap") {
            const g = (t.end_s - t.start_s);
            return <span key={t.id} className="gap" title={`gap ${g.toFixed(2)}s`}>{g > 0.4 ? " · " : " "}</span>;
          }
          const playing = currentTime >= t.start_s && currentTime < t.end_s;
          const color = t.speaker_id ? speakerColor(t.speaker_id, speakers) : null;
          const title = t.speaker_id ? `${spkLabel[t.speaker_id] || t.speaker_id}${t.scene_id != null ? ` · scene ${t.scene_id}` : ""}` : undefined;
          return <span key={t.id} title={title}
            className={cls("word", t.ignored && "ignored", playing && "playing")}
            style={color ? { borderBottom: `2px solid ${color}` } : undefined}
            onClick={() => toggle(t)} onDoubleClick={() => seek(t.start_s)}>{t.word} </span>;
        })}
      </div>
    </div>
  );
}

// --- character cast review ----------------------------------------------------------
function CastTab({ mediaId, duration, seek, toast }) {
  const [prof, setProf] = useState(null);
  const [speakBy, setSpeakBy] = useState({});
  const load = useCallback(() => {
    api("GET", `/api/media/${mediaId}/profile`).then(setProf).catch(() => setProf(null));
    api("GET", `/api/media/${mediaId}/fusion`).then((f) => {
      const m = {}; (f.speakers || []).forEach((s) => { if (s.character_id != null) m[s.character_id] = s; });
      setSpeakBy(m);
    }).catch(() => setSpeakBy({}));
  }, [mediaId]);
  useEffect(() => { load(); }, [load]);
  const build = () => api("POST", `/api/media/${mediaId}/profile/build`).then(setProf).catch((e) => toast(String(e)));
  const setLabel = (c, label) => api("PATCH", `/api/media/${mediaId}/profile/characters/${c.id}/label`, { label }).then(setProf);
  const setGender = (c, gender) => api("PATCH", `/api/media/${mediaId}/profile/characters/${c.id}/gender`, { gender }).then(setProf);
  const merge = (keep, drop) => { if (drop) api("POST", `/api/media/${mediaId}/profile/characters/${keep.id}/merge`, { drop_id: Number(drop) }).then(setProf); };

  if (!prof) return (
    <div className="card">
      <p className="muted">No cast yet. Run <b>face</b> (video pipeline) then build the cast list.</p>
      <button className="primary" onClick={build}>Build cast list</button>
    </div>
  );
  const dur = duration || Math.max(...prof.characters.flatMap((c) => (c.timeline || []).map(([, e]) => e)), 1);
  return (
    <div>
      <div className="card row" style={{ justifyContent: "space-between" }}>
        <b>{prof.characters.length} characters</b>
        <button onClick={build} title="regenerate from the active face run (drops manual edits)">↻ Rebuild cast</button>
      </div>
      {prof.characters.map((c, i) => (
        <div className="castcard" key={c.id}>
          <div>
            <div className="row">
              <span style={{ width: 10, height: 10, borderRadius: 3, background: PALETTE[i % PALETTE.length] }} />
              <input type="text" defaultValue={c.label} style={{ maxWidth: 180 }}
                onBlur={(e) => e.target.value !== c.label && setLabel(c, e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && e.target.blur()} />
              <select value={c.gender} onChange={(e) => setGender(c, e.target.value)}>
                {["male", "female", "unknown"].map((g) => <option key={g}>{g}</option>)}
              </select>
              {c.review ? <span className="pill review">review</span> : null}
              {c.gender_source === "manual" && <span className="pill">gender ✎</span>}
            </div>
            <div className="muted" style={{ fontSize: 12, margin: "6px 0" }}>
              {c.screen_time_s}s on screen · {c.n_tracks} tracks
              {speakBy[c.id] && <span> · 🗣 {speakBy[c.id].speaking_time_s}s speaking ({speakBy[c.id].speaker_label})</span>}
            </div>
            <div className="timeline" title="presence timeline (click to seek)">
              {(c.timeline || []).map(([s, e], j) => (
                <div key={j} className="seg" onClick={() => seek(s)}
                  style={{ left: `${(s / dur) * 100}%`, width: `${Math.max(0.6, ((e - s) / dur) * 100)}%`, background: PALETTE[i % PALETTE.length] }} />
              ))}
            </div>
          </div>
          <div style={{ alignSelf: "center" }}>
            <select defaultValue="" onChange={(e) => { merge(c, e.target.value); e.target.value = ""; }} title="merge another character into this one">
              <option value="">merge into…</option>
              {prof.characters.filter((o) => o.id !== c.id).map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
            </select>
          </div>
        </div>
      ))}
    </div>
  );
}

// --- scenes & shots timeline --------------------------------------------------------
function Strip({ items, duration, seek, label }) {
  if (!items || !items.length) return null;
  return (
    <div style={{ marginBottom: 10 }}>
      <div className="muted" style={{ fontSize: 12, marginBottom: 3 }}>{label} ({items.length})</div>
      <div className="timeline">
        {items.map((it, i) => (
          <div key={it.id} className="seg" title={`${label.slice(0, -1)} ${it.idx} [${it.start}-${it.end}]`}
            onClick={() => seek(it.start)}
            style={{ left: `${(it.start / duration) * 100}%`, width: `${Math.max(0.5, ((it.end - it.start) / duration) * 100)}%`, background: PALETTE[i % PALETTE.length] }}>
            {it.idx}
          </div>
        ))}
      </div>
    </div>
  );
}

function ScenesTab({ mediaId, media, duration, seek, onRun }) {
  const [scenes, setScenes] = useState(null);
  const [shots, setShots] = useState(null);
  const [nScenes, setNScenes] = useState(0);
  const load = useCallback(() => {
    api("GET", `/api/media/${mediaId}/stages/scene`).then((r) => setScenes(r.output && r.output.items)).catch(() => setScenes(null));
    api("GET", `/api/media/${mediaId}/stages/shot`).then((r) => setShots(r.output && r.output.items)).catch(() => setShots(null));
  }, [mediaId]);
  useEffect(() => { load(); }, [load]);

  const sceneRun = media && media.stages && media.stages.scene;
  const regroup = () => {
    if (!sceneRun) return;
    onRun("scene", sceneRun.engine, { num_scenes: Number(nScenes), grouping: "osg" });
  };
  return (
    <div className="card">
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
        <b>Scenes & shots</b>
        <button onClick={load} className="ghost">↻</button>
      </div>
      <Strip items={scenes} duration={duration} seek={seek} label="scenes" />
      <Strip items={shots} duration={duration} seek={seek} label="shots" />
      {sceneRun && (
        <div className="row" style={{ marginTop: 10 }}>
          <span className="muted" style={{ fontSize: 12 }}>Force scene count (0 = auto):</span>
          <input type="number" min="0" value={nScenes} style={{ width: 70 }} onChange={(e) => setNScenes(e.target.value)} />
          <button onClick={regroup}>Re-group ({sceneRun.engine})</button>
        </div>
      )}
      {!scenes && <p className="muted">Run the <b>scene</b> stage to see boundaries.</p>}
    </div>
  );
}

// --- app shell ----------------------------------------------------------------------
function App() {
  const [schema, setSchema] = useState(null);
  const [list, setList] = useState([]);
  const [sel, setSel] = useState(null);
  const [media, setMedia] = useState(null);
  const [tab, setTab] = useState("transcript");
  const [job, setJob] = useState(null);
  const [toastMsg, setToastMsg] = useState(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [vdur, setVdur] = useState(0);
  const [sidebarWidth, setSidebarWidth] = useState(readSidebarWidth);
  const videoRef = useRef(null);
  const toast = (m) => { setToastMsg(m); setTimeout(() => setToastMsg(null), 6000); };

  useEffect(() => { api("GET", "/api/stages/schema").then(setSchema); refreshList(); }, []);
  const refreshList = () => api("GET", "/api/media").then(setList);
  const refreshMedia = useCallback(() => { if (sel) api("GET", `/api/media/${sel}`).then(setMedia); }, [sel]);
  useEffect(() => { refreshMedia(); }, [sel, refreshMedia]);

  // poll jobs; refresh media when the worker finishes something
  const lastActive = useRef(false);
  useEffect(() => {
    const t = setInterval(() => api("GET", "/api/jobs").then((js) => {
      const active = js.find((j) => j.status === "queued" || j.status === "running");
      setJob(active || null);
      if (!active && lastActive.current) { refreshMedia(); refreshList(); }
      lastActive.current = !!active;
    }).catch(() => {}), 1500);
    return () => clearInterval(t);
  }, [refreshMedia]);

  useEffect(() => {
    try { window.localStorage.setItem(SIDEBAR_STORAGE_KEY, String(Math.round(sidebarWidth))); } catch (e) {}
  }, [sidebarWidth]);

  useEffect(() => {
    const onResize = () => setSidebarWidth((w) => clampSidebarWidth(w));
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const addMedia = () => {
    const path = prompt("Absolute path to a video/audio file:");
    if (!path) return;
    api("POST", "/api/media", { path }).then((m) => { refreshList(); setSel(m.id); });
  };
  const runStage = (stage, engine, cfg) =>
    api("POST", `/api/media/${sel}/stages/${stage}/run`, { engine, config: cfg, force: false })
      .then((r) => { toast(`${stage}: ${r.status}`); lastActive.current = true; })
      .catch((e) => toast(String(e)));
  const seek = (t) => { if (videoRef.current) { videoRef.current.currentTime = t; videoRef.current.play(); } };
  const duration = (media && media.duration) || vdur || 1;
  const nudgeSidebar = useCallback((delta) => {
    setSidebarWidth((w) => clampSidebarWidth(w + delta));
  }, []);
  const resetSidebar = useCallback(() => {
    setSidebarWidth(clampSidebarWidth(DEFAULT_SIDEBAR_WIDTH));
  }, []);
  const startSidebarResize = useCallback((event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    const startX = event.clientX;
    const startWidth = sidebarWidth;
    const onMove = (moveEvent) => {
      setSidebarWidth(clampSidebarWidth(startWidth + moveEvent.clientX - startX));
    };
    const onUp = () => {
      document.body.classList.remove("resizing-sidebar");
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
    document.body.classList.add("resizing-sidebar");
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }, [sidebarWidth]);

  return (
    <div>
      <header>
        <div className="brand">
          <span className="brand-mark">🎬</span>
          <h1>Audio-Visual Annotator</h1>
        </div>
        <select className="media-picker" value={sel || ""} onChange={(e) => setSel(e.target.value ? Number(e.target.value) : null)}>
          <option value="">— select media —</option>
          {list.map((m) => <option key={m.id} value={m.id}>{m.title || m.path}</option>)}
        </select>
        <button onClick={addMedia}>+ Add media</button>
        <div className="job-status muted">
          {job ? <span><span className="pill running">{job.kind}</span> {job.detail || job.status} {job.progress ? `${Math.round(job.progress * 100)}%` : ""}</span> : "idle"}
        </div>
      </header>
      <main style={{ "--sidebar-width": `${sidebarWidth}px` }}>
        <div className="sidebar">
          {!schema ? <div style={{ padding: 16 }} className="muted">loading…</div> : !sel ?
            <div className="sidebar-empty">
              <b>No media selected</b>
              <div style={{ marginTop: 4 }}>Choose a file to show the pipeline.</div>
            </div> : (
              <div>
                <div className="pipeline-heading"><b>Audio</b><span>{AUDIO_STAGES.length} stages</span></div>
                <div className="stage-list">
                  {AUDIO_STAGES.map((s) => <StagePanel key={s} stage={s} schema={schema.stages[s]}
                    activeRun={media && media.stages && media.stages[s]} onRun={runStage} />)}
                </div>
                <div className="pipeline-heading"><b>Video</b><span>{VIDEO_STAGES.length} stages</span></div>
                <div className="stage-list">
                  {VIDEO_STAGES.map((s) => <StagePanel key={s} stage={s} schema={schema.stages[s]}
                    activeRun={media && media.stages && media.stages[s]} onRun={runStage} />)}
                </div>
              </div>
            )}
        </div>
        <div
          className="sidebar-resizer"
          role="separator"
          aria-label="Resize sidebar"
          aria-orientation="vertical"
          aria-valuemin={SIDEBAR_MIN_WIDTH}
          aria-valuemax={SIDEBAR_MAX_WIDTH}
          aria-valuenow={Math.round(sidebarWidth)}
          tabIndex="0"
          title="Drag to resize. Double-click to reset."
          onPointerDown={startSidebarResize}
          onDoubleClick={resetSidebar}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") { e.preventDefault(); nudgeSidebar(-24); }
            if (e.key === "ArrowRight") { e.preventDefault(); nudgeSidebar(24); }
            if (e.key === "Home") { e.preventDefault(); setSidebarWidth(SIDEBAR_MIN_WIDTH); }
            if (e.key === "End") { e.preventDefault(); setSidebarWidth(clampSidebarWidth(SIDEBAR_MAX_WIDTH)); }
          }}
        />
        <div className="content">
          {!sel ? (
            <div className="empty-state">
              <div style={{ textAlign: "center" }}>
                <b>No media selected</b>
                <div style={{ margin: "6px 0 12px" }}>Add or select a media item.</div>
                <button className="primary" onClick={addMedia}>+ Add media</button>
              </div>
            </div>
          ) : (
            <div>
              <video ref={videoRef} src={`/api/media/${sel}/file`} controls
                onLoadedMetadata={(e) => setVdur(e.target.duration)}
                onTimeUpdate={(e) => setCurrentTime(e.target.currentTime)} />
              <div className="tabs" style={{ marginTop: 12 }}>
                {["transcript", "cast", "scenes"].map((t) =>
                  <button key={t} className={cls(tab === t && "active")} onClick={() => setTab(t)}>
                    {t === "transcript" ? "📝 Transcript" : t === "cast" ? "👥 Cast" : "🎞 Scenes"}
                  </button>)}
              </div>
              {tab === "transcript" && <TranscriptTab mediaId={sel} currentTime={currentTime} seek={seek} toast={toast} />}
              {tab === "cast" && <CastTab mediaId={sel} duration={duration} seek={seek} toast={toast} />}
              {tab === "scenes" && <ScenesTab mediaId={sel} media={media} duration={duration} seek={seek} onRun={runStage} />}
            </div>
          )}
        </div>
      </main>
      {toastMsg && <div className="toast">{toastMsg}</div>}
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
