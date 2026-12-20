import { useEffect, useRef, useState } from "react";
import Playfield, { RATIO } from "./Playfield.jsx";
import { starsText } from "./MapList";
import LikeButton from "./LikeButton.jsx";

const GAP = 12; // px between tiles
const LOUDEST = 0.2;
const RATES = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]; // playback speeds

function clock(seconds) {
  const s = Math.floor(seconds || 0);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

// The number of columns that gives n playfields the largest size in a w x h area, and that size.
// 1 map fills the area, 4 make a 2 x 2, 9 a 3 x 3; on a tie, the fewer columns.
export function grid(n, w, h) {
  let best = { cols: 1, width: 0 };
  for (let cols = 1; cols <= n; cols++) {
    const rows = Math.ceil(n / cols);
    const width = Math.min((w - GAP * (cols - 1)) / cols, (h - GAP * (rows - 1)) / rows / RATIO);
    if (width > best.width + 0.5) best = { cols, width: Math.floor(width) };
  }
  return best;
}

// The maps of one generation side by side, in the whole window, played back together on one song.
export default function Viewer({ maps, loggedIn, onClose }) {
  const audio = useRef(null);
  const area = useRef(null);
  const [previews, setPreviews] = useState(null);
  const [song, setSong] = useState(null);
  const [error, setError] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [likes, setLikes] = useState({}); // the maps liked or unliked here, by id
  const [zoomed, setZoomed] = useState(null); // the id of the map shown alone, if any
  const [rate, setRate] = useState(RATES.indexOf(1));
  // low by default, and kept from one preview to the next
  const [volume, setVolume] = useState(() => Number(localStorage.getItem("previewVolume") ?? 0.5));

  useEffect(() => {
    let url;
    // the whole song in memory: seeking works without the server serving byte ranges
    Promise.all([
      Promise.all(maps.map((m) => fetch(`/api/maps/${m.id}/preview`).then((r) => r.json()))),
      fetch(`/api/maps/${maps[0].id}/audio`).then((r) => r.blob()),
    ])
      .then(([previews, blob]) => {
        url = URL.createObjectURL(blob);
        setPreviews(previews);
        setSong(url);
      })
      .catch(() => setError("cannot load the maps"));
    return () => url && URL.revokeObjectURL(url);
  }, [maps]);

  useEffect(() => {
    if (!area.current) return;
    const observer = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    observer.observe(area.current);
    return () => observer.disconnect();
  }, [song]);

  const toggle = () => (audio.current.paused ? audio.current.play() : audio.current.pause());

  useEffect(() => {
    if (audio.current) audio.current.playbackRate = RATES[rate];
  }, [rate, song]);

  useEffect(() => {
    if (audio.current) audio.current.volume = volume * LOUDEST;
    localStorage.setItem("previewVolume", volume);
  }, [volume, song]);

  useEffect(() => {
    const key = (e) => {
      if (e.key === "Escape") (zoomed ? setZoomed(null) : onClose());
      if (e.key === " " && audio.current) {
        e.preventDefault();
        toggle();
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onClose, zoomed]);

  // [map, index of its preview]: all of them, or the zoomed one alone
  const shown = maps.map((m, i) => [m, i]).filter(([m]) => !zoomed || m.id === zoomed);
  const { cols, width } = grid(shown.length, size.w, size.h);
  return (
    <div className="h-screen flex flex-col gap-3 p-3">
      <div className="flex items-center gap-4">
        <button className="btn btn-sm btn-ghost" onClick={onClose}>Back</button>
        <h1 className="font-bold truncate">{maps[0].artist} - {maps[0].title}</h1>
        {song && (
          <>
            <button className="btn btn-primary btn-sm w-20" onClick={toggle}>{playing ? "Pause" : "Play"}</button>
            <input type="range" className="range range-sm grow" min={0} max={duration} step={0.1} value={time}
              onChange={(e) => (audio.current.currentTime = e.target.valueAsNumber)} />
            <span className="tabular-nums text-sm whitespace-nowrap">{clock(time)} / {clock(duration)}</span>
            <label className="flex items-center gap-2 text-sm" title="Volume">
              {/* a speaker */}
              <svg viewBox="0 0 24 24" className="size-5 shrink-0" fill="none" stroke="currentColor" strokeWidth={2}
                strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M11 5 6 9H3v6h3l5 4z" fill="currentColor" />
                {volume > 0 && <path d="M15.5 8.5a5 5 0 0 1 0 7" />}
                {volume > 0.5 && <path d="M19 5a10 10 0 0 1 0 14" />}
              </svg>
              <input type="range" className="range range-xs w-24" min={0} max={1} step={0.05} value={volume} aria-label="Volume"
                onChange={(e) => setVolume(e.target.valueAsNumber)} />
            </label>
            <div className="join" aria-label="Playback speed">
              <button className="btn btn-sm join-item" disabled={rate === 0} onClick={() => setRate((r) => Math.max(0, r - 1))}>-</button>
              <span className="btn btn-sm join-item pointer-events-none tabular-nums w-16">{RATES[rate]}x</span>
              <button className="btn btn-sm join-item" disabled={rate === RATES.length - 1} onClick={() => setRate((r) => Math.min(RATES.length - 1, r + 1))}>+</button>
            </div>
          </>
        )}
      </div>

      {error && <div role="alert" className="alert alert-error">{error}</div>}
      {!error && !song && <span className="loading loading-spinner m-auto" />}
      {song && (
        <>
          <audio ref={audio} src={song} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
            onTimeUpdate={(e) => setTime(e.target.currentTime)} onLoadedMetadata={(e) => setDuration(e.target.duration)} />
          <div ref={area} className="flex-1 min-h-0 flex items-center justify-center">
            {/* exactly cols tiles per row; the last row, when not full, is centered */}
            <div className="flex flex-wrap justify-center" style={{ gap: GAP, width: cols * width + (cols - 1) * GAP }}>
            {width > 0 && shown.map(([m, i]) => (
              <div key={m.id} className="relative" style={{ width }}>
                {/* a click on a map zooms on it, and back */}
                <div className={maps.length > 1 ? (zoomed ? "cursor-zoom-out" : "cursor-zoom-in") : ""}
                  onClick={() => maps.length > 1 && setZoomed(zoomed ? null : m.id)}>
                  <Playfield preview={previews[i]} audioRef={audio} width={width} />
                </div>
                {/* over the top margin of the playfield, where nothing is drawn: no room taken from the maps */}
                <div className="absolute inset-x-0 top-0 flex items-center gap-1 p-1 text-xs pointer-events-none">
                  <span className="grow opacity-70 px-1">Seed {m.settings.seed} · {m.notes} notes · {starsText([m])}</span>
                  {maps.length > 1 && (
                    <button className="btn btn-xs pointer-events-auto" onClick={() => setZoomed(zoomed ? null : m.id)}>
                      {zoomed ? "All maps" : "Zoom"}
                    </button>
                  )}
                  <LikeButton map={{ ...m, ...likes[m.id] }} loggedIn={loggedIn} className="pointer-events-auto"
                    onChange={(liked) => setLikes((l) => ({ ...l, [m.id]: liked }))} />
                  <a className="btn btn-xs pointer-events-auto" href={`/api/maps/${m.id}/osz`}>.osz</a>
                </div>
              </div>
            ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
