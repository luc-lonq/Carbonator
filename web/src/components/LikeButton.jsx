import { useState } from "react";

// A heart and how many like the map; a click likes it or takes the like back. onChange gets the map with its new likes.
export default function LikeButton({ map, loggedIn, onChange, className = "" }) {
  const [busy, setBusy] = useState(false);

  async function toggle(e) {
    e.stopPropagation(); // not a click on what is under it: the map to zoom on, the menu item
    setBusy(true);
    try {
      const r = await fetch(`/api/maps/${map.id}/like`, { method: map.liked ? "DELETE" : "PUT" });
      if (r.ok) onChange({ ...map, ...(await r.json()) });
    } finally {
      setBusy(false);
    }
  }

  return (
    <button type="button" className={`btn btn-xs gap-1 ${className}`} disabled={!loggedIn || busy} aria-pressed={!!map.liked}
      title={!loggedIn ? "Log in to like" : map.liked ? "Unlike" : "Like"} onClick={toggle}>
      <Heart full={map.liked} />
      <span className="tabular-nums">{map.likes ?? 0}</span>
    </button>
  );
}

export function Heart({ full }) {
  return (
    <svg viewBox="0 0 24 24" className={`size-3.5 ${full ? "text-error" : ""}`} fill={full ? "currentColor" : "none"} stroke="currentColor"
      strokeWidth={2} strokeLinejoin="round" aria-hidden="true">
      <path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1L12 21.2l7.8-7.8 1-1a5.5 5.5 0 0 0 0-7.8z" />
    </svg>
  );
}
