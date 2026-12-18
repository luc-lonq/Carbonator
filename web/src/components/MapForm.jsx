import { useState } from "react";
import Field from "./Field.jsx";
import Settings from "./Settings.jsx";

function errorText(body) {
  const d = body?.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map((e) => `${e.loc.at(-1)}: ${e.msg}`).join(", ");
  return "something went wrong";
}

export default function MapForm({ onCreated }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [last, setLast] = useState(null);

  async function submit(e) {
    e.preventDefault();
    const form = new FormData(e.target);
    for (const [k, v] of [...form]) if (v === "") form.delete(k);
    setBusy(true);
    setError(null);
    setLast(null);
    try {
      const r = await fetch("/api/maps", { method: "POST", body: form });
      const body = await r.json().catch(() => null);
      if (!r.ok) throw new Error(errorText(body));
      setLast(body);
      onCreated();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="card bg-base-200 card-body">
      <h2 className="card-title">New map</h2>
      <div className="grid sm:grid-cols-3 gap-x-4">
        <Field label="Song (mp3 or ogg, 20 MB max)">
          <input name="song" type="file" accept=".mp3,.ogg" required className="file-input w-full" />
        </Field>
        <Field label="Title">
          <input name="title" required maxLength={200} className="input w-full" />
        </Field>
        <Field label="Artist">
          <input name="artist" required maxLength={200} className="input w-full" />
        </Field>
      </div>

      <Settings />

      <div className="card-actions items-center mt-4">
        <button className="btn btn-primary" disabled={busy}>
          {busy && <span className="loading loading-spinner" />}
          {busy ? "Generating..." : "Generate"}
        </button>
      </div>
      {error && <div role="alert" className="alert alert-error">{error}</div>}
      {last && (
        <div role="status" className="alert alert-success">
          <span>{last.artist} - {last.title}: {last.notes} notes.</span>
          <a className="btn btn-sm" href={`/api/maps/${last.id}/osz`}>Download the .osz</a>
        </div>
      )}
    </form>
  );
}
