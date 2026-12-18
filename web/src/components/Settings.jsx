import { useState } from "react";
import Field from "./Field.jsx";

// The options of the CLI: empty = automatic, from the BPM. [name, label, help, min, max, step]
const NUMBERS = [
  ["density", "Density", "notes per grid step: 0.3 sparse, 0.5 dense", 0, 1, 0.01],
  ["sliders", "Sliders", "slider share: usually 0.2 to 0.3", 0, 1, 0.01],
  ["bursts", "Bursts", "burst share: 0 none, 0.08 a few, 0.2 many", 0, 1, 0.01],
  ["combos", "New combos", "share of notes opening a new combo: 0.2 to 0.45", 0, 1, 0.01],
  ["jumps", "Jumps (px)", "average jump size", 1, 1000, 1],
  ["contrast", "Contrast (px)", "difference between calm and intense passages", 1, 1000, 1],
  ["bpm", "BPM", "if the detected BPM is wrong", 30, 600, "any"],
  ["offset", "Offset (ms)", "time of a first beat, with the BPM", undefined, undefined, "any"],
  ["seed", "Seed", "random if empty; a seed n gives the maps n, n+1, n+2...", 0, undefined, 1],
];
const CHOICES = [
  ["cross_screen", "Cross screen", "jumps from one edge to the other (yes by default if bpm < 230)"],
  ["triplets", "Triplets", "if 1/3 rhythms are not detected properly"],
];

export default function Settings() {
  const [bpm, setBpm] = useState("");
  return (
    <details className="collapse collapse-arrow bg-base-100 mt-2">
      <summary className="collapse-title">Settings (empty = automatic, from the BPM)</summary>
      <div className="collapse-content grid sm:grid-cols-3 gap-x-4">
        {NUMBERS.map(([name, label, help, min, max, step]) => (
          <Field key={name} label={label} help={help}>
            <input name={name} type="number" min={min} max={max} step={step} placeholder={name === "seed" ? "random" : "auto"}
              className="input w-full" disabled={name === "offset" && !bpm}
              onChange={name === "bpm" ? (e) => setBpm(e.target.value) : undefined} />
          </Field>
        ))}
        {CHOICES.map(([name, label, help]) => (
          <Field key={name} label={label} help={help}>
            <select name={name} className="select w-full" defaultValue="">
              <option value="">auto</option>
              <option value="true">yes</option>
              <option value="false">no</option>
            </select>
          </Field>
        ))}
      </div>
    </details>
  );
}
