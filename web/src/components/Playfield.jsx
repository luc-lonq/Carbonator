import { useEffect, useRef } from "react";

// The osu! playfield is 512 x 384, drawn with a margin: objects may stick out of it.
const WIDTH = 640, HEIGHT = 480, LEFT = 64, TOP = 48;
export const RATIO = HEIGHT / WIDTH;
const COLORS = ["#ff6b6b", "#4dabf7", "#69db7c", "#ffd43b"];
const FADE_OUT = 150; // ms after its end, an object is gone
const GRAPH = 120; // height of the strain graph, at the bottom of the canvas
const TRAIL_MS = 200, TRAIL_POINTS = 26; // how far back the cursor trail goes, and in how many points

// Where the slider ball is at progress p (0 at the head, 1 at the far end, 2 back to the head...).
function ballAt(path, p) {
  const span = Math.floor(p), part = span % 2 ? 1 - (p - span) : p - span;
  const k = part * (path.length - 1), i = Math.min(Math.floor(k), path.length - 2), f = k - i;
  return [path[i][0] + (path[i + 1][0] - path[i][0]) * f, path[i][1] + (path[i + 1][1] - path[i][1]) * f];
}

// Where an object ends: the far end of a slider that slides an odd number of times, the head otherwise.
const endOf = (o) => (o.slides % 2 ? o.path.at(-1) : o.path[0]);

// The cursor of a perfect play at time t: on the slider ball while sliding, else gliding from one object to the next.
export function cursorAt(objects, t) {
  let lo = 0, hi = objects.length; // the first object that starts after t
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (objects[mid].t <= t) lo = mid + 1;
    else hi = mid;
  }
  const prev = objects[lo - 1], next = objects[lo];
  if (!prev) return next.path[0];
  if (t <= prev.end && prev.path.length > 1) return ballAt(prev.path, ((t - prev.t) / (prev.end - prev.t)) * prev.slides);
  const from = endOf(prev);
  if (!next) return from;
  const f = Math.min(1, Math.max(0, (t - prev.end) / (next.t - prev.end)));
  const e = f * f * (3 - 2 * f); // eased: it leaves and lands softly
  return [from[0] + (next.path[0][0] - from[0]) * e, from[1] + (next.path[0][1] - from[1]) * e];
}

function drawCursor(ctx, objects, now, r) {
  const size = r * 0.35;
  ctx.lineCap = "butt"; // round ends would overlap from one piece to the next, and show as beads
  let last = cursorAt(objects, now - TRAIL_MS);
  for (let i = TRAIL_POINTS - 1; i >= 0; i--) {
    const point = cursorAt(objects, now - (i * TRAIL_MS) / TRAIL_POINTS), age = i / TRAIL_POINTS;
    ctx.globalAlpha = 0.6 * (1 - age);
    ctx.strokeStyle = "#ffe066";
    ctx.lineWidth = 2 * size * (1 - age);
    ctx.beginPath();
    ctx.moveTo(...last);
    ctx.lineTo(...point);
    ctx.stroke();
    last = point;
  }
  ctx.globalAlpha = 1;
  circle(ctx, last, size, "#ffe066", "#ffffff", 2);
}

function circle(ctx, [x, y], r, fill, stroke, width = 3) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.stroke();
  }
}

function drawObject(ctx, layer, o, now, { preempt, radius: r }) {
  const color = COLORS[(o.combo - 1) % COLORS.length];
  const appear = o.t - preempt;
  // between 0 and 1: the canvas ignores any other value, and would keep the alpha of the object drawn before
  const alpha = now < o.t ? (now - appear) / Math.min(400, preempt) : 1 - (now - o.end) / FADE_OUT;
  ctx.globalAlpha = Math.min(1, Math.max(0, alpha));
  if (o.path.length > 1) {
    // the body, a white border around a dark track, drawn opaque on its own layer then faded as one:
    // faded stroke by stroke, the white under the track would show through and turn it grey
    const g = layer.getContext("2d");
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, layer.width, layer.height);
    g.setTransform(ctx.getTransform());
    g.lineCap = g.lineJoin = "round";
    g.beginPath();
    o.path.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.strokeStyle = "#ffffff";
    g.lineWidth = 2 * r;
    g.stroke();
    g.strokeStyle = "#1d232a";
    g.lineWidth = 2 * r - 6;
    g.stroke();
    circle(g, o.path.at(-1), r - 3, null, color, 3);
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(layer, 0, 0);
    ctx.restore();
  }
  if (now < o.t) {
    circle(ctx, o.path[0], r - 1.5, color, "#ffffff");
    ctx.fillStyle = "#ffffff";
    ctx.font = `bold ${Math.round(r * 0.9)}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(o.number, o.path[0][0], o.path[0][1] + 1);
    circle(ctx, o.path[0], r * (1 + (3 * (o.t - now)) / preempt), null, color, 2); // the approach circle
  } else if (o.path.length > 1 && now <= o.end) {
    const ball = ballAt(o.path, ((now - o.t) / (o.end - o.t)) * o.slides);
    circle(ctx, ball, r * 0.8, color, "#ffffff");
    circle(ctx, ball, r * 2, null, "#ffffff", 2);
  } else {
    circle(ctx, o.path.at(-1), r - 1.5, color, "#ffffff"); // hit: it fades out
  }
}

// The strain graph as an area over the whole width of the canvas, the song going from left to right.
function strainArea({ start, section, values }, duration) {
  const top = Math.max(...values) || 1, area = new Path2D();
  area.moveTo(0, HEIGHT);
  values.forEach((v, i) => area.lineTo(((start + (i + 0.5) * section) / duration) * WIDTH, HEIGHT - (v / top) * GRAPH));
  area.lineTo(WIDTH, HEIGHT);
  return area;
}

// Behind the map: dim, and a little brighter for the part already played.
function drawStrains(ctx, area, now, duration) {
  ctx.fillStyle = "#ffffff0d";
  ctx.fill(area);
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, (now / duration) * WIDTH, HEIGHT);
  ctx.clip();
  ctx.fillStyle = "#ffffff1f";
  ctx.fill(area);
  ctx.restore();
}

// One map, drawn at the time of the shared audio element, width px wide.
export default function Playfield({ preview, audioRef, width }) {
  const canvas = useRef(null);
  useEffect(() => {
    const ctx = canvas.current.getContext("2d");
    // as many canvas pixels as screen pixels: sharp at any size
    const scale = canvas.current.width / WIDTH;
    let frame, area, areaFor; // the strain graph, built once the song's duration is known
    const layer = document.createElement("canvas"); // where slider bodies are drawn before being faded
    [layer.width, layer.height] = [canvas.current.width, canvas.current.height];
    const draw = () => {
      const now = (audioRef.current?.currentTime ?? 0) * 1000;
      // cleared in real pixels: the canvas is rounded to whole pixels, the scale is not
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalAlpha = 1;
      ctx.clearRect(0, 0, canvas.current.width, canvas.current.height);
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      const duration = (audioRef.current?.duration ?? NaN) * 1000;
      if (preview.strains?.values.length && duration > 0) {
        if (areaFor !== duration) [area, areaFor] = [strainArea(preview.strains, duration), duration];
        drawStrains(ctx, area, now, duration);
      }
      ctx.strokeStyle = "#ffffff22";
      ctx.lineWidth = 1;
      ctx.strokeRect(LEFT, TOP, 512, 384);
      ctx.translate(LEFT, TOP);
      // the earliest objects on top, as in osu!
      const visible = preview.objects.filter((o) => o.t - preview.preempt <= now && now <= o.end + FADE_OUT);
      for (const o of visible.reverse()) drawObject(ctx, layer, o, now, preview);
      if (preview.objects.length) drawCursor(ctx, preview.objects, now, preview.radius);
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [preview, audioRef, width]);
  return (
    <canvas ref={canvas} width={Math.round(width * devicePixelRatio)} height={Math.round(width * RATIO * devicePixelRatio)}
      style={{ width, height: width * RATIO }} className="block bg-base-300 rounded" />
  );
}
