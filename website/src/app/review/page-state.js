// Positions in a recording, written the same way as in the titles the analyzer sends.
export function formatTime(ms) {
  if (!Number.isFinite(ms)) return "Timestamp unknown";
  const seconds = Math.floor(ms / 1000);
  const minutes = Math.floor(seconds / 60);
  const two = (value) => String(value).padStart(2, "0");
  return minutes < 60
    ? `${minutes}:${two(seconds % 60)}`
    : `${Math.floor(minutes / 60)}:${two(minutes % 60)}:${two(seconds % 60)}`;
}

export function placeText(item) {
  const parts = [`Map Game ${item.map_game_id}`];
  if (Number.isInteger(item.round_number)) parts.push(`Round ${item.round_number}`);
  if (Number.isInteger(item.frame_count)) {
    const [start, end] = [formatTime(item.start_ms), formatTime(item.end_ms)];
    parts.push(start === end ? start : `${start} to ${end}`, `${item.frame_count} ${item.frame_count === 1 ? "frame" : "frames"}`);
  }
  return parts.join(" · ");
}

// A kill is one item with two keys, so a link that names either one finds it.
export function itemForHash(items, hash) {
  const key = String(hash || "").replace(/^#/, "");
  return key ? items.find((item) => item.key === key || item.keys?.includes(key)) : undefined;
}

// What to say where an item has no picture or clip. Null means there is nothing to ask for.
export function noEvidenceText(item) {
  if (item.kind === "vision_detection" || item.kind === "vision_observation") return "No clip or picture was saved for this.";
  if (item.not_correctable) return null;
  return "No source frame or clip was attached. Treat this boundary as unknown until it is reviewed in the VOD.";
}
