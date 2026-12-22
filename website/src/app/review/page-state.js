// Positions in a recording, written the same way as in the titles the analyzer sends.
export function formatTime(ms) {
  if (!Number.isFinite(ms)) return "Time unknown";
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
  return "No clip or picture was saved for this. Check the recording at this time before you decide.";
}

export function confidenceText(confidence) {
  return Number.isFinite(confidence) ? `${Math.round(confidence * 100)}% confidence` : "Confidence not saved";
}

// Whether the place this was read from was in view.
export function coverageText(coverage) {
  if (coverage === "visible") return "On screen";
  return coverage ? "Not clearly on screen" : "Not saved whether it was on screen";
}

// What a person already decided about one part of an item.
export function decisionText(decision) {
  return { accept: "Already accepted", edit: "Already corrected", reject: "Already rejected" }[decision] || null;
}
