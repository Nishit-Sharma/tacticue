export const STATES = {
  in_report: { word: "In the report", tone: "ready" },
  running: { word: "Still running", tone: undefined },
  failed: { word: "Failed", tone: "failed" },
  damaged: { word: "Result damaged", tone: "failed" },
  nothing_found: { word: "No map found", tone: "partial" },
  not_shown: { word: "Not in the report", tone: "partial" },
  left_out: { word: "Left out", tone: undefined },
};

/** One line that says how many recordings there are and what became of them, the usual state first. */
export function recordingsSummary(rows) {
  const parts = Object.entries(STATES)
    .map(([state, { word }]) => [rows.filter((row) => row.state === state).length, word.toLowerCase()])
    .filter(([count]) => count)
    .map(([count, word]) => `${count} ${word}`);
  return `${rows.length} ${rows.length === 1 ? "recording" : "recordings"}${parts.length ? `: ${parts.join(", ")}` : ""}`;
}

export function mapsText(maps) {
  return maps.map((row) => `${row.official_map} vs ${row.opponent}`).join(", ");
}

export function isRecordingList(value) {
  return value === null || value === undefined || (Array.isArray(value) && value.every((row) => (
    row && typeof row === "object" && (row.source_id === null || Number.isInteger(row.source_id)) &&
    ["name", "state", "text"].every((key) => typeof row[key] === "string") && typeof row.left_out === "boolean" &&
    Number.isFinite(row.added_at_ms) && Array.isArray(row.maps) &&
    row.maps.every((map) => typeof map?.official_map === "string" && typeof map.opponent === "string")
  )));
}
