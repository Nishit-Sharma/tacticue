/** How many of a batch's recordings are finished, from the statuses of its sources. */
export function countRecordings(sources) {
  const having = (status) => sources.filter((row) => row.status === status).length;
  return { total: sources.length, done: having("completed"), failed: having("failed") };
}

/** Whether nothing about the batch changes by itself anymore. */
export function isFinished(status) {
  return ["completed", "partial", "failed"].includes(status);
}

/** The state of a batch in plain words. "partial" only means that a recording failed, and that can be every one. */
export function batchStateText(status, recordings) {
  if (status === "partial") return recordings.done ? "Partly done" : "Failed";
  return { pending: "Waiting", processing: "Running", completed: "Done", failed: "Failed" }[status] || "State unknown";
}

/** The status whose colour goes with that text. */
export function batchTone(status, recordings) {
  return status === "partial" && !recordings.done ? "failed" : status;
}

export function recordingsText({ total, done, failed }) {
  const counted = `${done} of ${total} ${total === 1 ? "recording" : "recordings"} done`;
  return failed ? `${counted}, ${failed}\u00a0failed` : counted;
}

/** Patch and stage out of a Meta Window's id, or "" when the batch has none yet. */
export function windowText(metaWindowId) {
  return metaWindowId.split("@")[0].replace("&", " × ");
}

export function missingWindowText(status) {
  return isFinished(status) ? "Not found" : "Being found from the recording";
}

export function batchHref(id) {
  return `/upload?batch=${encodeURIComponent(id)}`;
}

export function dossierHref(batch) {
  return `/dossier/${encodeURIComponent(batch.target_team_name || batch.target_team)}?meta_window_id=${encodeURIComponent(batch.meta_window_id)}`;
}
