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

/** Event, stage and patch, or "" when the batch has none yet. An older analyzer sends no name, only the id. */
export function windowText(batch) {
  return batch.meta_window_name || batch.meta_window_id.split("@")[0].replace("&", " × ");
}

/** In how many milliseconds to ask for the list again, or null for not at all. After a failure the analyzer can come back. */
export function askAgainIn({ items, failed, hidden }) {
  if (hidden) return null;
  if (failed) return 5000;
  return items.some((batch) => batch.readable && !isFinished(batch.status)) ? 3000 : null;
}

/** Whether the page of one batch asks again: until the batch is finished, and not for one that does not exist. */
export function asksForBatchAgain({ httpStatus, status }) {
  return httpStatus !== 404 && !isFinished(status);
}

/**
 * Where the keyboard goes once a list arrived that can have taken away the button it was on: a row's number, "heading",
 * or null for nowhere. Someone who has moved on in the meantime stays where they are.
 */
export function focusAfterList({ wanted, rows, movedOn }) {
  return movedOn || (wanted !== "heading" && !(wanted < rows)) ? null : wanted;
}

/** What to say about the batches that finished between two answers. */
export function finishedText(before, after) {
  const running = new Set(before.filter((batch) => batch.readable && !isFinished(batch.status)).map((batch) => batch.id));
  return after.filter((batch) => running.has(batch.id) && batch.readable && isFinished(batch.status))
    .map((batch) => `${batch.target_team_name || batch.target_team}: ${batchStateText(batch.status, batch.recordings)}, ${recordingsText(batch.recordings)}.`)
    .join(" ");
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

/** The dossier link of a batch in the list, or null while its report holds nothing of the batch. */
export function listedDossierHref(batch) {
  return batch.has_dossier ? dossierHref(batch) : null;
}
