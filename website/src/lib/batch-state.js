/**
 * How many of a batch's recordings are finished, from its sources. "done" counts every one that ended without an error,
 * also those read only in part and those without any saved round.
 */
export function countRecordings(sources) {
  const having = (status) => sources.filter((row) => row.status === status).length;
  return { total: sources.length, done: having("completed"), failed: having("failed"),
    partly_read: sources.filter((row) => row.stopped).length, no_rounds: sources.filter((row) => row.no_rounds).length };
}

/** What a finished recording lacks and why, or null when nothing is known to be missing. */
export function sourceNote(source) {
  return source.stopped?.text || source.no_rounds || null;
}

/** Why a finished batch lists no map although one was read: the report has them from another run, or does not count them, or the
 * saved results are gone. */
export function keptMapsText(batch) {
  if (!isFinished(batch.status) || batch.map_games.length) return null;
  const names = [...new Set(batch.sources.flatMap((row) => row.report_has || []))];
  if (!names.length && batch.sources.some((row) => row.left_out)) return "This run saved no map, and its recording is left out of the report.";
  return names.length ? `This run saved no map. The report has ${new Intl.ListFormat("en-GB").format(names)} from another run.`
    : batch.sources.some((row) => row.results_missing) ? "The saved results are missing from the app's data folder." : null;
}

/** The state of one recording in plain words. */
export function sourceStateText(source) {
  if (source.stopped) return "read in part";
  return source.no_rounds ? NO_ROUNDS.toLowerCase() : source.status;
}

const NO_ROUNDS = "Finished, no rounds saved";

/** Whether nothing about the batch changes by itself anymore. */
export function isFinished(status) {
  return ["completed", "partial", "failed"].includes(status);
}

/** The state of a batch in plain words. "partial" means that a recording failed or lacks maps, and that can be every one. */
export function batchStateText(status, recordings) {
  if (["completed", "partial"].includes(status) && recordings.no_rounds) {
    return recordings.no_rounds === recordings.done ? NO_ROUNDS : "Partly done";
  }
  if (status === "partial") return recordings.done ? "Partly done" : "Failed";
  return { pending: "Waiting", processing: "Running", completed: "Done", failed: "Failed" }[status] || "State unknown";
}

/** The status whose colour goes with that text. */
export function batchTone(status, recordings) {
  if (status === "completed" && recordings.no_rounds) return "partial";
  return status === "partial" && !recordings.done ? "failed" : status;
}

export function recordingsText({ total, done, failed, partly_read = 0, no_rounds = 0 }) {
  const parts = [`${done - partly_read - no_rounds} of ${total} ${total === 1 ? "recording" : "recordings"} done`];
  if (partly_read) parts.push(`${partly_read}\u00a0read in part`);
  if (no_rounds) parts.push(`${no_rounds}\u00a0without rounds`);
  if (failed) parts.push(`${failed}\u00a0failed`);
  return parts.join(", ");
}

/** Event, stage and patch of a batch or a report, or "" when it has none yet. An older analyzer sends no name, only the id. */
export function windowText({ meta_window_name: name, meta_window_id: id }) {
  return name || NO_MATCH_WINDOWS[id] || id.split("@")[0].replaceAll("-", " ").replace("&", " × ");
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

/** What the address of a report has where no official match gives the event. */
export const NO_MATCH_WINDOWS = { "no-official-match": "No official match (scrim)", "match-not-known": "Match not known yet" };

/** Whether a recording still waits for a person to say which team is the scouted one. */
export function asksForTeam(source) {
  return (source.team_questions || []).some((question) => !question.chosen);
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
