const AWAITING_REVIEW = "per-kind Round coverage";

function rows(value) {
  return Array.isArray(value) ? value : [];
}

// "evaluated" is the only state in which an empty list means that nothing was found.
export function patternState(dossier) {
  const unknowns = dossier?.pattern_library?.unknowns;
  if (!Array.isArray(unknowns) || !rows(dossier?.round_explorer?.rounds).length) return "not_checked";
  if (unknowns.some((row) => String(row).includes(AWAITING_REVIEW))) return "awaiting_review";
  return unknowns.length ? "not_checked" : "evaluated";
}

export function emptyPatternText(state, subject, nothingFound) {
  if (state === "evaluated") return nothingFound;
  if (state === "awaiting_review") {
    return `${subject}: not shown yet. These rounds still need a full review for each type of play. Until then, a count could mislead you.`;
  }
  return `${subject}: not checked yet. There are no finished round reviews to compare.`;
}

export function roundIdFromHash(hash) {
  const id = String(hash).slice(1);
  return /^round-[0-9a-f-]+$/.test(id) ? id : null;
}

// Any other click asks the browser for a new tab, a new window or a download.
export function isPlainClick(event) {
  return event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey;
}
