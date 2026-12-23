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

// Strengths and weaknesses come from the results of reviewed rounds, which need no further review.
export function resultState(dossier) {
  return rows(dossier?.round_explorer?.rounds).length ? "evaluated" : "not_checked";
}

export function emptyPatternText(state, subject, nothingFound) {
  if (state === "evaluated") return nothingFound;
  if (state === "awaiting_review") {
    return `${subject}: not shown yet. These rounds still need a full review for each type of play. Until then, a count could mislead you.`;
  }
  return `${subject}: not checked yet. There are no finished round reviews to compare.`;
}

// The router hands over the name as it stands in the address, still encoded. Null means that nobody can read it.
export function teamFromAddress(segment) {
  try {
    return typeof segment === "string" ? decodeURIComponent(segment) : "";
  } catch {
    return null;
  }
}

export function roundIdFromHash(hash) {
  const id = String(hash).slice(1);
  return /^round-[0-9a-f-]+$/.test(id) ? id : null;
}

// Opens the round that a link names. The page left behind remembers the link, so that Back can return the focus to it.
export function followRoundLink(view, linkId, roundId, openRound) {
  view.history.replaceState({ ...view.history.state, roundLink: linkId }, "");
  // Before the jump, so that Back returns to this link.
  view.history.pushState(null, "", `#${roundId}`);
  openRound(roundId);
}

// Where the focus goes when the address changes: after Back to the link that led to the round just left, or else to the
// round in the address.
export function placeAfterMove(view, oldAddress, openRound) {
  const link = view.document.getElementById(view.history.state?.roundLink ?? "");
  // The browser puts the page back where it was.
  if (link && link.hash === new URL(oldAddress).hash) return link.focus({ preventScroll: true });
  const id = roundIdFromHash(view.location.hash);
  if (id) openRound(id);
}

// Any other click asks the browser for a new tab, a new window or a download.
export function isPlainClick(event) {
  return event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey;
}

// The rounds the app read are the only content of a report nobody reviewed yet, so they lead it. Reviewed rounds come first
// as soon as there are any.
export function appRoundsPlace(dossier) {
  const part = dossier?.machine_read_rounds;
  if (!rows(part?.rounds).length && !rows(part?.unknowns).length) return null;
  return rows(dossier.round_explorer?.rounds).length ? "after_reviewed" : "first";
}

// What the head of a report says about it as a whole. "partial" alone would let one without a round pass for a report.
export function reportState(dossier) {
  const missing = dossier.results_missing ? [dossier.results_missing] : [];
  if (!rows(dossier.machine_read_rounds?.rounds).length && !rows(dossier.round_explorer?.rounds).length) {
    return { text: "No rounds saved", tone: "partial", alerts: missing.length ? missing : ["No round is saved in this report. What the app knows about the reason is below."] };
  }
  if (!dossier.partial) return { text: "Ready", tone: "ready", alerts: [] };
  return { text: "Partial dossier", tone: "partial", alerts: [...missing, ...rows(dossier.machine_read_rounds?.maps_not_read),
    "This dossier is partial. Critical review or analysis stages are still incomplete; unknowns remain explicit below."] };
}

export function roundsByMap(rounds) {
  const maps = new Map();
  for (const round of rows(rounds)) maps.set(round.map_game_id, [...(maps.get(round.map_game_id) || []), round]);
  return [...maps.values()];
}

// The maps in the order they are shown: those with an official match first, then the group without one.
export function mapGroups(part) {
  const unmatched = new Set(part.unknown_match?.map_game_ids);
  const maps = roundsByMap(part.rounds);
  return {
    matched: maps.filter(([first]) => !unmatched.has(first.map_game_id)),
    unmatched: maps.filter(([first]) => unmatched.has(first.map_game_id)),
  };
}

export function onlyUnmatched(part) {
  return Boolean(part?.unknown_match) && !mapGroups(part).matched.length;
}

export function clock(ms) {
  if (!Number.isFinite(ms)) return "unknown";
  const seconds = Math.floor(ms / 1000);
  const two = (value) => String(value).padStart(2, "0");
  return `${Math.floor(seconds / 3600)}:${two(Math.floor(seconds / 60) % 60)}:${two(seconds % 60)}`;
}

export function winnerText(round) {
  return round.winner ? `${round[round.winner]} won` : "Winner unknown";
}

export function scoreText(round) {
  const score = round.score_after;
  return score ? `${round.target_team} ${score.target_team} : ${score.opponent} ${round.opponent}` : "Score unknown";
}

export function killCountText(kills) {
  return kills.length ? `${kills.length} ${kills.length === 1 ? "kill" : "kills"}` : "No kills read";
}

// Why a map has no kills at all. No other map in the report has the same label.
export function noKillsReason(part, rounds) {
  if (rounds.some((round) => round.kills.length)) return null;
  return rows(part.unknowns).find((text) => text.startsWith(`${rounds[0].map_label}: no kills were read`)) ?? null;
}

// What could not be read from a whole recording, such as its Spike. The name is needed only beside another recording.
export function recordingNotes(part) {
  const notes = rows(part.screen_readings).filter((row) => row?.text);
  const names = new Set([...rows(part.rounds), ...notes].map((row) => row.recording));
  return [...new Set(notes.map((row) => (names.size > 1 ? `${row.recording}: ${row.text}` : row.text)))];
}

// Reports of older analyses do not know what kind their notices are.
export function isPartlyRead(round) {
  return round.partly_read ?? round.unknowns.length > 0;
}

// The notices of one map's rounds with one line per kind, or two where only some of them are about kills. A notice
// without a line of its own kind stands there in full.
export function missingLines(rounds) {
  const lines = new Map();
  for (const round of rounds) {
    for (const { kind, line, text } of rows(round.notices)) {
      const key = line ? `kind:${kind}:${line}` : `text:${text}`;
      if (!lines.has(key)) lines.set(key, { key, text: (line ?? text).replace(/\.$/, ""), rounds: [] });
      const found = lines.get(key).rounds;
      if (!found.includes(round)) found.push(round);
    }
  }
  return [...lines.values()];
}

// end_ms is the last moment the round was seen, which is not its end.
export function roundTimesText(round) {
  const { live_start_ms: live, resolution_ms: end } = round;
  if (live !== null && end !== null) return `Live from ${clock(live)} to ${clock(end)}.`;
  if (live !== null) return `Live from ${clock(live)}, end unknown. Last seen at ${clock(round.end_ms)}.`;
  if (end !== null) return `First seen at ${clock(round.start_ms)}, start of play unknown. Ended at ${clock(end)}.`;
  return `Seen from ${clock(round.start_ms)} to ${clock(round.end_ms)}. Start of play and end unknown.`;
}

export function clipStartSeconds(kill) {
  return Math.max(0, kill.timestamp_ms - kill.clip_start_ms - 2000) / 1000;
}
