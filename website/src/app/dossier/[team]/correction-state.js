import { clock } from "./page-state.js";

const SIDES = ["attack", "defense"];
const KILL_FIELDS = ["killer", "victim", "killer_role", "victim_role"];
// With more rounds than this, a cell gives their number. The list behind it has every one.
const NAMED_AT_MOST = 4;
const KNOWN_COUNTS = ["rounds_won", "first_kills"];
const KNOWN_UNITS = ["rounds", "deaths"];
const NEWER_READER = "A newer version of the reader exists.";

function rows(value) {
  return Array.isArray(value) ? value : [];
}

/** The counts of the maps with an official match, and those of the others, which stand apart from them. */
function allClaims(part) {
  return [...rows(part?.claims), ...rows(part?.unknown_match?.claims)];
}

/** One round of a map, for a list of rounds or for a link between two parts of the report. */
export function roundId(row) {
  return `${row.map_game_id}:${row.round_number}`;
}

export function roundsById(part) {
  return new Map(rows(part?.rounds).map((round) => [roundId(round), round]));
}

/** The clip of each round. A count of rounds won has the clip of the round's end, so it goes first. */
export function clipsByRound(part) {
  const clips = new Map();
  const claims = allClaims(part).sort((a, b) => Number(b.kind === "rounds_won") - Number(a.kind === "rounds_won"));
  for (const claim of claims) {
    for (const row of [...claim.rounds, ...claim.against, ...claim.left_out]) {
      if (row.clip && !clips.has(roundId(row))) clips.set(roundId(row), row.clip);
    }
  }
  return clips;
}

/** Every round that a count leaves out, once, with its reasons and with what a person can say about it. */
export function leftOutRounds(part) {
  const shown = roundsById(part);
  const clips = clipsByRound(part);
  const found = new Map();
  for (const claim of allClaims(part)) {
    for (const row of claim.left_out) {
      const id = roundId(row);
      if (!found.has(id)) {
        found.set(id, { cells: new Set(), id, map_game_id: row.map_game_id, official_map: row.official_map, round_number: row.round_number,
          clip: clips.get(id) ?? null, round: shown.get(id) ?? null, reasons: [], kinds: new Set() });
      }
      const one = found.get(id);
      one.kinds.add(claim.kind);
      one.cells.add(`${claim.kind}:${claim.official_map}:${claim.side}`);
      if (!one.reasons.includes(row.reason)) one.reasons.push(row.reason);
    }
  }
  return [...found.values()].map(({ kinds, cells, ...one }) => ({ ...one, counts: cells.size, ask: one.round ? whatToAsk(one.round, kinds, part) : [] }));
}

// What is empty is asked for. When nothing is empty, two sources disagree, and only what they disagree about is asked.
function whatToAsk(round, kinds, part) {
  // Only the order of the kills is open, and no other answer about them can settle that.
  const order = kinds.has("first_kills") && rows(round.can_be_first).length > 0;
  const empty = ["winner", "side"].filter((name) => round[name] === null && (name === "side" || kinds.has("rounds_won")));
  if (empty.length) return [...empty, ...(kinds.has("first_kills") && round.side !== null && !round.reviewed && !order ? ["kills"] : [])];
  const differs = whatDiffers(round, part);
  // What a person has said already did not settle it, so asking for it again would not either.
  const disputed = !kinds.has("rounds_won") ? [] : (differs.length ? differs : ["winner", "side"])
    .filter((name) => name !== "kills" && !round.reviewed && !(name in (round.read ?? {})));
  const kills = kinds.has("first_kills") && !round.reviewed && (!kinds.has("rounds_won") || !differs.length || differs.includes("kills"));
  if (order) return disputed.length ? disputed : ["first"];
  return [...disputed, ...(kills ? ["kills"] : [])];
}

/** What the official record or another recording of the same map says differently: winner, side or kills. */
function whatDiffers(round, part) {
  const found = new Set((round.official?.differences ?? []).map(differenceIn));
  for (const other of otherRecordings(round, part)) {
    for (const name of ["winner", "side"]) if (other[name] && round[name] && other[name] !== round[name]) found.add(name);
  }
  return ["winner", "side", "kills"].filter((name) => found.has(name));
}

/** What a sentence about the official record is about. A wrong winner makes the score wrong too. */
export function differenceIn(text) {
  if (/ (as the winner|won|this round), but in /.test(text)) return "winner";
  return / on (attack|defense)$/.test(text) ? "side" : "kills";
}

/** The same round as another recording of the map shows it. Maps with one name in one recording are different maps. */
export function otherRecordings(round, part) {
  return rows(part?.rounds).filter((row) => row.map_game_id !== round.map_game_id && row.official_map === round.official_map &&
    row.round_number === round.round_number && leftOutAsOne(round, row, part));
}

// A count has each round once, so of two recordings of one map only one is in it.
function leftOutAsOne(round, other, part) {
  const counted = new Set(allClaims(part).flatMap((claim) => [...claim.rounds, ...claim.against, ...claim.left_out].map(roundId)));
  return counted.size > 0 && counted.has(roundId(round)) !== counted.has(roundId(other));
}

/** The question which kill of a round came first. With other kills to choose from, it is another question. */
export function orderId(round) {
  return `${roundId(round)}/${rows(round.can_be_first).join("|")}`;
}

/** The kills of a round that can have been its first one, in the order of their times. */
export function firstKillChoices(round) {
  const keys = new Set(rows(round.can_be_first));
  return round.kills.filter((kill) => keys.has(kill.key));
}

/** The rounds to ask a person about: those with a clip to look at and a key that a correction can name. The answers that
 * complete the most counts are asked for first, and those on maps without an official match last. cannotTell has the
 * questions about the first kill that this person cannot answer. */
export function questions(part, cannotTell = new Set()) {
  const unmatched = new Set(part?.unknown_match?.map_game_ids);
  const place = new Map(rows(part?.rounds).map((round, index) => [roundId(round), index]));
  return leftOutRounds(part).filter((row) => row.clip && row.round?.key && row.ask.length &&
    !(row.ask.includes("first") && cannotTell.has(orderId(row.round))))
    .sort((a, b) => Number(unmatched.has(a.map_game_id)) - Number(unmatched.has(b.map_game_id)) || b.counts / b.ask.length - a.counts / a.ask.length || place.get(a.id) - place.get(b.id));
}

/** The counts as one table for all maps and one for each map. */
export function countTables(claims) {
  const tables = new Map();
  for (const claim of rows(claims)) {
    if (!tables.has(claim.official_map)) tables.set(claim.official_map, { map: claim.official_map, won: {}, known: {}, players: [], games: new Set() });
    const table = tables.get(claim.official_map);
    for (const row of [...claim.rounds, ...claim.against, ...claim.left_out]) table.games.add(row.map_game_id);
    if (claim.kind === "rounds_won") {
      table.won[claim.side] = claim;
      continue;
    }
    // Every claim about the first kills on one side has the same rounds behind it and the same ones left out.
    table.known[claim.side] ??= claim;
    if (claim.player === null) continue;
    let player = table.players.find((row) => row.player.toLowerCase() === claim.player.toLowerCase());
    if (!player) table.players.push(player = { player: claim.player });
    player[claim.side] = claim;
  }
  return [...tables.values()];
}

/** Whether these rounds are from several maps that a round number, with or without the map's name, cannot tell apart. */
function areMixed(claim) {
  const all = [...claim.rounds, ...claim.against, ...claim.left_out];
  if (claim.official_map !== null) return new Set(all.map((row) => row.map_game_id)).size > 1;
  return new Set(all.map((row) => `${row.official_map} ${row.round_number}`)).size < all.length;
}

/** What a cell says about a count. With few rounds they are named, because "1 of 1" would sound like more than it is. */
export function countText(claim) {
  if (!claim.out_of) return "Unknown";
  const [, figure, share] = claim.text.match(/\b(\d+ of \d+) rounds\b[^(.]*(\(\d+%\))?/) ?? [];
  if (figure === `${claim.count} of ${claim.out_of}`) return share ? `${figure} ${share}` : figure;
  const name = (list) => (areMixed(claim) ? inRounds(list.length) : namedRounds(list, claim.official_map === null));
  if (claim.kind === "first_kills") return name(claim.rounds);
  return [["won", claim.rounds], ["lost", claim.against]].filter(([, list]) => list.length)
    .map(([word, list]) => `${word} ${name(list).replace(/^Round/, "round")}`).join(", ").replace(/^./, (letter) => letter.toUpperCase());
}

export function inRounds(count) {
  return `${count} ${count === 1 ? "round" : "rounds"}`;
}

export function namedRounds(list, withMap) {
  if (list.length > NAMED_AT_MOST) return inRounds(list.length);
  if (!withMap) return `${list.length === 1 ? "Round" : "Rounds"} ${list.map((row) => row.round_number).join(", ")}`;
  return list.map((row) => `${row.official_map} ${row.round_number}`).join(", ");
}

/** Every round whose first kill is known, by the team that had it, from the counts of all players on one side. */
export function allFirstKills(table, side) {
  const claim = table.known[side];
  const known = [...claim.rounds, ...claim.against];
  const ours = new Set(table.players.flatMap((row) => row[side]?.rounds ?? []).map(roundId));
  return { ...claim, player: null, rounds: known.filter((row) => ours.has(roundId(row))), against: known.filter((row) => !ours.has(roundId(row))) };
}

/** The part without the counts and findings that only a newer app knows, and how many those are. */
export function withoutNewKinds(part) {
  const known = (claims) => claims?.filter((row) => KNOWN_COUNTS.includes(row.kind));
  const claims = known(part.claims);
  const unknown_match = part.unknown_match && { ...part.unknown_match, claims: known(part.unknown_match.claims) };
  const keep = (list) => list.filter((row) => KNOWN_UNITS.includes(row.unit));
  const findings = part.findings && { ...part.findings, highlights: keep(part.findings.highlights), others: keep(part.findings.others) };
  const left = allClaims(part).length - rows(claims).length - rows(unknown_match?.claims).length + (part.findings
    ? part.findings.highlights.length + part.findings.others.length - findings.highlights.length - findings.others.length : 0);
  return left ? { part: { ...part, claims, unknown_match, findings }, left } : { part, left };
}

export function mostlyUnknown(claim) {
  return claim.left_out.length > claim.out_of;
}

export { SIDES };

/** A position in the recording as a person writes it, such as 0:12:03.5 or 12:03, in milliseconds. Null when it is none. */
export function timeFromText(text) {
  const found = String(text).trim().match(/^(?:(\d{1,2}):)?(\d{1,3}):([0-5]?\d)(?:[.,](\d{1,3}))?$/);
  if (!found || (found[1] !== undefined && Number(found[2]) > 59)) return null;
  const [, hours = "0", minutes, seconds, part = ""] = found;
  return (Number(hours) * 3600 + Number(minutes) * 60 + Number(seconds)) * 1000 + Number(part.padEnd(3, "0"));
}

/** The same moment as text that timeFromText reads back without losing anything. */
export function timeText(ms) {
  return `${clock(ms)}.${String(ms % 1000).padStart(3, "0")}`;
}

/** Whether the report knows where a clip of this round starts in the recording. */
export function hasClipTimes(round) {
  return Object.keys(round.clip_starts ?? {}).length > 0;
}

/** The moment in the recording that a clip of this round shows, or null when nobody knows where that clip starts. */
export function momentInClip(round, sha, seconds) {
  const start = Object.hasOwn(round.clip_starts ?? {}, sha) ? round.clip_starts[sha] : null;
  return start === null || !Number.isFinite(seconds) ? null : start + Math.round(seconds * 1000);
}

/** Why a missed kill cannot be saved at this moment, or null. The round and its kills say what fits. */
export function timeProblem(ms, round) {
  if (ms === null) return "Give the time in the recording, such as 0:12:03.";
  if (ms < round.start_ms || ms >= round.end_ms) return `Round ${round.round_number} goes from ${clock(round.start_ms)} to ${clock(round.end_ms)}. Give a time in it.`;
  return null;
}

export function teamName(round, role) {
  return role === "target_team" || role === "opponent" ? round[role] : "team unknown";
}

/** The players that the app or a person named on this map, with their team, for the lists of names in the forms. */
export function knownPlayers(part, mapGameId) {
  const players = new Map();
  for (const round of rows(part?.rounds)) {
    if (round.map_game_id !== mapGameId) continue;
    for (const kill of round.kills) {
      for (const [name, team] of [[kill.killer, kill.killer_team], [kill.victim, kill.victim_team]]) {
        if (!name) continue;
        const teams = players.get(name) ?? new Map();
        if (team) teams.set(team, (teams.get(team) ?? 0) + 1);
        players.set(name, teams);
      }
    }
  }
  // A name that was read on both teams is not proof of either.
  return [...players].map(([name, teams]) => ({ name, team: teams.size === 1 ? [...teams.keys()][0] : null }))
    .sort((a, b) => a.name.localeCompare(b.name));
}

/** A kill in the words of the route, which calls the teams roles. */
export function killValues(kill) {
  return { killer: kill.killer, victim: kill.victim, killer_role: kill.killer_team, victim_role: kill.victim_team };
}

/** What a person changed about a kill, field by field, with what the app had read. */
export function killChanges(kill) {
  if (!kill.corrected) return [];
  const now = killValues(kill);
  return KILL_FIELDS.filter((name) => (kill.read?.[name] ?? null) !== now[name]).map((name) => ({ name, read: kill.read?.[name] ?? null }));
}

export function isAddedKill(kill) {
  return Boolean(kill.corrected) && KILL_FIELDS.every((name) => (kill.read?.[name] ?? null) === null);
}

export function killText(kill) {
  return `${kill.killer || "Unknown player"} killed ${kill.victim || "an unknown player"}`;
}

/** The round that a correction to check is about, and the kill in it, as far as the report still shows them. */
export function placeOfCheck(part, item) {
  const [kind, moment] = item.key.split(":");
  const ms = Number(moment);
  const own = rows(part?.rounds).filter((round) => round.map_game_id === item.map_game_id);
  for (const round of own) {
    if (round.key === item.key) return { kind, round, kill: null, rejected: null };
    const kill = round.kills.find((row) => row.key === item.key && row.corrected);
    const rejected = rows(round.rejected_kills).find((row) => row.key === item.key);
    if (kill || rejected) return { kind, round, kill: kill ?? null, rejected: rejected ?? null };
  }
  const round = own.find((row) => row.start_ms <= ms && ms < row.end_ms) ?? null;
  return { kind, round, kill: null, rejected: null, lost: true };
}

/** What a person says who confirms a round as it is shown. A side that nobody read for this round becomes their word, because
 * it could change with the other rounds. */
export function confirmation(round) {
  return { complete: true, ...(round.side_from ? { side: round.side } : {}) };
}

/** The change that keeps a correction to check as it is, or null when only a new correction or none can take its place. */
export function changeToKeep(item, place) {
  if (place.lost || item.about === "first") return null;
  if (place.kill) {
    return Object.fromEntries(Object.entries(killValues(place.kill)).filter(([, value]) => value !== null));
  }
  // A kill that is gone and did not happen either needs no correction anymore.
  if (place.rejected) return item.text.includes("no longer reads the kill") ? null : { rejected: true };
  return confirmation(place.round);
}

/** The maps that can be read again with a newer reader. Reports before the field for it say so only in a notice. */
export function mapsToReadAgain(part) {
  if (part?.read_again) return part.read_again;
  const maps = new Map(rows(part?.rounds).map((round) => [round.map_game_id, round.map_label]));
  return [...maps].filter(([, label]) => rows(part.unknowns).some((text) => text.startsWith(`${label}: `) && text.endsWith(NEWER_READER)))
    .map(([map_game_id, map_label]) => ({ map_game_id, map_label }));
}

/** Why nothing stands out, in one line. The report's own words, with the numbers, are longer. */
export function whyNothing({ counted, maps, compared }) {
  if (counted === 0) return "Nothing stands out: no round can be counted yet.";
  if (maps === 1) return "Nothing stands out: all rounds that count are from one map.";
  if (compared > 0) return "Nothing stands out: luck could explain every result with enough rounds.";
  return "Nothing stands out: there is too little to tell a habit from luck.";
}

/** What a form for a kill holds: what was read or saved, with what was typed over it. A team follows its player's name
 * until somebody chooses it by hand. */
export function killFields(before, typed, players) {
  const teamOf = (name) => players.find((row) => row.name.toLowerCase() === String(name ?? "").trim().toLowerCase())?.team ?? null;
  const isNew = KILL_FIELDS.every((name) => before[name] === null);
  const isTyped = (name) => typed[name] !== undefined && typed[name].trim() !== (before[name] ?? "");
  const fields = { killer: typed.killer ?? before.killer, victim: typed.victim ?? before.victim };
  for (const name of ["killer", "victim"]) {
    fields[`${name}_role`] = typed[`${name}_role`] ?? (isTyped(name) ? teamOf(typed[name]) : null) ?? before[`${name}_role`];
  }
  for (const [name, other] of [["killer_role", "victim_role"], ["victim_role", "killer_role"]]) {
    if (isNew && !fields[name] && fields[other]) fields[name] = fields[other] === "target_team" ? "opponent" : "target_team";
  }
  return fields;
}

/** Only what differs from what the report says now. Typing a name again is no correction. */
export function killChange(before, fields) {
  return Object.fromEntries(KILL_FIELDS.map((name) => [name, (fields[name] ?? "").trim()]).filter(([name, value]) => value !== (before[name] ?? "")));
}

/** Everything that a person had said about this round or kill, to say it again after an undo. */
function whatWasSaid(round, key) {
  if (key === round.key) {
    return { ...Object.fromEntries(Object.keys(round.read ?? {}).map((name) => [name, round[name]])),
      ...(round.reviewed ? { complete: true } : {}), ...(round.first_said ? { first: round.first_said } : {}) };
  }
  if (rows(round.rejected_kills).some((row) => row.key === key)) return { rejected: true };
  const kill = round.kills.find((row) => row.key === key);
  if (!kill?.corrected) return null;
  const now = Object.entries(killValues(kill)).filter(([, value]) => value !== null);
  const changed = killChanges(kill).map(({ name }) => name);
  // A person can also have said just what the app had read.
  return Object.fromEntries(now.filter(([name]) => !changed.length || changed.includes(name)));
}

/** The change that takes a change back, to what the round said before it. */
export function changeBack(round, key, change) {
  if (change === null) return whatWasSaid(round, key);
  if (key === round.key) {
    const before = (name) => (name === "complete" ? round.reviewed || null : name === "first" ? round.first_said ?? null
      : name in (round.read ?? {}) ? round[name] : null);
    return Object.fromEntries(Object.keys(change).map((name) => [name, before(name)]));
  }
  const kill = round.kills.find((row) => row.key === key);
  if (!kill?.corrected) return null;
  const now = killValues(kill);
  return Object.fromEntries(Object.keys(change).map((name) => [name, name === "rejected" ? null : now[name]]));
}

/** Whether nothing but this change happened to the round. If not, somebody else changed it too, and nobody here saw that. */
export function onlyThisChange(before, after, key, change) {
  if (!before || !after) return false;
  const others = (round) => JSON.stringify([
    ...["winner", "side"].filter((name) => key !== round.key || (change && !(name in change))).map((name) => round[name]),
    ...["kills", "rejected_kills"].map((name) => round[name].filter((kill) => kill.key !== key))]);
  if (others(before) !== others(after)) return false;
  // A change can end a confirmation, but only a person can give one.
  if (after.reviewed && !before.reviewed && !(key === after.key && change?.complete)) return false;
  if (after.first_said && after.first_said !== before.first_said && !(key === after.key && change?.first)) return false;
  if (key === after.key) {
    if (change?.complete && !after.reviewed) return false;
    if (change?.first && after.first_said !== change.first) return false;
    if (after.first_said && (!change || change.first === null)) return false;
    return change ? ["winner", "side"].every((name) => !change[name] || after[name] === change[name]) : !Object.keys(after.read).length && !after.reviewed;
  }
  const kill = after.kills.find((row) => row.key === key);
  if (!change) return !kill?.corrected && !after.rejected_kills.some((row) => row.key === key);
  if (change.rejected) return !kill;
  return Boolean(kill) && KILL_FIELDS.every((name) => !change[name] || killValues(kill)[name] === change[name]);
}

/** What the report says now about the kill that a form was opened for. */
export function killNow(round, key, words) {
  const kill = round.kills.find((row) => row.key === key);
  if (kill) return words(kill);
  return rows(round.rejected_kills).some((row) => row.key === key) ? "this kill did not happen" : "this kill is not in the round";
}

/** What a round says now, in one line. */
export function roundNow(round) {
  return [
    round.winner ? `${round[round.winner]} won` : "winner unknown",
    round.side ? `${round.target_team} on ${round.side}` : "side unknown",
    round.kills.length === 1 ? "1 kill" : `${round.kills.length} kills`,
  ].join(", ");
}

/** What to say after a correction was saved: whether the round counts now, or why it does not. */
export function savedText(part, id) {
  const round = roundsById(part).get(id);
  if (!round) return "Saved.";
  const where = `Round ${round.round_number} on ${round.map_label}`;
  const left = leftOutRounds(part);
  const own = left.find((row) => row.id === id);
  if (own) return `Saved. ${where} is still not in every count: ${own.reasons.join("; ")}.`;
  if (allClaims(part).some((claim) => [...claim.rounds, ...claim.against].some((row) => roundId(row) === id))) return `Saved. ${where} is in every count.`;
  const [other] = otherRecordings(round, part);
  if (!other) return "Saved.";
  const reasons = left.find((row) => row.id === roundId(other))?.reasons;
  return `Saved. The counts use another recording of round ${round.round_number} on ${round.official_map}.${reasons ? ` It is still not in every count: ${reasons.join("; ")}.` : ""}`;
}

/** The app's refusal in the words of this page: it has loaded the report again by itself, and it knows the teams. */
export function refusalText(message, round, reloaded) {
  let text = message;
  if (reloaded) text = text.replace(/\s*Reload the page[^.]*\./g, "");
  if (round) text = text.replace(/\byour team\b/g, round.target_team).replace(/\bthe opponent\b/g, round.opponent);
  return text.trim();
}

/** Send one correction. The answer says whether it was saved, refused, or whether nobody can tell. */
export async function sendCorrection({ round, key, change, author, saw }, send = fetch) {
  const unsure = "The app did not answer, so the correction may or may not be saved.";
  try {
    const response = await send("/api/workflow/readings/corrections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ map_game_id: Number(round.map_game_id), key, change, author, reason: "Corrected in the report.", saw }),
    });
    const payload = await response.json();
    if (response.ok) return { saved: true };
    const detail = typeof payload?.detail === "string" && payload.detail ? payload.detail : "The correction was not saved. Try again.";
    return { saved: false, refused: response.status === 400, message: detail };
  } catch {
    return { saved: false, refused: false, message: unsure };
  }
}
