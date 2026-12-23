import { clock } from "./page-state.js";

const SIDES = ["attack", "defense"];
const KILL_FIELDS = ["killer", "victim", "killer_role", "victim_role"];
// With more rounds than this, a cell gives their number. The list behind it has every one.
const NAMED_AT_MOST = 4;
const NEWER_READER = "A newer version of the reader exists.";

function rows(value) {
  return Array.isArray(value) ? value : [];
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
  const claims = [...rows(part?.claims)].sort((a, b) => Number(b.kind === "rounds_won") - Number(a.kind === "rounds_won"));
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
  for (const claim of rows(part?.claims)) {
    for (const row of claim.left_out) {
      const id = roundId(row);
      if (!found.has(id)) {
        found.set(id, { id, map_game_id: row.map_game_id, official_map: row.official_map, round_number: row.round_number,
          clip: clips.get(id) ?? null, round: shown.get(id) ?? null, reasons: [], kinds: new Set() });
      }
      const one = found.get(id);
      one.kinds.add(claim.kind);
      if (!one.reasons.includes(row.reason)) one.reasons.push(row.reason);
    }
  }
  return [...found.values()].map(({ kinds, ...one }) => ({ ...one, ask: one.round ? whatToAsk(one.round, kinds) : [] }));
}

// What is empty is asked for. When nothing is empty, the sources disagree, and only a person can say which is right.
function whatToAsk(round, kinds) {
  const empty = ["winner", "side"].filter((name) => round[name] === null && (name === "side" || kinds.has("rounds_won")));
  const disputed = kinds.has("rounds_won") && !empty.length ? ["winner", "side"] : empty;
  return [...disputed, ...(kinds.has("first_kills") && round.side !== null ? ["kills"] : [])];
}

/** The rounds to ask a person about: those with a clip to look at and a key that a correction can name. */
export function questions(part) {
  const place = new Map(rows(part?.rounds).map((round, index) => [roundId(round), index]));
  return leftOutRounds(part).filter((row) => row.clip && row.round?.key && row.ask.length)
    .sort((a, b) => place.get(a.id) - place.get(b.id));
}

/** The counts as one table for all maps and one for each map. */
export function countTables(claims) {
  const tables = new Map();
  for (const claim of rows(claims)) {
    if (!tables.has(claim.official_map)) tables.set(claim.official_map, { map: claim.official_map, won: {}, known: {}, players: [] });
    const table = tables.get(claim.official_map);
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

/** What a cell says about a count. With few rounds they are named, because "1 of 1" would sound like more than it is. */
export function countText(claim) {
  if (!claim.out_of) return "Unknown";
  const [, figure, share] = claim.text.match(/\b(\d+ of \d+) rounds\b[^(.]*(\(\d+%\))?/) ?? [];
  if (figure === `${claim.count} of ${claim.out_of}`) return share ? `${figure} ${share}` : figure;
  if (claim.kind === "first_kills") return namedRounds(claim.rounds, claim.official_map === null);
  const several = claim.official_map === null;
  return [["Won", claim.rounds], ["lost", claim.against]].filter(([, list]) => list.length)
    .map(([word, list]) => `${word} ${lower(namedRounds(list, several))}`).join(", ").replace(/^lost/, "Lost");
}

function lower(text) {
  return text.replace(/^Round/, "round");
}

export function namedRounds(list, withMap) {
  if (list.length > NAMED_AT_MOST) return `${list.length} rounds`;
  if (!withMap) return `${list.length === 1 ? "Round" : "Rounds"} ${list.map((row) => row.round_number).join(", ")}`;
  return list.map((row) => `${row.official_map} ${row.round_number}`).join(", ");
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

/** The change that keeps a correction to check as it is, or null when only a new correction or none can take its place. */
export function changeToKeep(item, place) {
  if (place.lost) return null;
  if (place.kill) {
    return Object.fromEntries(Object.entries(killValues(place.kill)).filter(([, value]) => value !== null));
  }
  // A kill that is gone and did not happen either needs no correction anymore.
  if (place.rejected) return item.text.includes("no longer reads the kill") ? null : { rejected: true };
  return { complete: true };
}

/** The maps that a person corrected and that an older reader read. The report says so in one of its notices. */
export function hasNewerReader(part, mapLabel) {
  return rows(part?.unknowns).some((text) => text.startsWith(`${mapLabel}: `) && text.endsWith(NEWER_READER));
}

/** What a round says now, in one line. */
export function roundNow(round) {
  return [
    round.winner ? `${round[round.winner]} won` : "winner unknown",
    round.side ? `${round.target_team} on ${round.side}` : "side unknown",
    round.kills.length === 1 ? "1 kill" : `${round.kills.length} kills`,
  ].join(", ");
}

/** What to say after a correction was saved: whether the round counts now, or why it is still left out. */
export function savedText(part, id) {
  const round = roundsById(part).get(id);
  if (!round) return "Saved.";
  const where = `Round ${round.round_number} on ${round.map_label}`;
  const left = leftOutRounds(part).find((row) => row.id === id);
  return left ? `Saved. ${where} is still left out of a count: ${left.reasons.join("; ")}.` : `Saved. ${where} is in every count.`;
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
