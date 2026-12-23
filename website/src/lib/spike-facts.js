import { clock } from "../app/dossier/[team]/page-state.js";

const ROUND_CLOCK_MS = 100_000;
// Each of them follows "because".
const REASONS = {
  not_shown: "the scoreboard was not on screen",
  covered: "part of the screen was covered",
  unclear: "the pictures do not settle it",
  text_failed: "the text on screen could not be read",
  not_read: "the app did not read that moment",
};
const PARTS = [["site", "the site"], ["plant_ms", "the time"], ["planter", "the planter"], ["ending", "how the round ended"]];

const valueOf = (spike, name) => spike[name]?.value ?? null;
const reasonsOf = (facts) => [...new Set(facts.map((fact) => REASONS[fact?.why]).filter(Boolean))];
const isPlantDoubted = (spike) => spike.disagreement?.about === "planted";

function listed(words) {
  return words.length > 1 ? `${words.slice(0, -1).join(", ")} and ${words.at(-1)}` : words[0];
}

function because(reasons) {
  return reasons.length ? `, because ${listed(reasons)}` : "";
}

/** The time on the round clock at the plant, or null where no picture shows it. */
function timeLeft(left) {
  if (!Number.isFinite(left) || left < 0 || left > ROUND_CLOCK_MS) return null;
  const seconds = Math.floor(left / 1000);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

/** The team that was killed, or null where the winner is not certain. */
function killedTeam(round, isPlanted) {
  if (!round.winner || round.official?.differences?.length) return null;
  // Once the Spike is planted, the defenders win only with a defuse.
  if (isPlanted && round.side && (round.winner === "target_team") !== (round.side === "attack")) return null;
  return round[round.winner === "target_team" ? "opponent" : "target_team"];
}

function endingText(round) {
  const isPlanted = valueOf(round.spike, "planted") === true;
  switch (valueOf(round.spike, "ending")) {
    case "detonation": return "It exploded.";
    case "defuse": return "It was defused.";
    case "time": return "Time ran out.";
    case "elimination": return `Everybody on ${killedTeam(round, isPlanted) ?? "one team"} was killed.`;
    default: return null;
  }
}

function plantText(round) {
  const { spike } = round;
  const [site, planter, plantMs] = ["site", "planter", "plant_ms"].map((name) => valueOf(spike, name));
  const left = timeLeft(spike.left_ms);
  return [
    isPlantDoubted(spike) ? "The pictures show a plant" : "Spike planted", site && ` on ${site}`, planter && ` by ${planter}${spike.planter.as_read === true ? " (name not certain)" : ""}`,
    plantMs !== null && ` at ${clock(plantMs)}`, left && `, about ${left} left`, ".",
  ].filter(Boolean).join("");
}

/** What is known about the Spike in one round, or null. isSaidForMap: the map says that most plants are unknown. */
export function spikeText(round, isSaidForMap = false) {
  const { spike } = round;
  if (!spike) return null;
  const planted = valueOf(spike, "planted");
  if (planted === null) {
    // A notice of the round already says what disagrees.
    if (isSaidForMap) return null;
    const unknown = spike.disagreement ? null : `The app could not tell whether the Spike was planted${because(reasonsOf([spike.planted]))}.`;
    return [unknown, endingText(round)].filter(Boolean).join(" ") || null;
  }
  const missing = PARTS.filter(([name]) => valueOf(spike, name) === null && (planted || name === "ending")
    && !(name === "ending" && spike.disagreement));
  return [
    planted ? plantText(round) : "No plant.", endingText(round),
    missing.length ? `Not known: ${listed(missing.map(([, words]) => words))}${because(reasonsOf(missing.map(([name]) => spike[name])))}.` : null,
  ].filter(Boolean).join(" ");
}

/** The mark in the closed row of a round, only for a plant that nothing doubts. */
export function plantMark(round) {
  const { spike } = round;
  if (!spike || valueOf(spike, "planted") !== true || isPlantDoubted(spike)) return null;
  return ["Plant", valueOf(spike, "site")].filter(Boolean).join(" ");
}

/** The part of the recording that shows the plant, or null. The app cuts a clip of it when somebody opens it. */
export function plantStretch(round) {
  const { spike } = round;
  const stretch = spike?.stretch;
  if (!stretch || valueOf(spike, "planted") !== true) return null;
  const { source_id: sourceId, start_ms: startMs, end_ms: endMs } = stretch;
  return [sourceId, startMs, endMs].every(Number.isInteger) && startMs >= 0 && startMs < endMs ? stretch : null;
}

/** One line for a map where it is not known for most rounds whether the Spike was planted, or null. */
export function unknownPlantsText(rounds) {
  const read = rounds.filter((round) => round.spike);
  const unknown = read.filter((round) => valueOf(round.spike, "planted") === null);
  if (unknown.length * 2 <= read.length) return null;
  const counts = new Map();
  for (const round of unknown) for (const reason of reasonsOf([round.spike.planted])) counts.set(reason, (counts.get(reason) ?? 0) + 1);
  const most = Math.max(...counts.values());
  const main = [...counts].filter(([, count]) => count === most).map(([reason]) => reason);
  const why = counts.size > 1 ? because(main).replace("because", "most often because") : because(main);
  return `The app could not tell in ${unknown.length} of ${read.length} ${read.length === 1 ? "round" : "rounds"} whether the Spike was planted${why}.`;
}
