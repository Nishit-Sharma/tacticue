"use client";

import React from "react";
import { plantStretch } from "@/lib/spike-facts";
import {
  clipsByRound, hasClipTimes, isAddedKill, killChange, killChanges, killFields, killNow, killText, killValues, knownPlayers, momentInClip, onlyThisChange,
  refusalText, roundId, roundNow, roundsById, savedText, sendCorrection, teamName, timeFromText, timeProblem, timeText,
} from "./correction-state";
import { clock } from "./page-state";

const Corrections = React.createContext(null);
const NAME_KEY = "tacticue-corrected-by";
const SLOW_MS = 4000;
const SLOW_TEXT = "Still saving. Cutting a clip can take some seconds.";
const NOTHING = {};
const LEAVE_TEXT = "Something you typed is not saved yet. Leave this page and lose it?";

/** What was typed into the forms and is not saved. It outlives a form that is closed, and two forms about one thing share it. */
function createDrafts() {
  const typed = new Map();
  const kills = new Map();
  const listeners = new Set();
  return {
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    get: (id) => typed.get(id) ?? NOTHING,
    set(id, next) {
      if (Object.keys(next).length) typed.set(id, next);
      else {
        typed.delete(id);
        kills.delete(id);
      }
      listeners.forEach((listener) => listener());
    },
    any: () => typed.size > 0,
    // The kill that a text is about. The report can lose it while the text is not saved.
    keepKill: (round, kill) => kills.set(draftId(round, kill.key), kill),
    killsOf: (round) => [...kills].filter(([id]) => id.startsWith(`${roundId(round)}/`)).map(([, kill]) => kill),
    ofRound: (round) => [...typed.keys()].some((id) => id.startsWith(`${roundId(round)}/`)),
  };
}

export function draftId(round, key) {
  return `${roundId(round)}/${key}`;
}

export function useDraft(id) {
  const { drafts } = useCorrections();
  const typed = React.useSyncExternalStore(drafts.subscribe, () => drafts.get(id), () => NOTHING);
  return [typed, (next) => drafts.set(id, typeof next === "function" ? next(drafts.get(id)) : next)];
}

/** Asks before a page with unsaved text is left, by a link on it or by closing it. */
function useLeaveWarning(drafts) {
  React.useEffect(() => {
    const closing = (event) => { if (drafts.any()) event.preventDefault(); };
    const following = (event) => {
      const link = event.target.closest?.("a[href]");
      if (!link || link.target || !drafts.any() || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      if (link.origin !== window.location.origin || link.pathname === window.location.pathname || window.confirm(LEAVE_TEXT)) return;
      event.preventDefault();
      event.stopPropagation();
    };
    window.addEventListener("beforeunload", closing);
    // Before the page's own router sees the click.
    window.addEventListener("click", following, true);
    return () => {
      window.removeEventListener("beforeunload", closing);
      window.removeEventListener("click", following, true);
    };
  }, [drafts]);
}

export function useCorrections() {
  return React.useContext(Corrections);
}

function savedName() {
  try {
    return window.localStorage.getItem(NAME_KEY) || "";
  } catch {
    return "";
  }
}

/** Asks once who is correcting. Every save waits for the answer, so nothing that was typed is lost. */
function NameDialog({ asking, onAnswer }) {
  const ref = React.useRef(null);
  const inputRef = React.useRef(null);
  const [name, setName] = React.useState("");
  const [missing, setMissing] = React.useState(false);
  React.useEffect(() => {
    if (!asking) return;
    setName(savedName());
    setMissing(false);
    ref.current.showModal();
  }, [asking]);
  return (
    <dialog ref={ref} className="panel name-dialog" aria-labelledby="corrected-by-heading" onClose={() => onAnswer("")}>
      <form className="panel-body stack" noValidate onSubmit={(event) => {
        event.preventDefault();
        if (!name.trim()) {
          setMissing(true);
          inputRef.current.focus();
          return;
        }
        try {
          window.localStorage.setItem(NAME_KEY, name.trim());
        } catch { /* Without storage, the name is asked for again after the page is reloaded. */ }
        onAnswer(name.trim());
        ref.current.close();
      }}>
        <h2 id="corrected-by-heading">Who is correcting?</h2>
        <label className="field" htmlFor="corrected-by">
          <span className="field-label">Your name</span>
          <input ref={inputRef} id="corrected-by" className="input" value={name} maxLength={64} autoComplete="name" autoFocus onChange={(event) => setName(event.target.value)} aria-invalid={missing} aria-describedby="corrected-by-help" />
        </label>
        <p id="corrected-by-help" className="muted">{missing ? "Enter your name first. " : ""}Saved with each correction, so that others see who made it.</p>
        <div className="form-actions">
          <button type="submit" className="primary-button">Continue</button>
          <button type="button" className="secondary-button" onClick={() => ref.current.close()}>Cancel</button>
        </div>
      </form>
    </dialog>
  );
}

/** What every part of the rounds shares: the clips, the one clip that plays, and the way to save a correction. */
export function CorrectionsProvider({ part, reload, children }) {
  const [playing, setPlaying] = React.useState(null);
  const usedClip = React.useRef(null);
  const [said, setSaid] = React.useState({ text: "", turn: 0 });
  const [name, setName] = React.useState("");
  const [asking, setAsking] = React.useState(false);
  const answer = React.useRef(null);
  const [drafts] = React.useState(createDrafts);
  useLeaveWarning(drafts);
  React.useEffect(() => setName(savedName()), []);

  const say = React.useCallback((text) => setSaid((before) => ({ text, turn: before.turn + 1 })), []);
  React.useEffect(() => {
    if (!said.text || said.text === SLOW_TEXT) return undefined;
    const timer = window.setTimeout(() => say(""), 8_000);
    return () => window.clearTimeout(timer);
  }, [said, say]);

  const askName = React.useCallback(() => new Promise((resolve) => {
    answer.current = resolve;
    setAsking(true);
  }), []);

  // One after another. Whoever presses two buttons quickly has seen the first change, because it is their own.
  const line = React.useRef(Promise.resolve());
  const ownChanges = React.useRef(new Map());
  const shownPart = React.useRef(part);
  React.useEffect(() => { shownPart.current = part; }, [part]);
  const correctNow = React.useCallback(async ({ round, key, change, saw }, author) => {
    let seen = saw;
    const before = roundsById(shownPart.current).get(roundId(round));
    // What the page shows now is never an older state.
    if (before?.state !== seen) while (ownChanges.current.has(seen)) seen = ownChanges.current.get(seen);
    let result = await sendCorrection({ round, key, change, author, saw: seen });
    let now = null;
    try {
      now = (await reload()).machine_read_rounds;
    } catch { /* The page keeps what it showed, and the words below say so. */ }
    const after = now && roundsById(now).get(roundId(round));
    // The answer got lost on its way, but the correction did not.
    const wasLost = !result.saved && !result.refused && after?.state !== before?.state && onlyThisChange(before, after, key, change);
    if (wasLost) result = { saved: true };
    if (result.saved) {
      const state = after?.state;
      // An undo can bring an earlier state back, and that one is then the newest again.
      if (state) ownChanges.current.delete(state);
      if (state && state !== seen && onlyThisChange(before, after, key, change)) ownChanges.current.set(seen, state);
      const text = now ? savedText(now, roundId(round)) : "Saved, but the report could not be loaded again. Reload the page to see it.";
      say(wasLost ? `The app's answer got lost, but the report has the correction. ${text}` : text);
      return { saved: true, part: now };
    }
    return { ...result, part: now, message: refusalText(result.message, round, Boolean(now)) };
  }, [reload, say]);
  const correct = React.useCallback(async (what) => {
    const author = name || await askName();
    if (!author) return { cancelled: true };
    const turn = line.current.then(() => correctNow(what, author));
    line.current = turn.catch(() => {});
    return turn;
  }, [name, askName, correctNow]);

  const value = React.useMemo(() => ({
    part, rounds: roundsById(part), clips: clipsByRound(part), playing, setPlaying, usedClip, correct, say, name, askName, drafts,
  }), [part, playing, correct, say, name, askName, drafts]);
  return (
    <Corrections.Provider value={value}>
      {children}
      <NameDialog asking={asking} onAnswer={(given) => {
        setAsking(false);
        if (given) setName(given);
        answer.current?.(given);
        answer.current = null;
      }} />
      <div role="status" className="saved-note" data-shown={Boolean(said.text)}>{said.text}</div>
    </Corrections.Provider>
  );
}

/** Save from one form or button: once at a time, with the reason when it does not work. */
export function useSave() {
  const { correct, say } = useCorrections();
  const [saving, setSaving] = React.useState(false);
  const [slow, setSlow] = React.useState(false);
  const [problem, setProblem] = React.useState(null);
  const busy = React.useRef(false);
  React.useEffect(() => {
    if (!saving) return undefined;
    // Also in the one place that a screen reader listens to from the start.
    const timer = window.setTimeout(() => { setSlow(true); say(SLOW_TEXT); }, SLOW_MS);
    return () => { window.clearTimeout(timer); setSlow(false); };
  }, [saving, say]);
  async function save(what, done) {
    if (busy.current) return;
    busy.current = true;
    setSaving(true);
    setProblem(null);
    try {
      const result = await correct(what);
      if (result.cancelled) return;
      if (result.saved) {
        done?.(result.part, what);
        return;
      }
      say("");
      const now = result.part && roundsById(result.part).get(roundId(what.round));
      setProblem({ message: result.message, changed: Boolean(now) && now.state !== what.round.state });
    } finally {
      busy.current = false;
      setSaving(false);
    }
  }
  return { saving, slow, problem, setProblem, save };
}

/** Why a save did not work. When somebody else was faster, it also says what the report shows now. */
export function SaveState({ state, now, typed = true }) {
  const { saving, slow, problem } = state;
  return (
    <>
      {saving && slow ? <p className="muted">{SLOW_TEXT}</p> : null}
      {problem ? (
        <div role="alert" className="alert" data-tone="error">
          <strong>{problem.message}</strong>
          {problem.changed ? <div>{problem.message.includes(now) ? "" : `The report now says: ${now}. `}{typed ? "What you entered is still here. Save again to replace it." : "Look at it before you try again."}</div> : null}
        </div>
      ) : null}
    </>
  );
}

export function Choice({ legend, options, value, onChange, hint }) {
  const name = React.useId();
  return (
    <fieldset className="choice-row">
      <legend>{legend}{hint ? <span className="muted"> {hint}</span> : null}</legend>
      {options.map(([option, label]) => (
        <label key={option}>
          <input type="radio" name={name} value={option} checked={value === option} onChange={() => onChange(option)} />
          {label}
        </label>
      ))}
    </fieldset>
  );
}

/** The winner and the side of a round. With `ask`, only those are asked, and nothing is chosen beforehand. */
export function RoundForm({ round, ask, onSaved, onCancel }) {
  const state = useSave();
  const [typed, setTyped] = useDraft(draftId(round, round.key));
  const formRef = React.useRef(null);
  const fields = ask ?? ["winner", "side"];
  const shown = (name) => typed[name] ?? (ask ? null : round[name]);
  const read = (name, words) => (ask && round[name] !== null ? `The report says: ${words(round[name])}.` : null);
  function choose(name, value) {
    setTyped((before) => {
      const { [name]: _before, ...others } = before;
      // Back at what the report says is no change. Where it was asked, it is an answer.
      return !ask && value === round[name] ? others : { ...before, [name]: value };
    });
    if (!state.problem?.changed) state.setProblem(null);
  }
  function submit(event) {
    event.preventDefault();
    // Somebody else can have saved the same in the meantime.
    const change = ask ? typed : Object.fromEntries(Object.entries(typed).filter(([name, value]) => value !== round[name]));
    if (!Object.keys(change).length) {
      state.setProblem({ message: ask ? "Choose an answer first." : "Nothing was changed yet." });
      formRef.current.querySelector("input:checked, input")?.focus();
      return;
    }
    state.save({ round, key: round.key, change, saw: round.state }, (part, what) => {
      setTyped(NOTHING);
      onSaved?.(part, what);
    });
  }
  return (
    <form ref={formRef} className="stack correction-form" onSubmit={submit} noValidate aria-label={`Correct round ${round.round_number}`}>
      {fields.includes("winner") ? (
        <Choice legend="Who won this round?" hint={read("winner", (role) => round[role])} value={shown("winner")} onChange={(value) => choose("winner", value)}
          options={[["target_team", round.target_team], ["opponent", round.opponent]]} />
      ) : null}
      {fields.includes("side") ? (
        <Choice legend={`Which side were ${round.target_team} on?`} hint={read("side", (side) => side)} value={shown("side")} onChange={(value) => choose("side", value)}
          options={[["attack", "Attack"], ["defense", "Defense"]]} />
      ) : null}
      {round.reviewed ? <p className="muted">A person confirmed this round. After a change, it has to be confirmed again.</p> : null}
      <SaveState state={state} now={roundNow(round)} />
      <div className="form-actions">
        <button type="submit" className="primary-button" aria-disabled={state.saving}>{state.saving ? "Saving…" : "Save"}</button>
        {onCancel ? <button type="button" className="secondary-button" onClick={() => { setTyped(NOTHING); onCancel(); }}>Cancel</button> : null}
      </div>
    </form>
  );
}

const TEAMS = ["target_team", "opponent"];

/** The names and teams of one kill. Without a kill, it adds one that the app missed. */
export function KillForm({ round, kill, isGone = false, autoFocus = true, onSaved, onCancel }) {
  const { part, drafts, say, usedClip } = useCorrections();
  const state = useSave();
  const id = React.useId();
  const formRef = React.useRef(null);
  const [typed, setTyped] = useDraft(draftId(round, kill?.key ?? "new"));
  const { time = "" } = typed;
  const [wrong, setWrong] = React.useState(null);
  const players = React.useMemo(() => knownPlayers(part, round.map_game_id), [part, round.map_game_id]);
  const before = kill ? killValues(kill) : { killer: null, victim: null, killer_role: null, victim_role: null };
  const fields = killFields(before, typed, players);
  const shown = (name) => fields[name] ?? "";
  const oneTeam = fields.killer_role && fields.killer_role === fields.victim_role;
  const saved = (now, what) => { setTyped(NOTHING); onSaved?.(now, what); };
  React.useEffect(() => { if (autoFocus) formRef.current.querySelector("input")?.focus(); }, [autoFocus]);

  function choose(name, value) {
    setWrong(null);
    if (kill) drafts.keepKill(round, kill);
    setTyped((all) => {
      const { [name]: _before, ...others } = all;
      return value === (name === "time" ? "" : before[name] ?? "") ? others : { ...all, [name]: value };
    });
  }
  function refuse(name, message) {
    setWrong({ name, message });
    formRef.current.querySelector(`[name="${name}"]`)?.focus();
  }
  function takeMoment() {
    const { sha, video, round: of, shownFrom } = usedClip.current ?? {};
    // The report does not know where a clip starts that was cut after it was made.
    const known = of && roundId(of) === roundId(round) ? { clip_starts: { [sha]: shownFrom } } : round;
    // Without a picture on screen, nobody has seen this moment. Then readyState is below 2.
    const ms = video?.isConnected && video.readyState >= 2 ? momentInClip(known, sha, video.currentTime) : null;
    if (ms === null) return refuse("time", "Play a clip of this round and pause it at the kill first.");
    video.pause();
    choose("time", timeText(ms));
    const problem = timeProblem(ms, round);
    if (problem) refuse("time", problem);
    else say(`Time set to ${timeText(ms)}.`);
  }
  function submit(event) {
    event.preventDefault();
    if (state.saving) return;
    const values = killChange(before, fields);
    let key = kill?.key;
    if (!kill) {
      const ms = timeFromText(time);
      const problem = timeProblem(ms, round);
      if (problem) return refuse("time", problem);
      key = `kill:${ms}:`;
    }
    for (const [name, words] of [["killer", "Enter who got the kill."], ["victim", "Enter who was killed."], ["killer_role", "Choose the team of the killer."], ["victim_role", "Choose the team of the player who was killed."]]) {
      if (kill ? values[name] === "" : !values[name]) return refuse(name, words);
    }
    if (!Object.keys(values).length) return refuse("killer", kill && Object.keys(typed).length ? "The report already says this." : "Nothing was changed yet.");
    state.save({ round, key, change: values, saw: round.state }, saved);
  }
  const field = (name, label) => (
    <label className="field" htmlFor={`${id}-${name}`}>
      <span className="field-label">{label}</span>
      <input id={`${id}-${name}`} name={name} className="input" value={shown(name)} maxLength={64} list={`${id}-players`} autoComplete="off" spellCheck={false}
        placeholder={kill && !kill[name] ? "Not read" : undefined} onChange={(event) => choose(name, event.target.value)}
        aria-invalid={wrong?.name === name} aria-describedby={wrong?.name === name ? `${id}-wrong` : undefined} />
    </label>
  );
  const team = (name, label) => (
    <label className="field" htmlFor={`${id}-${name}`}>
      <span className="field-label">{label}</span>
      <select id={`${id}-${name}`} name={name} className="input" value={shown(name)} onChange={(event) => choose(name, event.target.value)}
        aria-invalid={wrong?.name === name} aria-describedby={wrong?.name === name ? `${id}-wrong` : undefined}>
        <option value="" disabled>{kill ? "Not read" : "Choose"}</option>
        {TEAMS.map((role) => <option key={role} value={role}>{round[role]}</option>)}
      </select>
    </label>
  );
  return (
    <form ref={formRef} className="stack correction-form" onSubmit={submit} noValidate aria-label={kill ? `Correct the kill at ${clock(kill.timestamp_ms)}` : `Add a missed kill to round ${round.round_number}`}>
      <datalist id={`${id}-players`}>{players.map((row) => <option key={row.name} value={row.name}>{row.team ? round[row.team] : undefined}</option>)}</datalist>
      {kill ? null : (
        <label className="field" htmlFor={`${id}-time`}>
          <span className="field-label">Time in the recording</span>
          <input id={`${id}-time`} name="time" className="input" value={time} autoComplete="off" placeholder={clock(round.live_start_ms ?? round.start_ms)} onChange={(event) => choose("time", event.target.value)}
            aria-invalid={wrong?.name === "time"} aria-describedby={`${id}-time-help${wrong?.name === "time" ? ` ${id}-wrong` : ""}`} />
          <small id={`${id}-time-help`}>From {clock(round.start_ms)} to {clock(round.end_ms)}. Two kills in one second? Add tenths, such as {clock(round.start_ms)}.5.</small>
        </label>
      )}
      {!kill && (hasClipTimes(round) || plantStretch(round)) ? (
        <div className="form-actions">
          <button type="button" className="secondary-button" aria-describedby={`${id}-moment-help`} onClick={takeMoment}>Use this moment</button>
          <small id={`${id}-moment-help`} className="muted">Pause a clip of this round when the kill line appears, then press this. It gives the time of that picture to about a tenth of a second.</small>
        </div>
      ) : null}
      <div className="kill-fields">
        {field("killer", "Killer")}{team("killer_role", "Team of the killer")}
        {field("victim", "Killed player")}{team("victim_role", "Team of the killed player")}
      </div>
      {oneTeam ? <p className="muted">Both players are on {round[fields.killer_role]} now. Is that right?</p> : null}
      {wrong ? <div id={`${id}-wrong`} role="alert" className="alert" data-tone="error">{wrong.message}</div> : null}
      {round.reviewed ? <p className="muted">A person confirmed this round. After a change, it has to be confirmed again.</p> : null}
      {isGone && !state.problem ? <p className="muted">The report now says: {killNow(round, kill.key, killText)}.</p> : null}
      <SaveState state={state} now={kill ? killNow(round, kill.key, (row) => killWithTeams(row, round)) : roundNow(round)} />
      <div className="form-actions">
        <button type="submit" className="primary-button" aria-disabled={state.saving}>{state.saving ? "Saving…" : kill ? "Save" : "Add this kill"}</button>
        {kill ? <button type="button" className="secondary-button" data-tone="danger" aria-disabled={state.saving} onClick={() => state.save({ round, key: kill.key, change: { rejected: true }, saw: round.state }, saved)}>This kill did not happen</button> : null}
        <button type="button" className="secondary-button" onClick={() => { setTyped(NOTHING); onCancel(); }}>Cancel</button>
      </div>
    </form>
  );
}

export function killWithTeams(kill, round) {
  return `${killText(kill)} (${teamName(round, kill.killer_team)}, ${teamName(round, kill.victim_team)})`;
}

/** One button that saves one change right away. It can be undone in the same place. */
export function ChangeButton({ round, name, change, children, label, saw, onSaved, tone, primary, refuse, inRow = false }) {
  const state = useSave();
  function press() {
    const message = refuse?.();
    if (message) state.setProblem({ message });
    else state.save({ round, key: name, change, saw: saw ?? round.state }, onSaved);
  }
  return (
    <>
      <button type="button" className={`${primary ? "primary-button" : "secondary-button"}${inRow ? " kill-edit" : ""}`} data-tone={tone} aria-disabled={state.saving} onClick={press}>
        {state.saving ? "Saving…" : children}{label ? <span className="sr-only"> {label}</span> : null}
      </button>
      {state.problem || state.slow ? <div className="full-row"><SaveState state={state} now={roundNow(round)} typed={false} /></div> : null}
    </>
  );
}

const KILL_WORDS = { killer: "Killer", victim: "Killed player", killer_role: "Team of the killer", victim_role: "Team of the killed player" };

/** What a person changed about a kill, what the app had read, and the way back. */
export function KillCorrection({ kill, round, onSaved }) {
  if (!kill.corrected) return null;
  const about = `the correction of ${killText(kill)}`;
  if (isAddedKill(kill)) {
    return (
      <div className="corrected-note">
        <span><strong>Added by a person.</strong> The app had not read this kill.</span>
        <ChangeButton round={round} name={kill.key} change={null} label={about} onSaved={onSaved}>Undo</ChangeButton>
      </div>
    );
  }
  const changes = killChanges(kill);
  const words = (row) => (row.name.endsWith("_role") ? teamName(round, row.read) : row.read) || "nothing";
  return (
    <div className="corrected-note">
      <strong>Corrected by a person.</strong>
      {changes.map((row) => (
        <span key={row.name} className="status-line">
          <span>{KILL_WORDS[row.name]}: the app had read {words(row)}.</span>
          {changes.length > 1 ? <ChangeButton round={round} name={kill.key} change={{ [row.name]: null }} label={`only the ${KILL_WORDS[row.name].toLowerCase()} of ${killText(kill)}`} onSaved={onSaved}>Undo this</ChangeButton> : null}
        </span>
      ))}
      <ChangeButton round={round} name={kill.key} change={null} label={about} onSaved={onSaved}>{changes.length > 1 ? "Undo all" : "Undo"}</ChangeButton>
    </div>
  );
}

/** The same for the winner and the side of a round, for its first kill, and for a person's word that it is right. */
export function RoundCorrection({ round, onSaved }) {
  const said = [
    ["winner", "winner", (role) => (role ? `${round[role]} won` : "no winner")],
    ["side", "side", (side) => (side ? `${round.target_team} on ${side}` : "no side")],
  ].filter(([name]) => name in (round.read ?? {}));
  const first = round.first_said ? round.kills.find((kill) => kill.key === round.first_said) : null;
  if (!said.length && !round.reviewed && !first) return null;
  const several = said.length + Number(round.reviewed) + Number(Boolean(first)) > 1;
  const undo = (change, label, text) => <ChangeButton round={round} name={round.key} change={change} label={label} onSaved={onSaved}>{text}</ChangeButton>;
  return (
    <div className="corrected-note">
      {said.length ? <strong>Corrected by a person.</strong> : null}
      {said.map(([name, word, words]) => (
        <span key={name} className="status-line">
          <span>The app had read {words(round.read[name])}.</span>
          {undo(several ? { [name]: null } : null, `the ${word} of round ${round.round_number}`, several ? "Undo this" : "Undo")}
        </span>
      ))}
      {round.reviewed ? (
        <span className="status-line">
          <span><strong>A person confirmed that this round is right and no kill is missing.</strong></span>
          {undo(several ? { complete: null } : null, `the confirmation of round ${round.round_number}`, several ? "Undo this" : "Undo")}
        </span>
      ) : null}
      {first ? (
        <span className="status-line">
          <span><strong>A person says that this kill came first:</strong> {killWithTeams(first, round)}.</span>
          {undo(several ? { first: null } : null, `the first kill of round ${round.round_number}`, several ? "Undo this" : "Undo")}
        </span>
      ) : null}
      {several ? undo(null, `everything that a person said about round ${round.round_number}`, "Undo all") : null}
    </div>
  );
}
