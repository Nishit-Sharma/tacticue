"use client";

import React from "react";
import { flushSync } from "react-dom";
import { evidenceArtifactHref } from "@/lib/schema";
import { useCorrections } from "./corrections";

/** One clip that can be played on the page. shownFrom: where it starts in the recording, when the report does not say it. onAgain: what else to do than load it again. */
export function ClipVideo({ sha, start, label, autoPlay = false, round, shownFrom, onAgain }) {
  const { usedClip } = useCorrections();
  const [failed, setFailed] = React.useState(false);
  // The clip that somebody played or moved last is the one they are looking at.
  const use = (event) => { usedClip.current = { sha, video: event.currentTarget, round, shownFrom }; };
  return failed ? (
    <div role="alert" className="alert stack" data-tone="error">
      <div>This clip could not be played. Check that the app is running, then load it again.</div>
      <div className="form-actions"><button type="button" className="secondary-button" onClick={onAgain ?? (() => setFailed(false))}>Load the clip again</button></div>
    </div>
  ) : (
    <video
      src={`${evidenceArtifactHref(sha)}${start ? `#t=${start}` : ""}`}
      controls
      autoPlay={autoPlay}
      playsInline
      preload="metadata"
      aria-label={`Clip: ${label}`}
      onPlay={use}
      onPause={use}
      onSeeked={use}
      onError={() => setFailed(true)}
    />
  );
}

const NOT_REACHED = "The app did not answer, so there is no clip yet. Check that the app is running.";

/** The clip of a stretch of a recording. The app cuts it now, or has it from an earlier opening. */
function MadeClip({ stretch, say, ...video }) {
  const { source_id, start_ms, end_ms } = stretch;
  const [turn, setTurn] = React.useState(0);
  const [made, setMade] = React.useState(null);
  const [problem, setProblem] = React.useState("");
  const boxRef = React.useRef(null);
  React.useEffect(() => {
    let isOpen = true;
    async function make() {
      let clip = null;
      let message = NOT_REACHED;
      try {
        const response = await fetch("/api/workflow/clips", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ source_id, start_ms, end_ms }),
        });
        const answer = await response.json();
        if (response.ok && evidenceArtifactHref(answer.sha256)) clip = answer;
        else if (typeof answer.detail === "string") message = answer.detail;
      } catch { /* The words for this are already there. */ }
      if (!isOpen) return;
      if (clip) setMade(clip);
      else setProblem(message);
      say(clip ? "The clip is ready" : "");
    }
    say("Making the clip");
    make();
    return () => { isOpen = false; say(""); };
  }, [source_id, start_ms, end_ms, turn, say]);
  // The video is taller than the words before it, and it must not play off screen.
  React.useEffect(() => { if (made) boxRef.current.closest("li")?.scrollIntoView({ block: "nearest", behavior: "instant" }); }, [made]);
  function again() {
    setMade(null);
    setProblem("");
    setTurn(turn + 1);
    // The button that was pressed goes away.
    boxRef.current?.focus({ preventScroll: true });
  }
  return (
    <div ref={boxRef} tabIndex={-1}>
      {problem ? (
        <div role="alert" className="alert stack" data-tone="error">
          <div>{problem}</div>
          <div className="form-actions"><button type="button" className="secondary-button" onClick={again}>Try again</button></div>
        </div>
      ) : made ? <ClipVideo key={turn} sha={made.sha256} shownFrom={made.start_ms} onAgain={again} {...video} />
        : <div className="alert" aria-hidden="true">Making the clip…</div>}
    </div>
  );
}

/** A button that opens a clip below the row it is in. Only one of them plays at a time. Without sha, stretch says what to cut. children take the place of the words on the button, and className of its look. */
export function ClipToggle({ sha, stretch, round, start, label, name, children, className = "secondary-button" }) {
  const { playing, setPlaying } = useCorrections();
  const id = React.useId();
  const open = playing === id;
  const [said, setSaid] = React.useState("");
  function toggle(event) {
    // Closing a clip higher up must not move the button that was just pressed, and a new clip must not play off screen.
    const button = event.currentTarget;
    const top = button.getBoundingClientRect().top;
    flushSync(() => setPlaying(open ? null : id));
    window.scrollBy({ top: button.getBoundingClientRect().top - top, behavior: "instant" });
    button.closest("li")?.scrollIntoView({ block: "nearest", behavior: "instant" });
  }
  // A clip in a part that is closed must stop.
  React.useEffect(() => () => setPlaying((current) => (current === id ? null : current)), [id, setPlaying]);
  return (
    <>
      <button type="button" className={className} aria-expanded={open} aria-controls={open ? id : undefined} onClick={toggle}>
        {children ?? <>{open ? "Close clip" : "Play clip"}<span className="sr-only"> of {name}</span></>}
      </button>
      {open ? <div id={id} className="kill-clip">{sha
        ? <ClipVideo sha={sha} start={start} label={label} autoPlay />
        : <MadeClip stretch={stretch} round={round} label={label} say={setSaid} autoPlay />}</div> : null}
      {/* A screen reader listens to it only when it was there before the words. */}
      {sha ? null : <span role="status" className="sr-only">{said}</span>}
    </>
  );
}

/** Rounds behind a count, each with its clip and the way to the round itself. */
export function RoundRefs({ rows, withMap, link: Link }) {
  const { rounds } = useCorrections();
  return (
    <ul className="round-refs">
      {rows.map((row) => {
        const round = rounds.get(`${row.map_game_id}:${row.round_number}`);
        const name = `${withMap ? `${round?.map_label ?? row.official_map}, round` : "Round"} ${row.round_number}`;
        return (
          <li key={`${row.map_game_id}:${row.round_number}`} className="round-ref">
            <span className="round-ref-text">
              {round ? <Link row={row}>{name}</Link> : name}
              {row.reason ? <span className="muted">: {row.reason}</span> : null}
              {row.reviewed ? <span className="muted">, reviewed by a person</span> : null}
            </span>
            {row.clip ? <ClipToggle sha={row.clip} name={name} label={name} /> : <span className="muted">No clip</span>}
          </li>
        );
      })}
    </ul>
  );
}
