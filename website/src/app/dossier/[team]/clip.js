"use client";

import React from "react";
import { flushSync } from "react-dom";
import { evidenceArtifactHref } from "@/lib/schema";
import { useCorrections } from "./corrections";

/** One clip that can be played on the page. */
export function ClipVideo({ sha, start, label, autoPlay = false }) {
  const { usedClip } = useCorrections();
  const [failed, setFailed] = React.useState(false);
  // The clip that somebody played or moved last is the one they are looking at.
  const use = (event) => { usedClip.current = { sha, video: event.currentTarget }; };
  return failed ? (
    <div role="alert" className="alert stack" data-tone="error">
      <div>This clip could not be played. Check that the app is running, then load it again.</div>
      <div className="form-actions"><button type="button" className="secondary-button" onClick={() => setFailed(false)}>Load the clip again</button></div>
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

/** A button that opens a clip below the row it is in. Only one of them plays at a time. */
export function ClipToggle({ sha, start, label, name }) {
  const { playing, setPlaying } = useCorrections();
  const id = React.useId();
  const open = playing === id;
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
      <button type="button" className="secondary-button" aria-expanded={open} aria-controls={open ? id : undefined} onClick={toggle}>
        {open ? "Close clip" : "Play clip"}<span className="sr-only"> of {name}</span>
      </button>
      {open ? <div id={id} className="kill-clip"><ClipVideo sha={sha} start={start} label={label} autoPlay /></div> : null}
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
