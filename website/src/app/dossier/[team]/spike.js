import { plantMark, plantStretch, spikeText } from "@/lib/spike-facts";
import { ClipToggle } from "./clip";

export function PlantMark({ round }) {
  const mark = plantMark(round);
  return mark ? <> <span className="status-badge relative -top-px -my-1 align-middle">{mark}</span></> : null;
}

/** Where, when and by whom the Spike was planted in a round, and how the round ended. */
export function Spike({ round, isSaidForMap }) {
  const text = spikeText(round, isSaidForMap);
  if (!text) return null;
  const stretch = plantStretch(round);
  const name = `the plant in round ${round.round_number}`;
  return (
    <ul className="kill-list" aria-label={`The Spike in round ${round.round_number}`}>
      <li className="corrected-note">
        <span>{text}</span>
        {stretch ? <ClipToggle stretch={stretch} round={round} name={name} label={`${name} on ${round.map_label}`} /> : null}
      </li>
    </ul>
  );
}
