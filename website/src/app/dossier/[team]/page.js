"use client";

import Link from "next/link";
import { useParams, useSearchParams } from "next/navigation";
import React from "react";
import { flushSync } from "react-dom";
import { evidenceArtifactHref, isDossier } from "@/lib/schema";
import {
  appRoundsPlace, clipStartSeconds, clock, emptyPatternText, isPartlyRead, isPlainClick, killCountText, missingLines,
  noKillsReason, patternState, resultState, roundIdFromHash, roundsByMap, roundTimesText, scoreText, teamFromAddress, winnerText,
} from "./page-state";

const STAGE_ORDER = ["setup", "opening", "mid_round", "commitment", "resolution"];

function list(value) {
  return Array.isArray(value) ? value : [];
}

function percent(value) {
  return Number.isFinite(value) ? `${Math.round(value * 100)}%` : "Unknown";
}

function duration(value) {
  if (!Number.isFinite(value)) return "Unknown";
  const seconds = Math.max(0, Math.round(value / 1000));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function roundKey(row) {
  return JSON.stringify([String(row?.map_game_id), row?.round_number]);
}

function roundAnchorId(row) {
  return `round-${Array.from(roundKey(row), (char) => char.codePointAt(0).toString(16)).join("-")}`;
}

const ReviewedRounds = React.createContext(new Set());

function openRoundCard(id) {
  const card = document.getElementById(id);
  if (!(card instanceof HTMLDetailsElement)) return false;
  card.open = true;
  card.querySelector("summary")?.focus();
  return true;
}

function RoundLink({ row, children }) {
  const id = roundAnchorId(row);
  return (
    <a
      href={`#${id}`}
      onClick={(event) => {
        if (!isPlainClick(event) || !document.getElementById(id)) return;
        event.preventDefault();
        // Before the jump, so that Back returns to this link.
        window.history.pushState(null, "", `#${id}`);
        openRoundCard(id);
      }}
    >
      {children}
    </a>
  );
}

function SupportingRounds({ rows }) {
  const reviewed = React.useContext(ReviewedRounds);
  if (!list(rows).length) return <div className="muted">No supporting Round is linked</div>;
  return (
    <ul className="evidence-list">
      {list(rows).map((row) => {
        const label = `${row.map_game_id} · Round ${row.round_number}`;
        return (
          <li key={roundKey(row)} className="mono">
            {reviewed.has(roundKey(row)) ? <RoundLink row={row}>Open {label} in Round explorer</RoundLink> : <>{label} <span className="muted">· not in Round explorer; round outcome and evidence unavailable</span></>}
          </li>
        );
      })}
    </ul>
  );
}

function EvidenceList({ values, empty = "None recorded" }) {
  return list(values).length ? <ul className="evidence-list">{values.map((value, index) => {
    const label = typeof value === "string" ? value : JSON.stringify(value);
    const href = evidenceArtifactHref(value);
    return <li key={typeof value === "string" ? value : index} className="mono">{href ? <a href={href} target="_blank" rel="noreferrer">Open evidence {value.slice(0, 12)}…</a> : label}</li>;
  })}</ul> : <div className="muted">{empty}</div>;
}

function EvidenceDetails({ claim }) {
  const contradictions = list(claim.contradictory_evidence_ids);
  const unknowns = list(claim.unknowns);
  return (
    <div className="detail-body stack">
      <div className="metric-grid">
        <div className="metric"><span className="section-label">Sample</span><strong>{claim.sample_size ?? claim.numerator ?? "Unknown"}</strong></div>
        <div className="metric"><span className="section-label">Opportunities</span><strong>{claim.denominator ?? "Unknown"}</strong></div>
        <div className="metric"><span className="section-label">Confidence</span><strong>{percent(claim.confidence)}</strong></div>
        <div className="metric"><span className="section-label">Contradictions</span><strong>{contradictions.length}</strong></div>
      </div>
      <section>
        <h4>Evidence clips and timestamps</h4>
        <EvidenceList values={claim.evidence_ids} empty="No source clip or timestamp is linked" />
      </section>
      <section>
        <h4>Observations</h4>
        <EvidenceList values={claim.supporting_observation_ids} empty="No supporting Observation is linked" />
      </section>
      <section>
        <h4>Supporting rounds</h4>
        <SupportingRounds rows={claim.supporting_rounds} />
      </section>
      <section>
        <h4>Contradictions</h4>
        <EvidenceList values={contradictions} empty="No contradictory evidence recorded" />
      </section>
      <section>
        <h4>Unknowns</h4>
        <EvidenceList values={unknowns} empty="No additional unknowns recorded" />
      </section>
    </div>
  );
}

function ClaimCard({ claim }) {
  return (
    <details className="claim">
      <summary>
        <span className="status-line">
          <span className="status-badge" data-status={claim.status === "confirmed_tell" ? "ready" : "unknown"}>{String(claim.status || claim.claim_type || "Inference").replaceAll("_", " ")}</span>
          <strong>{claim.label || "Unlabeled inference"}</strong>
          <span className="muted">{claim.numerator ?? "?"}/{claim.denominator ?? "?"} · {percent(claim.confidence)}</span>
        </span>
      </summary>
      <EvidenceDetails claim={claim} />
    </details>
  );
}

function RecommendationCard({ recommendation }) {
  return (
    <details className="claim recommendation">
      <summary>
        <span className="status-line">
          <span className="section-label">Recommendation</span>
          <strong>{recommendation.proposed_response || "Response unavailable"}</strong>
          <span className="muted">{percent(recommendation.confidence)} confidence</span>
        </span>
      </summary>
      <div className="detail-body stack">
        <div><span className="section-label">Trigger</span><p>{recommendation.trigger || "Trigger unknown"}</p></div>
        <div><span className="section-label">Tradeoff</span><p>{recommendation.expected_tradeoff || "Tradeoff unknown"}</p></div>
        <EvidenceDetails claim={recommendation} />
      </div>
    </details>
  );
}

function Unknowns({ values }) {
  return list(values).length ? <div className="alert" data-tone="warning"><strong>Unknown</strong><EvidenceList values={values} /></div> : null;
}

function BriefColumn({ title, rows, state }) {
  const empty = emptyPatternText(state, title, `No evidence-backed ${title.toLowerCase()} in this Meta Window.`);
  return (
    <section className="stack">
      <h3>{title}</h3>
      {list(rows).length ? list(rows).map((row) => <ClaimCard key={row.id} claim={row} />) : <div className="empty-state">{empty}</div>}
    </section>
  );
}

function EmergencyBrief({ brief, patterns, results }) {
  return (
    <section id="brief" className="panel dossier-section" aria-labelledby="brief-heading">
      <div className="panel-header"><div className="section-label">Start here</div><h2 id="brief-heading">Emergency brief</h2></div>
      <div className="panel-body stack">
        <div className="workflow-grid">
          <div className="stack">
            <BriefColumn title="Strengths" rows={brief?.strengths} state={results} />
            <BriefColumn title="Weaknesses" rows={brief?.weaknesses} state={results} />
            <BriefColumn title="Tells" rows={brief?.tells} state={patterns} />
          </div>
          <aside className="stack" aria-labelledby="counterplay-heading">
            <h3 id="counterplay-heading">Ranked counterplay</h3>
            {list(brief?.ranked_counterplay).length ? list(brief.ranked_counterplay).map((row) => <RecommendationCard key={row.id} recommendation={row} />) : <div className="empty-state">{emptyPatternText(patterns, "Counterplay", "No repeated pattern supports counterplay yet.")}</div>}
          </aside>
        </div>
        <Unknowns values={brief?.unknowns} />
      </div>
    </section>
  );
}

function TacticalRows({ title, rows, empty }) {
  return (
    <details className="claim">
      <summary><span className="status-line"><strong>{title}</strong><span className="muted">{list(rows).length} reviewed events</span></span></summary>
      <div className="detail-body stack">
        {list(rows).length ? list(rows).map((row, index) => (
          <div key={row.id || row.observation_id || index}>
            <strong>{row.player || row.from_location || row.kind || "Observed"}</strong>
            <span className="muted"> · {row.value || row.to_location || row.location || "location unknown"}</span>
            <EvidenceList values={row.evidence_ids} empty="No evidence link recorded" />
          </div>
        )) : <div className="muted">{empty}</div>}
      </div>
    </details>
  );
}

function CombatSummary({ summary }) {
  const players = list(summary?.players);
  const teams = list(summary?.teams);
  return (
    <details className="claim">
      <summary><span className="status-line"><strong>Reviewed combat</strong><span className="muted">{summary?.ordinary_kill_count ?? 0} ordinary kills · {summary?.spike_detonation_death_count ?? 0} spike deaths excluded</span></span></summary>
      <div className="detail-body stack">
        <EvidenceList values={teams.map((row) => `${String(row.team_role).replace("_", " ")}: ${row.ordinary_kills} kills, ${row.ordinary_deaths} deaths · ${row.spike_detonation_deaths} spike deaths excluded`)} empty="No reviewed team combat totals" />
        <EvidenceList values={players.map((row) => `${row.player}: ${row.kills} kills, ${row.deaths} deaths`)} empty="No reviewed ordinary kills" />
        <p className="muted">Spike-detonation deaths are tracked separately and never added to player kill totals.</p>
      </div>
    </details>
  );
}

function MapPlaybooks({ playbooks, patterns }) {
  return (
    <section id="maps" className="panel dossier-section" aria-labelledby="maps-heading">
      <div className="panel-header"><div className="section-label">By Official Map</div><h2 id="maps-heading">Map playbooks</h2></div>
      <div className="panel-body stack">
        {list(playbooks).length ? list(playbooks).map((playbook) => (
          <article key={playbook.official_map} className="stack">
            <div className="status-line"><h3>{playbook.official_map}</h3><span className="status-badge">{playbook.round_count ?? 0} rounds</span><span className="muted">{list(playbook.map_games).length} Map Games</span></div>
            <div className="workflow-grid">
              <div className="stack">
                <TacticalRows title="Setups" rows={playbook.setups} empty="No reviewed setup positions" />
                <TacticalRows title="Site pressure" rows={playbook.site_pressure} empty="No reviewed site-pressure signal" />
                <TacticalRows title="Utility usage" rows={playbook.utility_usage} empty="No reviewed utility use. This does not mean none was used." />
              </div>
              <div className="stack">
                <TacticalRows title="Mid-round pivots" rows={playbook.mid_round_pivots} empty="No reviewed pivot" />
                <TacticalRows title="Reactions" rows={playbook.reactions} empty="No reviewed reaction" />
                <CombatSummary summary={playbook.combat_summary} />
              </div>
            </div>
            {list(playbook.claims).map((row) => <ClaimCard key={row.id} claim={row} />)}
            {list(playbook.ranked_counterplay).map((row) => <RecommendationCard key={row.id} recommendation={row} />)}
            {!list(playbook.claims).length && !list(playbook.ranked_counterplay).length ? <div className="empty-state">{emptyPatternText(patterns, "Tendencies and counterplay for this map", "No reviewed tendency or counterplay is available for this map.")}</div> : null}
            <Unknowns values={playbook.unknowns} />
          </article>
        )) : <div className="empty-state">No Official Map playbooks are available in this Meta Window.</div>}
      </div>
    </section>
  );
}

function PatternLibrary({ library, patterns }) {
  return (
    <section id="patterns" className="panel dossier-section" aria-labelledby="patterns-heading">
      <div className="panel-header"><div className="section-label">Evidence library</div><h2 id="patterns-heading">Patterns and tells</h2></div>
      <div className="panel-body stack">
        {list(library?.claims).length ? list(library.claims).map((row) => <ClaimCard key={row.id} claim={row} />) : <div className="empty-state">{emptyPatternText(patterns, "Repeated patterns", "No repeated pattern has enough evidence to display.")}</div>}
        <Unknowns values={library?.unknowns} />
      </div>
    </section>
  );
}

function roundOutcome(outcome) {
  return outcome && typeof outcome === "object" && ["won", "lost"].includes(outcome.value) ? outcome : null;
}

function OutcomeBadge({ outcome }) {
  if (!outcome) return <span className="status-badge" data-status="unknown">Outcome unknown</span>;
  return <span className="status-badge" data-status={outcome.value === "won" ? "ready" : undefined}>Round {outcome.value}</span>;
}

function RoundOutcome({ outcome }) {
  return (
    <section>
      <h4>Outcome</h4>
      {outcome ? (
        <>
          <p>Round {outcome.value} <span className="muted">at {duration(outcome.timestamp_ms)}</span></p>
          <EvidenceList values={list(outcome.evidence_ids)} empty="No outcome evidence is linked" />
        </>
      ) : <div className="muted">No reviewed round outcome</div>}
    </section>
  );
}

function RoundCard({ round }) {
  const outcome = roundOutcome(round.outcome);
  const stages = list(round.stages)
    .filter((stage) => !["replay", "replay_transition"].includes(stage.broadcast_state))
    .sort((a, b) => STAGE_ORDER.indexOf(a.stage) - STAGE_ORDER.indexOf(b.stage));
  const liveDuration = stages.reduce((total, stage) => total + Math.max(0, (stage.end_ms || 0) - (stage.start_ms || 0)), 0);
  return (
    <details id={roundAnchorId(round)} className="round-card" style={{ scrollMarginTop: "8rem" }}>
      <summary>
        <span className="status-line">
          <strong>{round.official_map} · Round {round.round_number}</strong>
          <span className="status-badge">{round.side || "Side unknown"}</span>
          <OutcomeBadge outcome={outcome} />
          <span className="muted">vs {round.opponent || "unknown opponent"} · {duration(liveDuration)} live</span>
        </span>
      </summary>
      <div className="detail-body stack">
        <div className="timeline-stages" aria-label="Live round stages; replay and transition time excluded">
          {STAGE_ORDER.map((name) => {
            const stage = stages.find((row) => row.stage === name);
            return <div key={name} className="timeline-stage"><strong>{name.replace("_", " ")}</strong><div>{stage ? duration(stage.end_ms - stage.start_ms) : "Unknown"}</div></div>;
          })}
        </div>
        <RoundOutcome outcome={outcome} />
        <section><h4>Observations</h4><EvidenceList values={list(round.observations).map((row) => `${duration(row.timestamp_ms)} · ${row.kind}: ${row.value}`)} empty="No reviewed Observations" /></section>
        <section><h4>Reactions</h4><EvidenceList values={list(round.reactions).map((row) => `${duration(row.elapsed_ms)} after opponent action · ${list(row.evidence_ids).join(", ") || "evidence unknown"}`)} empty="No Reaction association observed" /></section>
        <section><h4>Pivots</h4><EvidenceList values={list(round.pivots).map((row) => `${duration(row.timestamp_ms)} · ${row.from_location || "unknown"} → ${row.to_location || "unknown"} · ${list(row.evidence_ids).join(", ") || "evidence unknown"}`)} empty="No Pivot observed" /></section>
        <Unknowns values={round.unknowns} />
      </div>
    </details>
  );
}

function RoundExplorer({ explorer }) {
  return (
    <section id="rounds" className="panel dossier-section" aria-labelledby="rounds-heading">
      <div className="panel-header"><div className="section-label">Replay excluded</div><h2 id="rounds-heading">Round explorer</h2></div>
      <div className="panel-body stack">
        {list(explorer?.rounds).length ? list(explorer.rounds).map((round) => <RoundCard key={roundKey(round)} round={round} />) : <div className="empty-state">No reviewed rounds are available. Replay and transition footage is never substituted for live round evidence.</div>}
        <Unknowns values={explorer?.unknowns} />
      </div>
    </section>
  );
}

function KillClip({ id, kill, label }) {
  const [failed, setFailed] = React.useState(false);
  return (
    <div id={id} className="kill-clip">
      {failed ? (
        <div role="alert" className="alert" data-tone="error">This clip could not be played. Check that the local analyzer is running, then close the clip and play it again.</div>
      ) : (
        <video
          src={`${evidenceArtifactHref(kill.evidence_ids[0])}#t=${clipStartSeconds(kill)}`}
          controls
          autoPlay
          playsInline
          aria-label={`Clip: ${label}`}
          onError={() => setFailed(true)}
        />
      )}
    </div>
  );
}

function KillRow({ kill, round, open, onToggle }) {
  const clipId = `clip-${kill.id}`;
  const killer = kill.killer || "Unknown player";
  const victim = kill.victim || "an unknown player";
  const team = (role) => <span className="muted">({role ? round[role] : "team unknown"})</span>;
  return (
    <li className="kill-row">
      <span className="mono muted">{clock(kill.timestamp_ms)}</span>
      <span><strong>{killer}</strong> {team(kill.killer_team)} killed <strong>{victim}</strong> {team(kill.victim_team)}</span>
      <button type="button" className="secondary-button" aria-expanded={open} aria-controls={open ? clipId : undefined} onClick={onToggle}>
        {open ? "Close clip" : "Play clip"}<span className="sr-only"> of {killer} killing {victim}</span>
      </button>
      {open ? <KillClip id={clipId} kill={kill} label={`${killer} killed ${victim} at ${clock(kill.timestamp_ms)}`} /> : null}
    </li>
  );
}

function AppRoundCard({ round, playing, setPlaying }) {
  function toggle(event, id) {
    // Closing a clip higher up must not move the button that was just pressed, and a new clip must not play off screen.
    const button = event.currentTarget;
    const top = button.getBoundingClientRect().top;
    flushSync(() => setPlaying((current) => (current === id ? null : id)));
    window.scrollBy({ top: button.getBoundingClientRect().top - top, behavior: "instant" });
    button.closest("li").scrollIntoView({ block: "nearest", behavior: "instant" });
  }
  return (
    <details
      id={roundAnchorId(round)}
      className="round-card app-round"
      onToggle={(event) => {
        if (!event.currentTarget.open && round.kills.some((kill) => kill.id === playing)) setPlaying(null);
      }}
    >
      <summary>
        <span className="status-line">
          <strong>Round {round.round_number}</strong>
          <span className="status-badge">{round.side || "Side unknown"}</span>
        </span>
        <span>{winnerText(round)}</span>
        <span className="app-round-score">{scoreText(round)}</span>
        <span className="muted">{killCountText(round.kills)}</span>
        <span className="status-line">
          {round.official?.differences.length ? <span className="status-badge" data-status="failed">Differs</span> : null}
          {isPartlyRead(round) ? <span className="status-badge" data-status="unknown">Partly read</span> : null}
        </span>
      </summary>
      <div className="detail-body stack">
        <p className="muted">{round.side ? `${round.target_team} on ${round.side}. ` : "Side unknown. "}{roundTimesText(round)}</p>
        {round.official?.differences.length ? (
          <div className="alert" data-tone="warning">
            <strong>This round differs from the official record. Nothing was changed.</strong>
            <ul className="plain-list">{round.official.differences.map((text) => <li key={text}>{text}.</li>)}</ul>
          </div>
        ) : null}
        <Unknowns values={round.unknowns} />
        {round.kills.length ? (
          <ol className="kill-list" aria-label={`Kills the app read in round ${round.round_number}`}>
            {round.kills.map((kill) => (
              <KillRow key={kill.id} kill={kill} round={round} open={playing === kill.id} onToggle={(event) => toggle(event, kill.id)} />
            ))}
          </ol>
        ) : <div className="empty-state">The app read no kills in this round. There may have been some.</div>}
      </div>
    </details>
  );
}

function MissingOnMap({ rounds }) {
  const lines = missingLines(rounds);
  if (!lines.length) return null;
  return (
    <details className="claim missing-on-map">
      <summary><strong>What may be missing on {rounds[0].map_label}</strong></summary>
      <ul className="plain-list">
        {lines.map((line) => (
          <li key={line.key}>
            {line.text}: {line.rounds.length === 1 ? "round" : "rounds"}{" "}
            <span className="round-links">
              {line.rounds.map((round) => (
                <RoundLink key={round.round_number} row={round}><span className="sr-only">Round </span>{round.round_number}</RoundLink>
              ))}
            </span>
          </li>
        ))}
      </ul>
    </details>
  );
}

function AppRounds({ part }) {
  const [playing, setPlaying] = React.useState(null);
  const maps = roundsByMap(part.rounds).map((rounds) => ({ rounds, noKills: noKillsReason(part, rounds) }));
  return (
    <section id="app-rounds" className="panel dossier-section" aria-labelledby="app-rounds-heading">
      <div className="panel-header"><div className="section-label">Not reviewed</div><h2 id="app-rounds-heading">Rounds read by the app</h2></div>
      <div className="panel-body stack">
        {part.rounds.length ? (
          <div className="alert" data-tone="warning">The app read this from the recording and nobody has checked it. Watch the clip before you rely on a kill. These rounds and kills are not counted anywhere else in this report. Only the map itself is, under Map playbooks.</div>
        ) : null}
        <Unknowns values={list(part.unknowns).filter((text) => !maps.some((map) => map.noKills === text))} />
        {maps.map(({ rounds, noKills }) => {
          const [first] = rounds;
          const kills = rounds.reduce((total, round) => total + round.kills.length, 0);
          const official = list(part.official_record).find((row) => row.map_game_id === first.map_game_id);
          return (
            <article key={first.map_game_id} className="stack">
              <div>
                <h3>{first.map_label}: {first.target_team} vs {first.opponent}</h3>
                <p className="muted">{rounds.length} {rounds.length === 1 ? "round" : "rounds"}, {killCountText(Array(kills).fill(null)).toLowerCase()}. Times are positions in {first.recording}.</p>
              </div>
              {noKills ? <div className="alert" data-tone="warning">{noKills}</div> : null}
              {official ? (
                <div className="alert" data-tone={official.complete ? undefined : "warning"}>
                  <strong>{official.text}</strong>
                  <div>{official.teams.join(" vs ")}, {official.event}, {official.date}</div>
                </div>
              ) : null}
              <MissingOnMap rounds={rounds} />
              <div className="app-round-list">
                {rounds.map((round) => <AppRoundCard key={round.round_number} round={round} playing={playing} setPlaying={setPlaying} />)}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}

function VetoForecast({ forecast }) {
  const sequences = list(forecast?.sequences);
  return (
    <section id="veto" className="panel dossier-section" aria-labelledby="veto-heading">
      <div className="panel-header"><div className="section-label">Probabilistic</div><h2 id="veto-heading">Veto Forecast</h2></div>
      <div className="panel-body stack">
        {!forecast ? <div className="empty-state">No Veto Forecast is available for this matchup and Meta Window.</div> : (
          <>
            <div className="metric-grid">
              <div className="metric"><span className="section-label">Format</span><strong>BO{forecast.best_of || "?"}</strong></div>
              <div className="metric"><span className="section-label">Rule confidence</span><strong>{percent(forecast.rule_confidence)}</strong></div>
              <div className="metric"><span className="section-label">Opponent</span><strong>{forecast.team_b || "Unknown"}</strong></div>
              <div className="metric"><span className="section-label">Sequences</span><strong>{sequences.length}</strong></div>
            </div>
            {sequences.slice(0, 5).map((sequence, index) => (
              <details className="veto-sequence" key={index} open={index === 0}>
                <summary><strong>Sequence {index + 1}</strong> <span className="muted">{percent(sequence.probability)}</span></summary>
                <div className="detail-body"><ol className="plain-list">{list(sequence.steps).map((step) => <li key={step.number}><strong>{step.team}</strong> {String(step.action).replace("_", " ")} {step.map || step.map_name || step.side || "unknown"} <span className="muted">· {percent(step.probability)}</span></li>)}</ol></div>
              </details>
            ))}
            <Unknowns values={forecast.warnings} />
          </>
        )}
      </div>
    </section>
  );
}

function VetoTrends({ trends }) {
  return (
    <section id="veto-trends" className="panel dossier-section" aria-labelledby="veto-trends-heading">
      <div className="panel-header"><div className="section-label">Recorded map data</div><h2 id="veto-trends-heading">Veto trends</h2></div>
      <div className="panel-body stack">
        {list(trends).length ? list(trends).map((row, index) => (
          <div className="metric-grid" key={`${row.team || "team"}:${row.official_map || index}`}>
            <div className="metric"><span className="section-label">Map</span><strong>{row.official_map || "Unknown"}</strong></div>
            <div className="metric"><span className="section-label">Team</span><strong>{row.team || "Unknown"}</strong></div>
            <div className="metric"><span className="section-label">Preference</span><strong>{percent(row.preference)}</strong></div>
            <div className="metric"><span className="section-label">Strength</span><strong>{percent(row.strength)}</strong></div>
            <div className="metric"><span className="section-label">Sample</span><strong>{row.opportunities ?? "Unknown"}</strong></div>
          </div>
        )) : <div className="empty-state">No recorded map trends are available for this Meta Window.</div>}
      </div>
    </section>
  );
}

export default function DossierPage() {
  const params = useParams();
  const searchParams = useSearchParams();
  const team = teamFromAddress(params?.team);
  const metaWindow = searchParams.get("meta_window_id") || "";
  const [dossier, setDossier] = React.useState(null);
  const [loading, setLoading] = React.useState(Boolean(team && metaWindow));
  const [error, setError] = React.useState("");

  React.useEffect(() => {
    if (!team || !metaWindow) return;
    let cancelled = false;
    async function load() {
      try {
        const response = await fetch(`/api/workflow/dossier/${encodeURIComponent(team)}?meta_window_id=${encodeURIComponent(metaWindow)}`, { cache: "no-store" });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || "Unable to load the dossier");
        if (!isDossier(payload)) throw new Error("The local analyzer returned an invalid dossier");
        if (!cancelled) setDossier(payload);
      } catch (caught) {
        if (!cancelled) setError(caught.message);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => { cancelled = true; };
  }, [team, metaWindow]);

  const reviewedRounds = React.useMemo(
    () => new Set(list(dossier?.round_explorer?.rounds).map(roundKey)),
    [dossier],
  );

  React.useEffect(() => {
    if (!dossier) return undefined;
    const openFromHash = () => {
      const id = roundIdFromHash(window.location.hash);
      if (id) openRoundCard(id);
    };
    openFromHash();
    window.addEventListener("hashchange", openFromHash);
    window.addEventListener("popstate", openFromHash);
    return () => {
      window.removeEventListener("hashchange", openFromHash);
      window.removeEventListener("popstate", openFromHash);
    };
  }, [dossier]);

  const patterns = patternState(dossier);
  const appRounds = appRoundsPlace(dossier);
  const nothingToShow = !appRounds && !list(dossier?.round_explorer?.rounds).length;
  const appRoundsLink = <a href="#app-rounds">Read by the app</a>;
  const veto = dossier?.veto_forecast || dossier?.emergency_brief?.veto_forecast;
  return (
    <main id="main-content" className="workflow-page">
      <header className="page-header">
        <div>
          <div className="eyebrow">Dossier</div>
          <h1>{team || "Target Team unknown"}</h1>
          <p>{metaWindow || "Choose one exact Meta Window from an ingest batch."}</p>
        </div>
        {dossier ? <span className="status-badge" data-status={dossier.partial ? "partial" : "ready"}>{dossier.partial ? "Partial dossier" : "Ready"}</span> : null}
      </header>

      {team === null ? <div role="alert" className="alert" data-tone="error">The team name in this address is not readable. <Link href="/upload">Open the dossier from its batch</Link> again.</div> : null}
      {!metaWindow ? <div role="alert" className="alert" data-tone="warning">A Meta Window is required. <Link href="/upload">Start an ingest batch</Link> with the correct competitive phase.</div> : null}
      {loading ? <div role="status" className="panel panel-body">Loading evidence-backed dossier…</div> : null}
      {error ? <div role="alert" className="alert" data-tone="error">{error}</div> : null}
      {dossier ? (
        <ReviewedRounds.Provider value={reviewedRounds}>
        <div className="stack">
          <nav className="surface-nav" aria-label="Dossier sections">
            {appRounds === "first" ? appRoundsLink : null}
            <a href="#brief">Emergency brief</a><a href="#maps">Map playbooks</a><a href="#patterns">Patterns</a><a href="#rounds">Rounds</a>
            {appRounds === "after_reviewed" ? appRoundsLink : null}
            <a href="#veto">Veto Forecast</a><a href="#veto-trends">Veto trends</a>
          </nav>
          {dossier.partial ? <div className="alert" data-tone="warning">This dossier is partial. Critical review or analysis stages are still incomplete; unknowns remain explicit below.</div> : null}
          {dossier.saved_elsewhere ? <div className="alert" data-tone="warning">{dossier.saved_elsewhere}</div> : null}
          {nothingToShow ? <Unknowns values={dossier.unknowns} /> : null}
          {appRounds === "first" ? <AppRounds part={dossier.machine_read_rounds} /> : null}
          <EmergencyBrief brief={dossier.emergency_brief} patterns={patterns} results={resultState(dossier)} />
          <MapPlaybooks playbooks={dossier.map_playbooks} patterns={patterns} />
          <PatternLibrary library={dossier.pattern_library} patterns={patterns} />
          <RoundExplorer explorer={dossier.round_explorer} />
          {appRounds === "after_reviewed" ? <AppRounds part={dossier.machine_read_rounds} /> : null}
          <VetoForecast forecast={veto} />
          <VetoTrends trends={dossier.veto_trends} />
          {nothingToShow ? null : <Unknowns values={dossier.unknowns} />}
        </div>
        </ReviewedRounds.Provider>
      ) : null}
    </main>
  );
}
