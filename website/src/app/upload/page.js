"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import React from "react";
import { BatchBadge } from "@/components/batch-badge";
import { MatchSearch } from "@/components/match-search";
import { MatchChoice, OfficialDataPanel } from "@/components/official-data";
import { TeamQuestion } from "@/components/team-question";
import { asksForBatchAgain, asksForTeam, batchHref, batchStateText, countRecordings, dossierHref, isFinished, keptMapsText, missingWindowText, sourceNote, sourceStateText, windowText } from "@/lib/batch-state";
import { needsChoice, searchStep } from "@/lib/official-search";
import { isWorkflowBatch } from "@/lib/schema";

const STAGE_LABELS = {
  source_probe: "Read source metadata",
  official_match: "Find the official match",
  source_acquire: "Acquire source locally",
  reviewed_override_manifest: "Validate reviewed override",
  automatic_broadcast_index: "Index decoded broadcast candidates",
  broadcast_index: "Build canonical broadcast index",
};

function StatusBadge({ status }) {
  return <span className="status-badge" data-status={status}>{status}</span>;
}

function SourceProgress({ row, batch, onChosen }) {
  const finished = isFinished(batch.status);
  const search = searchStep(row);
  return (
    <details className="source-row" open={finished && (row.team_questions?.length || needsChoice(row.official_match)) ? true : undefined}>
      <summary>
        <span className="status-line">
          {sourceNote(row) ? <span className="status-badge" data-status="partial">{sourceStateText(row)}</span> : <StatusBadge status={search ? "running" : row.status} />}
          <strong>Source {row.index + 1}</strong>
          <span className="muted mono">{row.progress}%</span>
        </span>
        {search ? <span className="muted">Looking for the official match. {search.detail}</span> : null}
      </summary>
      <div className="detail-body stack">
        <div className="mono">{row.source}</div>
        <div className="progress-track" role="progressbar" aria-label={`Source ${row.index + 1}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={row.progress}>
          <span style={{ width: `${row.progress}%` }} />
        </div>
        <ol className="plain-list">
          {row.stages.map((stage) => (
            <li key={stage.key}>
              <span className="status-line">
                <StatusBadge status={stage.status} />
                <span>{STAGE_LABELS[stage.key] || stage.key.replaceAll("_", " ")}</span>
              </span>
              {stage.error ? <div className="alert" data-tone="error">{stage.error}</div> : null}
            </li>
          ))}
        </ol>
        {row.error ? <div className="alert" data-tone="error">{row.error}</div> : null}
        {sourceNote(row) ? <div className="alert" data-tone="warning">{sourceNote(row)}</div> : null}
        {finished ? (row.team_questions || []).map((question) => (
          <TeamQuestion key={question.names.join()} batchId={batch.id} source={row} question={question} onChosen={onChosen} />
        )) : null}
        {finished ? <MatchChoice batchId={batch.id} source={row} onChosen={onChosen} /> : null}
      </div>
    </details>
  );
}

function UploadWorkflow() {
  const router = useRouter();
  const batchId = useSearchParams().get("batch");
  const [sources, setSources] = React.useState("");
  const [targetTeam, setTargetTeam] = React.useState("");
  const [metaWindow, setMetaWindow] = React.useState("");
  const [metaWindows, setMetaWindows] = React.useState([]);
  const [batchState, setBatch] = React.useState(null);
  const batch = batchState?.id === batchId ? batchState : null;
  const [notice, setNotice] = React.useState({});
  const [progressError, setProgressError] = React.useState("");
  const [retryKey, setRetryKey] = React.useState(0);
  const [submitting, setSubmitting] = React.useState(false);
  const [error, setError] = React.useState("");
  const sourceRef = React.useRef(null);
  const teamRef = React.useRef(null);
  const focusSources = React.useRef(false);

  React.useEffect(() => {
    if (!batchId && focusSources.current) {
      sourceRef.current?.focus();
      focusSources.current = false;
    }
  }, [batchId]);

  React.useEffect(() => {
    let cancelled = false;
    fetch("/api/workflow/meta-windows", { cache: "no-store" })
      .then(async (response) => {
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || "Unable to load Meta Windows");
        if (!cancelled) setMetaWindows(Array.isArray(payload.items) ? payload.items : []);
      })
      .catch((caught) => { if (!cancelled) setError(caught.message); });
    return () => { cancelled = true; };
  }, []);

  React.useEffect(() => {
    if (!batchId) return undefined;
    let cancelled = false;
    let timer;
    let controller;
    async function refresh() {
      let keepPolling = true;
      controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 15000);
      try {
        const response = await fetch(`/api/workflow/batches/${encodeURIComponent(batchId)}`, {
          cache: "no-store",
          signal: controller.signal,
        });
        const payload = await response.json();
        keepPolling = asksForBatchAgain({ httpStatus: response.status });
        if (!response.ok) throw new Error(payload.detail || "Unable to refresh batch progress");
        if (!isWorkflowBatch(payload) || payload.id !== batchId) throw new Error("The local analyzer returned invalid batch progress");
        keepPolling = asksForBatchAgain({ httpStatus: response.status, status: payload.status });
        if (!cancelled) {
          setBatch(payload);
          setProgressError("");
        }
      } catch (caught) {
        if (!cancelled) setProgressError(caught.name === "AbortError" ? "The progress request timed out. Retrying the local analyzer." : caught.message);
      } finally {
        window.clearTimeout(timeout);
        if (!cancelled && keepPolling) timer = window.setTimeout(refresh, 1500);
      }
    }
    setProgressError("");
    refresh();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      controller?.abort();
    };
  }, [batchId, retryKey]);

  async function submit(event) {
    event.preventDefault();
    setError("");
    const list = sources.split("\n").map((value) => value.trim()).filter(Boolean);
    if (!list.length) {
      setError("Add at least one local path or YouTube or Twitch URL.");
      sourceRef.current?.focus();
      return;
    }
    if (!targetTeam.trim()) {
      setError("Enter the Target Team to analyze.");
      teamRef.current?.focus();
      return;
    }
    setSubmitting(true);
    try {
      const response = await fetch("/api/workflow/batches", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sources: list, target_team: targetTeam, meta_window_id: metaWindow }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Unable to start the batch");
      if (!isWorkflowBatch(payload)) throw new Error("The local analyzer returned an invalid batch response");
      open(payload);
    } catch (caught) {
      setError(caught.message);
    } finally {
      setSubmitting(false);
    }
  }

  function open(payload) {
    if (!isWorkflowBatch(payload)) return;
    setBatch(payload);
    router.push(batchHref(payload.id), { scroll: false });
  }

  function openChosen(payload) {
    setNotice({ batch: payload.id, text: payload.notice });
    open(payload);
  }

  function reset() {
    setBatch(null);
    setError("");
    setProgressError("");
    focusSources.current = true;
    router.push("/upload", { scroll: false });
  }

  const refetch = React.useCallback(() => setRetryKey((value) => value + 1), []);
  const availableGames = Array.isArray(batch?.map_games) ? batch.map_games : [];
  const recordings = countRecordings(batch?.sources || []);

  return (
    <main id="main-content" className="workflow-page">
      <header className="page-header">
        <div>
          <div className="eyebrow">Ingest</div>
          <h1>Build an opponent batch</h1>
          <p>Add a Broadcast VOD containing one or more Map Games. Wayfinder acquires every source locally and exposes each Map Game as soon as it becomes available.</p>
        </div>
        {batchId ? <button type="button" className="secondary-button" onClick={reset}>Start another batch</button> : null}
      </header>

      {!batchId ? (
        <form className="workflow-grid" onSubmit={submit} noValidate>
          <section className="panel" aria-labelledby="source-heading">
            <div className="panel-header"><h2 id="source-heading">Sources</h2></div>
            <div className="panel-body stack">
              <label className="field" htmlFor="sources">
                <span className="field-label">Local paths or remote URLs</span>
                <textarea
                  ref={sourceRef}
                  id="sources"
                  name="sources"
                  className="input"
                  value={sources}
                  onChange={(event) => setSources(event.target.value)}
                  placeholder={"/Volumes/VODs/fnatic-vs-giantx-map-1.mp4\nhttps://youtube.com/watch?v=..."}
                  aria-invalid={Boolean(error) && !sources.trim()}
                  aria-describedby="source-help form-error"
                />
              </label>
              <small id="source-help" className="muted">Enter one source per line. Supported remote sources are YouTube and Twitch.</small>
            </div>
          </section>

          <section className="panel" aria-labelledby="scope-heading">
            <div className="panel-header"><h2 id="scope-heading">Analysis scope</h2></div>
            <div className="panel-body stack">
              <label className="field" htmlFor="target-team">
                <span className="field-label">Target Team</span>
                <input
                  ref={teamRef}
                  id="target-team"
                  name="target_team"
                  className="input"
                  value={targetTeam}
                  onChange={(event) => setTargetTeam(event.target.value)}
                  placeholder="Fnatic"
                  autoComplete="off"
                  aria-invalid={Boolean(error) && !targetTeam.trim()}
                  aria-describedby="form-error"
                />
              </label>
              <label className="field" htmlFor="meta-window">
                <span className="field-label">Meta Window</span>
                <select
                  id="meta-window"
                  name="meta_window_id"
                  className="input"
                  value={metaWindow}
                  onChange={(event) => setMetaWindow(event.target.value)}
                  aria-describedby="window-help form-error"
                >
                  <option value="">Find it from the recording</option>
                  {metaWindows.map((row) => (
                    <option key={row.id} value={row.id}>
                      {row.name || `${row.patch_window_id} × ${row.competition_phase_id}`}
                    </option>
                  ))}
                </select>
                <small id="window-help">The app finds the event from the official match, which needs a GRID key. When there is no match, such as for a scrim, the rounds are saved under the team names on the scoreboard.</small>
              </label>
              <div id="form-error" role={error ? "alert" : undefined} className={error ? "alert" : undefined} data-tone="error">
                {error}
              </div>
              <button type="submit" className="primary-button" disabled={submitting}>
                {submitting ? "Starting batch…" : "Start batch"}
              </button>
            </div>
          </section>
        </form>
      ) : !batch ? (
        <section className="panel" aria-labelledby="reopen-heading">
          <div className="panel-header"><h2 id="reopen-heading">Reopen batch</h2></div>
          <div className="panel-body stack">
            {progressError ? (
              <>
                <div role="alert" className="alert" data-tone="error">{progressError}</div>
                <button type="button" className="secondary-button" onClick={() => setRetryKey((value) => value + 1)}>Retry connection</button>
              </>
            ) : <p role="status">Loading saved batch progress…</p>}
            <p className="muted">This link opens a batch saved by your local analyzer. Reopening it does not submit the sources again.</p>
          </div>
        </section>
      ) : (
        <div className="workflow-grid">
          <section className="panel" aria-labelledby="progress-heading">
            <div className="panel-header status-line">
              <h2 id="progress-heading">Batch progress</h2>
              <BatchBadge status={batch.status} recordings={recordings} />
              <span className="mono">{batch.progress}%</span>
            </div>
            <div className="panel-body stack">
              <p className="muted">You can close or leave this page while the local analyzer continues. The home page lists your batches.</p>
              <div className="progress-track" role="progressbar" aria-label="Batch progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={batch.progress}>
                <span style={{ width: `${batch.progress}%` }} />
              </div>
              <div className="stack">
                {(batch.sources || []).map((row) => <SourceProgress key={row.index} row={row} batch={batch} onChosen={openChosen} />)}
              </div>
              <div role="status">
                {notice.text && notice.batch === batch.id ? <div className="alert" data-tone="warning">{notice.text}</div> : null}
              </div>
              {isFinished(batch.status) && batch.meta_window_id ? <MatchSearch team={batch.target_team} window={batch.meta_window_id} onFound={refetch} /> : null}
              {(batch.sources || []).filter(sourceNote).map((row) => <div key={row.index} className="alert" data-tone="warning">Source {row.index + 1}: {sourceNote(row)}</div>)}
              {(batch.sources || []).flatMap((row) => (row.absent || []).filter((text) => text !== sourceNote(row)).map((text) => (
                <div key={`${row.index}:${text}`} className="alert" data-tone="warning">Source {row.index + 1}: {text}</div>
              )))}
              {(batch.sources || []).filter((row) => row.left_out).map((row) => <div key={row.index} className="alert">Source {row.index + 1} is left out of the report, so nothing there counts it. Open the dossier and take it back under Recordings.</div>)}
              {batch.status === "partial" && recordings.failed ? <div className="alert" data-tone="warning">Some sources failed. Available Map Games and dossiers remain usable.</div> : null}
              {batch.error ? <div role="alert" className="alert" data-tone="error">{batch.error}</div> : null}
              {progressError ? (
                <div className="stack">
                  <div role="alert" className="alert" data-tone="warning">Progress connection interrupted. Showing the last received update. {progressError}</div>
                  <button type="button" className="secondary-button" onClick={() => setRetryKey((value) => value + 1)}>Retry connection</button>
                </div>
              ) : null}
              <div role="status" aria-live="polite" className="muted">
                {batch.status === "processing" ? `Processing ${batch.sources.length} sources. ${batch.sources.some(searchStep) ? "Looking for the official match. " : ""}${availableGames.length} Map Games available.` : `${batchStateText(batch.status, recordings)}. ${keptMapsText(batch) || `${availableGames.length} Map Games available.`}`}
              </div>
            </div>
          </section>

          <aside className="panel" aria-labelledby="available-heading">
            <div className="panel-header"><h2 id="available-heading">Available now</h2></div>
            <div className="panel-body stack">
              <div>
                <div className="section-label">Target Team</div>
                <strong>{batch.target_team_name || batch.target_team}</strong>
              </div>
              <div>
                <div className="section-label">Meta Window</div>
                <strong>{windowText(batch) || missingWindowText(batch.status)}</strong>
              </div>
              {availableGames.length ? (
                <ul className="plain-list">
                  {availableGames.map((game) => (
                    <li key={game.id}>
                      <span className="status-line">
                        <StatusBadge status={game.ready ? "ready" : "partial"} />
                        <span>{game.official_map} vs {game.opponent_name || game.opponent}</span>
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <div className="empty-state">{isFinished(batch.status) && batch.sources.some(asksForTeam) ? "Choose the team you want to scout under its recording. Then the rounds are saved." : keptMapsText(batch) || (isFinished(batch.status) ? "No Map Games were indexed. Expand each source to check its status and errors." : "No Map Games yet. This list updates while the batch runs.")}</div>
              )}
              {batch.meta_window_id && (availableGames.length || !batch.sources.some(asksForTeam)) ? <Link href={dossierHref(batch)} className="primary-button">Open dossier</Link> : null}
              {availableGames.some((game) => !game.ready) ? <Link href="/review" className="secondary-button">Review ambiguities</Link> : null}
            </div>
          </aside>
        </div>
      )}
      {!batchId ? <OfficialDataPanel /> : null}
    </main>
  );
}

export default function UploadPage() {
  return (
    <React.Suspense fallback={<main id="main-content" className="workflow-page"><p role="status">Loading ingest…</p></main>}>
      <UploadWorkflow />
    </React.Suspense>
  );
}
