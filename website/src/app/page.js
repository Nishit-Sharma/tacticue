import Link from "next/link";
import { RecentBatches } from "@/components/recent-batches";

export default function Home() {
  return (
    <main id="main-content" className="workflow-page">
      <header className="page-header">
        <div>
          <h1>Prepare for an opponent</h1>
          <p>Turn match recordings into a scouting report. Every confirmed claim comes with the clip or frame behind it.</p>
        </div>
        <Link href="/upload" className="primary-button">Start a batch</Link>
      </header>
      <RecentBatches />
      <section aria-labelledby="steps-heading">
        <h2 id="steps-heading">How it works</h2>
        <ol className="step-list">
          <li>
            <div>
              <h3>Add recordings</h3>
              <p>Start a batch. Type or paste the full path of each video file on this computer, or its YouTube or Twitch link. Then enter the team you are preparing for, and the patch and stage. Each map appears as soon as it is ready.</p>
            </div>
          </li>
          <li>
            <div>
              <h3>Check what is unclear</h3>
              <p>Watch the clip where the app was unsure and save the right answer.</p>
            </div>
            <Link href="/review" className="secondary-button">Open review</Link>
          </li>
          <li>
            <div>
              <h3>Read the dossier</h3>
              <p>The dossier is the scouting report. This page lists every batch you start, with a link to its dossier once there is something to read.</p>
            </div>
          </li>
        </ol>
      </section>
    </main>
  );
}
