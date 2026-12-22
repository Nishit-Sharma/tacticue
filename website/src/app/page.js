import Link from "next/link";

export default function Home() {
  return (
    <main id="main-content" className="workflow-page">
      <header className="page-header">
        <div>
          <h1>Prepare for an opponent</h1>
          <p>Turn match recordings into a scouting report. Every confirmed claim comes with the clip or frame behind it.</p>
        </div>
      </header>
      <ol className="step-list">
        <li>
          <div>
            <h2>Add recordings</h2>
            <p>Enter files on this computer or YouTube and Twitch links, the team you are preparing for, and the patch and stage. Each map appears as soon as it is ready.</p>
          </div>
          <Link href="/upload" className="primary-button">Start a batch</Link>
        </li>
        <li>
          <div>
            <h2>Check what is unclear</h2>
            <p>Watch the clip where the app was unsure and save the right answer.</p>
          </div>
          <Link href="/review" className="secondary-button">Open review</Link>
        </li>
        <li>
          <div>
            <h2>Read the dossier</h2>
            <p>Open it from the page of your batch. That page keeps its own address, so save the address to come back.</p>
          </div>
        </li>
      </ol>
    </main>
  );
}
