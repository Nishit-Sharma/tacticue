import Link from "next/link";
import { OfficialCredit } from "@/components/official-credit";
import "./globals.css";

// Fonts come from the system stacks defined in globals.css (--font-app-sans /
// --font-app-mono). No next/font/google import: builds must work offline.

export const metadata = {
  title: "TactiCue",
  description: "Local opponent preparation for professional Valorant teams",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body className="antialiased">
        <a href="#main-content" className="skip-link">Skip to content</a>
        <header className="nav">
          <div className="nav-inner">
            <Link href="/" className="brand">TactiCue <span>Local</span></Link>
            <nav aria-label="Primary" className="nav-links">
              <Link href="/">Analyses</Link>
              <Link href="/upload">Ingest</Link>
              <Link href="/review">Review</Link>
            </nav>
          </div>
        </header>
        {children}
        <OfficialCredit />
      </body>
    </html>
  );
}
