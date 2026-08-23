import { Geist, Geist_Mono } from "next/font/google";
import Link from "next/link";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata = {
  title: "Wayfinder",
  description: "Local opponent preparation for professional Valorant teams",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body className={`${geistSans.variable} ${geistMono.variable} antialiased`}>
        <a href="#main-content" className="skip-link">Skip to content</a>
        <header className="nav">
          <div className="nav-inner">
            <Link href="/" className="brand">Wayfinder <span>Local</span></Link>
            <nav aria-label="Primary" className="nav-links">
              <Link href="/">Analyses</Link>
              <Link href="/upload">Ingest</Link>
              <Link href="/review">Review</Link>
            </nav>
          </div>
        </header>
        {children}
      </body>
    </html>
  );
}
