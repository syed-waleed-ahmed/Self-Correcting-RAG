import type { Metadata, Viewport } from "next";
import { Newsreader, Schibsted_Grotesk, Spline_Sans_Mono } from "next/font/google";
import { Providers } from "./providers";
import "./globals.css";

// Grotesk for the interface, the serif for text a model wrote (answers, drafts and the
// passages they came from), mono only for code. Self-hosted at build time by next/font.
const sans = Schibsted_Grotesk({ subsets: ["latin"], variable: "--font-schibsted", display: "swap" });
const serif = Newsreader({
  subsets: ["latin"],
  variable: "--font-newsreader",
  axes: ["opsz"],
  display: "swap",
});
const mono = Spline_Sans_Mono({ subsets: ["latin"], variable: "--font-spline-mono", display: "swap" });

const description =
  "Ask documents and see what each answer rests on: every claim is checked against the passages it came from. Self-correcting RAG, open source.";

// The canonical copy of the demo. The GitHub Pages mirror points here too, so
// search engines don't index two copies. Relative metadata URLs resolve against it.
const siteUrl = process.env.NEXT_PUBLIC_SITE_URL || "https://scrag-web.onrender.com";

export const metadata: Metadata = {
  metadataBase: new URL(siteUrl),
  title: { default: "SCRAG Demo", template: "%s · SCRAG Demo" },
  description,
  applicationName: "SCRAG",
  authors: [{ name: "Syed Waleed Ahmed", url: "https://github.com/syed-waleed-ahmed" }],
  keywords: ["RAG", "retrieval-augmented generation", "self-correction", "hybrid search", "LLM evaluation"],
  alternates: { canonical: "/" },
  openGraph: {
    type: "website",
    url: "/",
    siteName: "SCRAG",
    title: "SCRAG: Self-Correcting RAG demo",
    description,
    images: [{ url: "/og.jpg", width: 1200, height: 630, alt: "The SCRAG demo answering a sample question" }],
  },
  twitter: {
    card: "summary_large_image",
    title: "SCRAG: Self-Correcting RAG demo",
    description,
    images: ["/og.jpg"],
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  // On Android the page then gets shorter when the keyboard opens, instead of being covered by it:
  // the question box stays in view, and so does the answer above it. Safari does without this.
  interactiveWidget: "resizes-content",
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#edf0f3" },
    { media: "(prefers-color-scheme: dark)", color: "#162030" },
  ],
};

const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    // theme.js sets data-theme before React starts, hence suppressHydrationWarning.
    <html lang="en" className={`${sans.variable} ${serif.variable} ${mono.variable}`} suppressHydrationWarning>
      <head>
        <script src={`${basePath}/theme.js`} />
      </head>
      <body className="font-sans">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
