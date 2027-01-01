import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import { headers } from "next/headers";
import "./globals.css";
import { THEME_KEY } from "@/lib/theme";

// Body: Instrument Sans (clean, slightly condensed). Display: Fraunces, a variable serif whose optical size
// makes headings sharp and characterful. Mono: JetBrains Mono for data and labels.
// The files are Google Fonts' latin subsets (variable, SIL OFL 1.1, licences alongside), kept in the repo so
// builds need no network. Letters outside that subset (e.g. "Ł") use the fallback font. unicode-range is
// Google's own for these files: without it the browser builds "ć" from the subset's bare accent, misplaced.
// It is repeated because next/font only accepts literals.
const fontSans = localFont({
  src: "./fonts/InstrumentSans-latin.woff2",
  weight: "400 700",
  variable: "--font-sans",
  declarations: [{ prop: "unicode-range", value: "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD" }],
  display: "swap",
});

const fontDisplay = localFont({
  src: [
    { path: "./fonts/Fraunces-latin.woff2", weight: "100 900", style: "normal" },
    { path: "./fonts/Fraunces-Italic-latin.woff2", weight: "100 900", style: "italic" },
  ],
  variable: "--font-display",
  declarations: [{ prop: "unicode-range", value: "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD" }],
  display: "swap",
  adjustFontFallback: "Times New Roman",
});

const fontMono = localFont({
  src: "./fonts/JetBrainsMono-latin.woff2",
  weight: "400 700",
  variable: "--font-mono",
  declarations: [{ prop: "unicode-range", value: "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD" }],
  display: "swap",
});

export const metadata: Metadata = {
  title: "RAGBase",
  description: "Document Intelligence & RAG Platform",
  icons: {
    icon: "/favicon.svg",
  },
};

// viewportFit "cover" lets the app draw under the notch; globals.css pads with safe-area insets.
export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#09090b",
};

// Dark is the default (CSS :root). Runs before first paint so a saved light choice never flashes dark.
const themeScript = `try{if(localStorage.getItem("${THEME_KEY}")==="light")document.documentElement.dataset.theme="light"}catch(e){}`;

export default async function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  // Set by middleware.ts. Reading it makes every page render per request, which the CSP nonce requires:
  // a prerendered page would carry inline scripts with no nonce, and the browser would block them all.
  const nonce = (await headers()).get("x-nonce") ?? undefined;
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        {/* suppressHydrationWarning: browsers hide the nonce attribute from the DOM, so React sees "" */}
        <script nonce={nonce} suppressHydrationWarning dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body
        className={[
          fontSans.variable,
          fontDisplay.variable,
          fontMono.variable,
          "overflow-hidden antialiased",
        ].join(" ")}
      >
        {children}
      </body>
    </html>
  );
}
