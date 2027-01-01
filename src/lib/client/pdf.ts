declare global {
  interface Window {
    pdfjsLib: {
      GlobalWorkerOptions: { workerSrc: string };
      getDocument: (opts: { data: ArrayBuffer; isEvalSupported: boolean }) => { promise: Promise<PDFDocumentProxy> };
    };
  }
}

interface PDFDocumentProxy {
  numPages: number;
  getPage: (n: number) => Promise<PDFPageProxy>;
}

interface PDFPageProxy {
  getTextContent: () => Promise<{ items: { str: string }[] }>;
}

// ─── PDF Extraction ───────────────────────────────────────────
// Dynamically loads pdf.js from CDN so we don't need a build step.
// Caches the loaded library in window.pdfjsLib after first load.
const PDFJS_URL = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js";
const PDFJS_WORKER_URL = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
/** SHA-512 of PDFJS_URL: the browser refuses to run the script if the CDN ever serves different bytes. Workers can't have one. */
const PDFJS_INTEGRITY =
  "sha512-q+4liFwdPC/bNdhUpZx6aXDx/h77yEQtn4I1slHydcbZK34nLaR3cAeYSJshoxIOq3mjEf7xJE8YWIUHMn+oCQ==";

async function loadPDFJS(): Promise<Window["pdfjsLib"]> {
  if (window.pdfjsLib) return window.pdfjsLib;
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = PDFJS_URL;
    script.integrity = PDFJS_INTEGRITY;
    script.crossOrigin = "anonymous"; // SRI needs a CORS response
    script.onload = () => {
      window.pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS_WORKER_URL;
      resolve(window.pdfjsLib as Window["pdfjsLib"]);
    };
    script.onerror = () => {
      script.remove();
      reject(new Error("The PDF reader could not be loaded, or failed its integrity check. Check your connection and try again."));
    };
    document.head.appendChild(script);
  });
}

export async function extractPDFText(file: File) {
  const pdfjsLib = await loadPDFJS();
  const arrayBuffer = await file.arrayBuffer();
  // isEvalSupported: false closes CVE-2024-4367 (a crafted font in a PDF could run script through eval).
  const pdf = await pdfjsLib.getDocument({ data: arrayBuffer, isEvalSupported: false }).promise;
  const pageTexts: string[] = [];
  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    // Join items; insert space between text runs, newline between pages
    pageTexts.push(
      content.items.map((item) => item.str).join(" ").replace(/\s{2,}/g, " ")
    );
  }
  return { text: pageTexts.join("\n\n"), pages: pdf.numPages };
}
