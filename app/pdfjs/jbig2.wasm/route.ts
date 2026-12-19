import { readFile } from "node:fs/promises";
import { join } from "node:path";

// Serve the CCITT decoder on the same origin as the PDF.js worker.
export const dynamic = "force-static";

export async function GET() {
  const bytes = await readFile(join(process.cwd(), "node_modules/pdfjs-dist/wasm/jbig2.wasm"));
  return new Response(bytes, { headers: { "Content-Type": "application/wasm" } });
}
