// Parse every ```mermaid block in the given Markdown files with the real mermaid parser.
// Usage: node parse_mermaid.mjs file1.md file2.md ...   Exit code 1 if any block fails.
import { JSDOM } from "jsdom";
import fs from "node:fs";

const dom = new JSDOM("<!DOCTYPE html><body></body>", { pretendToBeVisual: true });
globalThis.window = dom.window;
globalThis.document = dom.window.document;
globalThis.DOMParser = dom.window.DOMParser;
globalThis.Element = dom.window.Element;
globalThis.HTMLElement = dom.window.HTMLElement;
const { default: mermaid } = await import("mermaid");
mermaid.initialize({ startOnLoad: false });

let failures = 0, blocks = 0;
for (const file of process.argv.slice(2)) {
  const text = fs.readFileSync(file, "utf8");
  const re = /```mermaid\n([\s\S]*?)```/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    blocks++;
    try {
      await mermaid.parse(m[1]);
    } catch (e) {
      failures++;
      console.log(`FAIL ${file}: ${String(e.message || e).split("\n").slice(0, 4).join(" | ")}`);
    }
  }
}
console.log(`mermaid blocks parsed: ${blocks}, failures: ${failures}`);
process.exit(failures ? 1 : 0);
