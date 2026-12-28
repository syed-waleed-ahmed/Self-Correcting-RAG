// Serves the exported site as the Render static site does, with the security headers of
// render.yaml, so that a violation of its Content-Security-Policy also shows up in the tests.
//
//   node --experimental-strip-types e2e/static-server.ts <port> <api origin>
import { createReadStream, existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../out", import.meta.url));
const blueprint = readFileSync(new URL("../../render.yaml", import.meta.url), "utf8");
const [port = "3101", api = "http://127.0.0.1:8101"] = process.argv.slice(2);

const scripts = existsSync(root) ? readdirSync(root, { recursive: true, encoding: "utf8" }).filter((name) => name.endsWith(".js")) : [];
if (!scripts.some((name) => readFileSync(join(root, name), "utf8").includes(api))) {
  throw new Error(`web/out was not built for this API. Run: NEXT_PUBLIC_API_BASE_URL=${api} npm run build`);
}

const policy = /name: Content-Security-Policy\s+value: "([^"]+)"/.exec(blueprint)?.[1];
if (!policy) throw new Error("render.yaml has no Content-Security-Policy");
// Any port, because each test sends the page's requests on to a server of its own (fixtures.ts),
// and Playwright's Firefox checks the policy again for the address they really go to.
const served = policy.replace("https://scrag-api.onrender.com", api.replace(/\d+$/, "*"));
const headers = { "content-security-policy": served, "x-frame-options": "DENY" };

const TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".jpg": "image/jpeg",
  ".woff2": "font/woff2",
  ".txt": "text/plain; charset=utf-8",
};

createServer((request, response) => {
  const path = normalize(decodeURIComponent(new URL(request.url ?? "/", "http://x").pathname));
  let file = join(root, path);
  if (existsSync(file) && statSync(file).isDirectory()) file = join(file, "index.html");
  const found = file.startsWith(root) && existsSync(file);
  if (!found) file = join(root, "404.html");
  response.writeHead(found ? 200 : 404, { ...headers, "content-type": TYPES[extname(file)] ?? "application/octet-stream" });
  createReadStream(file).pipe(response);
}).listen(Number(port), "127.0.0.1", () => console.log(`http://127.0.0.1:${port}`));
