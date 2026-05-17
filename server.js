import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";

const root = process.cwd();
const port = Number(process.env.PORT || 5173);

const types = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".svg": "image/svg+xml; charset=utf-8",
  ".pdf": "application/pdf"
};

function safePath(url) {
  const path = decodeURIComponent(new URL(url, "http://localhost").pathname);
  const clean = normalize(path === "/" ? "index.html" : path.replace(/^\/+/, "")).replace(/^(\.\.[/\\])+/, "");
  return join(root, clean);
}

createServer(async (req, res) => {
  try {
    const file = safePath(req.url || "/");
    const data = await readFile(file);
    res.writeHead(200, { "Content-Type": types[extname(file).toLowerCase()] || "application/octet-stream" });
    res.end(data);
  } catch {
    res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Not found");
  }
}).listen(port, "127.0.0.1", () => {
  console.log(`NanoMaps simulator running at http://127.0.0.1:${port}`);
});
