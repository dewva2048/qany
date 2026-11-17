// Talks to the qany daemon (`qany serve`). Nothing here depends on Raycast, so it can be
// run on its own.

import { readFile } from "node:fs/promises";
import { homedir } from "node:os";

export type Kind = "hybrid" | "text" | "semantic" | "name";

export interface Result {
  path: string;
  name: string;
  ext: string;
  source: string | null;
  is_dir: boolean;
  size: number;
  modified: string;
  score: number;
  ranks?: Record<string, number>;
  match: { page: number | null; line: number | null; heading: string | null; snippet: string };
}

export interface SearchData {
  query: string;
  kind: string;
  elapsed_ms: number;
  reranker?: string | null;
  results: Result[];
}

export interface SearchOptions {
  query: string;
  kind: Kind;
  deep?: boolean;
  limit?: number;
  stateFile?: string;
  signal?: AbortSignal;
}

/** The daemon is not running, or cannot be reached. */
export class DaemonUnavailable extends Error {}

export const DEFAULT_STATE_FILE = "~/.local/share/query_any/index.daemon.json";

function expand(path: string): string {
  return path.startsWith("~/") ? homedir() + path.slice(1) : path;
}

async function readState(stateFile: string): Promise<{ port: number; token: string }> {
  let text: string;
  try {
    text = await readFile(expand(stateFile), "utf-8");
  } catch {
    throw new DaemonUnavailable("no daemon state file");
  }
  try {
    const state = JSON.parse(text);
    const port = Number(state.port);
    if (!Number.isInteger(port) || typeof state.token !== "string") throw new Error("bad state");
    return { port, token: state.token };
  } catch {
    throw new DaemonUnavailable("unreadable daemon state file");
  }
}

export async function search(options: SearchOptions): Promise<SearchData> {
  const { port, token } = await readState(options.stateFile || DEFAULT_STATE_FILE);
  const params = new URLSearchParams({
    q: options.query,
    kind: options.kind,
    n: String(options.limit ?? 30),
  });
  if (options.deep && options.kind === "hybrid") params.set("deep", "1");

  let response: Response;
  try {
    response = await fetch(`http://127.0.0.1:${port}/api/search?${params}`, {
      headers: { "X-Qany-Token": token },
      signal: options.signal,
    });
  } catch (error) {
    if (options.signal?.aborted) throw error;
    // The state file outlived its daemon.
    throw new DaemonUnavailable("the daemon does not answer");
  }
  const reply = (await response.json()) as { data: SearchData | null; error: string | null };
  if (!response.ok || reply.data === null) {
    // A wrong token means the file belongs to an earlier daemon.
    if (response.status === 403) throw new DaemonUnavailable("the daemon rejected the token");
    throw new Error(reply.error || `the daemon answered ${response.status}`);
  }
  return reply.data;
}

/** Where in the file the match is, e.g. "p.3" or "L12". */
export function location(result: Result): string | null {
  if (result.match.page !== null) return `p.${result.match.page}`;
  if (result.match.line !== null) return `L${result.match.line}`;
  return null;
}

export function humanSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${value.toFixed(1)} ${units[unit]}`;
}

/** Splits a snippet into plain and matched parts; matches are marked `<<like this>>`. */
export function snippetParts(snippet: string): { text: string; matched: boolean }[] {
  const parts: { text: string; matched: boolean }[] = [];
  for (const piece of snippet.split(/(<<.*?>>)/s)) {
    if (!piece) continue;
    const matched = piece.startsWith("<<") && piece.endsWith(">>");
    parts.push({ text: matched ? piece.slice(2, -2) : piece, matched });
  }
  return parts;
}
