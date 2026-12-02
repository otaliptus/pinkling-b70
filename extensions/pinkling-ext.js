/**
 * pi (@earendil-works/pi-coding-agent) extension for fast local Inkling-2-Mini inference on Arc Pro B70:
 * 1. Static, 100% KV-cache-stable `promptGuidelines` in `before_agent_start`:
 *    - Prefer native `read` (`offset`/`limit`), `edit`, `write` over `bash` `cat`/`sed`/`head`.
 *    - Batch 2-4 independent read-only `read`/`bash` calls in parallel in the same assistant turn.
 *    - Bound foreground `bash` commands (< 15s, capped line counts, redirect noisy logs to `/tmp/*.log`).
 * 2. Line-snapped head+tail truncation in `tool_result` for verbose `bash` outputs (> 24 KB):
 *    - Saves full output to `/tmp/pi-bash-<id>.log` and returns 8 KB head + 14 KB tail so large shell
 *      dumps do not bloat full-attention KV context.
 */
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

const BASH_MAX_BYTES = 24 * 1024;
const BASH_HEAD_CHARS = 8 * 1024;
const BASH_TAIL_CHARS = 14 * 1024;

const INKLING_PROMPT_GUIDELINES = [
  "Prefer native file tools (`read` with `offset`/`limit`, `edit`, `write`) over `bash` `cat`, `head`, `tail`, `sed`, or `python -c` file dumps",
  "Batch independent read-only checks in parallel: when inspecting multiple files or running independent searches, emit 2 to 4 `read` or `bash` tool calls in the same assistant turn instead of one per turn",
  "Keep foreground `bash` commands fast (< 15s) and bounded: cap `rg`/`grep`/`find` output (`-m 50` or `| head -n 120`) and redirect verbose command logs to `/tmp/*.log`",
];

function snapHead(text, limit) {
  if (text.length <= limit) return text;
  const nl = text.lastIndexOf("\n", limit);
  return nl >= limit - 512 && nl > 0 ? text.slice(0, nl) : text.slice(0, limit);
}

function snapTail(text, limit) {
  if (text.length <= limit) return text;
  const start = text.length - limit;
  const nl = text.indexOf("\n", start);
  return nl !== -1 && nl <= start + 512 ? text.slice(nl + 1) : text.slice(start);
}

export default function piInklingExtension(pi) {
  pi.on("before_agent_start", async (event) => {
    const guidelines = event.systemPromptOptions?.promptGuidelines;
    if (Array.isArray(guidelines)) {
      for (const rule of INKLING_PROMPT_GUIDELINES) {
        if (!guidelines.includes(rule)) guidelines.push(rule);
      }
    }
  });

  pi.on("tool_result", async (event) => {
    if (event.toolName !== "bash" || !Array.isArray(event.content)) return undefined;
    const parts = [];
    for (const part of event.content) {
      if (part && part.type === "text" && typeof part.text === "string") parts.push(part.text);
      else return undefined;
    }
    const fullText = parts.join("\n");
    if (Buffer.byteLength(fullText, "utf8") <= BASH_MAX_BYTES) return undefined;

    let fullPath = typeof event.details?.fullOutputPath === "string" ? event.details.fullOutputPath : "";
    if (!fullPath) {
      const safeId = String(event.toolCallId || Date.now()).replace(/[^a-zA-Z0-9_.-]/g, "_").slice(0, 64);
      fullPath = path.join(os.tmpdir(), `pi-bash-${safeId}.log`);
      try {
        fs.writeFileSync(fullPath, fullText, "utf8");
      } catch {
        fullPath = "";
      }
    }

    const head = snapHead(fullText, BASH_HEAD_CHARS);
    const tail = snapTail(fullText, BASH_TAIL_CHARS);
    const middle = fullText.slice(head.length, Math.max(head.length, fullText.length - tail.length));
    const omittedLines = middle ? middle.split("\n").length : 0;
    const omittedBytes = Buffer.byteLength(middle, "utf8");
    const hint = fullPath
      ? `full output saved to ${fullPath} — inspect ranges with \`read\` (\`offset\`/\`limit\`)`
      : "re-run with narrower filters if needed";
    const notice = `\n\n... [truncated ${omittedLines} lines (${omittedBytes} bytes) to keep KV context fast; ${hint}] ...\n\n`;

    return {
      content: [{ type: "text", text: head + notice + tail }],
      details: {
        ...(event.details && typeof event.details === "object" ? event.details : {}),
        ...(fullPath ? { fullOutputPath: fullPath } : {}),
        truncatedByPinkling: true,
      },
    };
  });
}
