#!/usr/bin/env bun
/**
 * Codex wrapper that reads session JSONL files and sends OTEL traces to Laminar.
 *
 * Session files are written to ~/.codex/sessions/ and contain full conversation data.
 *
 * Usage:
 *   bun run index.ts [codex args...]
 *
 * Environment:
 *   LMNR_PROJECT_API_KEY - Laminar API key (required)
 *   CODEX_BIN - Path to codex binary (optional, defaults to 'codex' in PATH)
 *   CODEX_LMNR_DEBUG - Enable debug output
 */

import { spawn } from "node:child_process";
import { existsSync, readFileSync, appendFileSync, mkdirSync, readdirSync, statSync } from "node:fs";
import { join, dirname } from "node:path";
import { homedir } from "node:os";

import { Laminar, getTracer, getTracerProvider } from "@lmnr-ai/lmnr";
import { context, SpanStatusCode, Span, Context } from "@opentelemetry/api";
import { trace } from "@opentelemetry/api";

const LMNR_API_KEY = process.env.LMNR_PROJECT_API_KEY || "";

type Message = {
  type?: string;
  role?: string;
  content?: ContentItem[];
  call_id?: string;
  name?: string;
  arguments?: string;
  output?: string;
  input?: string;
  summary?: SummaryItem[];
  status?: string;
  encrypted_content?: string;
};

type ContentItem = {
  type?: string;
  text?: string;
};

type SummaryItem = {
  type?: string;
  text?: string;
};

type SessionEvent = {
  type: string;
  payload: Record<string, unknown>;
  timestamp?: string;
};

type TokenUsage = {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  cached_input_tokens?: number;
};

type ToolSpanInfo = {
  span: Span;
  startTime: Date;
  name: string;
  args: string;
};

type State = {
  running: boolean;
  filePos: number;
  sessionId: string;
  cwd: string;
  version: string;
  allMessages: Message[];
  model: string;
  turnSpan: Span | null;
  turnCtx: Context | null;
  turnStart: Date | null;
  hasAssistantResponse: boolean;
  toolSpans: Map<string, ToolSpanInfo>;
};

function setupTracer() {
  if (!LMNR_API_KEY) {
    console.error("Warning: LMNR_PROJECT_API_KEY not set");
  }

  Laminar.initialize({
    projectApiKey: LMNR_API_KEY,
  });

  return getTracer();
}

function findLatestSessionFile(sessionsDir: string): string | null {
  if (!existsSync(sessionsDir)) return null;

  let latestFile: string | null = null;
  let latestTime = 0;

  function walkDir(dir: string) {
    const entries = readdirSync(dir, { withFileTypes: true });
    for (const entry of entries) {
      const fullPath = join(dir, entry.name);
      if (entry.isDirectory()) {
        walkDir(fullPath);
      } else if (entry.name.endsWith(".jsonl")) {
        const stat = statSync(fullPath);
        if (stat.ctimeMs > latestTime) {
          latestTime = stat.ctimeMs;
          latestFile = fullPath;
        }
      }
    }
  }

  walkDir(sessionsDir);
  return latestFile;
}

type AssistantContent = {
  type: string;
  text?: string;
  toolCallId?: string;
  toolName?: string;
  input?: unknown;
  output?: { type: "text" | "json"; value: unknown };
  providerMetadata?: { codex: { encrypted_content: string } };
};

type InputMessage = {
  role: string;
  content?: string | AssistantContent[];
};

function buildGenAiAttributes(
  messages: Message[],
  model: string,
  usage?: TokenUsage,
  logDebug?: (msg: string) => void
): Record<string, string | number | boolean> {
  const log = logDebug || (() => {});
  log(`buildGenAiAttributes: processing ${messages.length} messages`);

  const attrs: Record<string, string | number | boolean> = {
    "lmnr.span.type": "LLM",
    "gen_ai.system": "OpenAI",
    "gen_ai.request.model": model,
  };

  // Start with system message placeholder (actual instructions not available from session)
  const inputMessages: InputMessage[] = [
    { role: "system", content: "[Codex system instructions]" },
  ];
  let outputMessage: InputMessage | null = null;
  let currentAssistantContent: AssistantContent[] = [];
  const toolCallNames: Map<string, string> = new Map();
  const uniqueTools: Set<string> = new Set();

  function flushAssistant() {
    if (currentAssistantContent.length > 0) {
      inputMessages.push({
        role: "assistant",
        content: currentAssistantContent,
      });
      currentAssistantContent = [];
    }
  }

  for (const msg of messages) {
    const msgType = msg.type;
    log(`  - msg type: ${msgType}, role: ${msg.role || "n/a"}`);

    // User/assistant/system messages
    if (msgType === "message") {
      const role = msg.role || "user";
      const contentItems = msg.content || [];

      for (const item of contentItems) {
        if (item.type === "input_text") {
          flushAssistant();
          inputMessages.push({
            role,
            content: item.text || "",
          });
        } else if (item.type === "output_text") {
          const text = item.text || "";
          // System messages use output_text but should be treated as input context
          if (role === "system") {
            flushAssistant();
            inputMessages.push({
              role: "system",
              content: text,
            });
          } else {
            currentAssistantContent.push({ type: "text", text });
            outputMessage = { role: "assistant", content: text };
          }
        }
      }
    }

    // Reasoning - add to current assistant content
    else if (msgType === "reasoning") {
      const summary = msg.summary || [];
      const texts = summary
        .filter((s) => s.type === "summary_text")
        .map((s) => s.text || "");
      if (texts.length > 0) {
        const reasoningText = texts.join("\n");
        // Insert reasoning at beginning of content
        currentAssistantContent.unshift({ type: "reasoning", text: reasoningText });
      }
    }

    // Function call (tool use by assistant)
    else if (msgType === "function_call") {
      const callId = msg.call_id || "";
      const name = msg.name || "";
      const args = msg.arguments || "{}";
      // Track tool name for later use
      toolCallNames.set(callId, name);
      uniqueTools.add(name);
      // Parse arguments as JSON if possible
      let inputParsed: unknown;
      try {
        inputParsed = JSON.parse(args);
      } catch {
        inputParsed = args;
      }
      currentAssistantContent.push({
        type: "tool-call",
        toolCallId: callId,
        toolName: name,
        input: inputParsed,
      });
    }

    // Function call output (tool response) - separate message with role: "tool"
    else if (msgType === "function_call_output") {
      flushAssistant();
      const callId = msg.call_id || "";
      const outputRaw = msg.output || "";
      // Try to parse output as JSON
      let outputValue: unknown;
      let outputType: "text" | "json" = "text";
      try {
        outputValue = JSON.parse(outputRaw);
        outputType = "json";
      } catch {
        outputValue = outputRaw;
      }
      // Tool message with content array containing tool-result
      inputMessages.push({
        role: "tool",
        content: [{
          type: "tool-result",
          toolCallId: callId,
          toolName: toolCallNames.get(callId) || "unknown",
          output: { type: outputType, value: outputValue },
        }],
      });
    }

    // Custom tool call (apply_patch, etc.)
    else if (msgType === "custom_tool_call") {
      const callId = msg.call_id || "";
      const name = msg.name || "";
      const toolInput = msg.input || "";
      uniqueTools.add(name);
      currentAssistantContent.push({
        type: "tool-call",
        toolCallId: callId,
        toolName: name,
        input: toolInput,
      });
    }

    // Compaction - encrypted/compressed context from /compact
    else if (msgType === "compaction") {
      const encryptedContent = msg.encrypted_content || "";
      // Add placeholder with providerMetadata (actual content is encrypted by OpenAI)
      currentAssistantContent.push({
        type: "text",
        text: "[Compacted assistant context]",
        providerMetadata: encryptedContent
          ? { codex: { encrypted_content: encryptedContent } }
          : undefined,
      });
    }
  }

  // Flush any remaining assistant message
  flushAssistant();

  log(`  Final: ${inputMessages.length} input messages, output: ${outputMessage ? "yes" : "no"}`);

  // Set input/output as JSON strings
  if (inputMessages.length > 0) {
    attrs["lmnr.span.input"] = JSON.stringify(inputMessages);
  }
  if (outputMessage) {
    attrs["lmnr.span.output"] = JSON.stringify([outputMessage]);
  }

  // Add tool definitions from observed tool calls (as array of JSON strings)
  if (uniqueTools.size > 0) {
    const tools = Array.from(uniqueTools).map((name) =>
      JSON.stringify({ type: "function", name })
    );
    (attrs as Record<string, unknown>)["ai.prompt.tools"] = tools;
  }

  // Token usage
  if (usage) {
    if (usage.input_tokens !== undefined) {
      attrs["gen_ai.usage.input_tokens"] = usage.input_tokens;
    }
    if (usage.output_tokens !== undefined) {
      attrs["gen_ai.usage.output_tokens"] = usage.output_tokens;
    }
    if (usage.total_tokens !== undefined) {
      attrs["gen_ai.usage.total_tokens"] = usage.total_tokens;
    }
    if (usage.cached_input_tokens !== undefined) {
      attrs["gen_ai.usage.cache_read_input_tokens"] = usage.cached_input_tokens;
    }
  }

  return attrs;
}

async function main(): Promise<number> {
  const tracer = setupTracer();
  const debug = !!process.env.CODEX_LMNR_DEBUG;

  // Debug log file - stored in script directory for easy cleanup
  const scriptDir = dirname(new URL(import.meta.url).pathname);
  const logPath = join(scriptDir, "log", "codex-lmnr.log");
  if (debug) {
    mkdirSync(dirname(logPath), { recursive: true });
    appendFileSync(logPath, `\n${"=".repeat(60)}\n`);
    appendFileSync(logPath, `Session started: ${new Date().toISOString()}\n`);
  }

  function logDebug(msg: string) {
    if (debug) {
      const time = new Date().toISOString().slice(11, 23);
      appendFileSync(logPath, `[${time}] ${msg}\n`);
    }
  }

  // Find codex binary and sessions directory
  const codexHome = process.env.CODEX_HOME || join(homedir(), ".codex");
  const codexBin = process.env.CODEX_BIN || "codex";
  const sessionsDir = join(codexHome, "sessions");

  logDebug(`Sessions dir: ${sessionsDir}`);

  // State
  const state: State = {
    running: true,
    filePos: 0,
    sessionId: "",
    cwd: "",
    version: "",
    allMessages: [],
    model: "",
    turnSpan: null,
    turnCtx: null,
    turnStart: null,
    hasAssistantResponse: false,
    toolSpans: new Map(),
  };

  function processLine(line: string) {
    let data: SessionEvent;
    try {
      data = JSON.parse(line);
    } catch {
      return;
    }

    const eventType = data.type;
    const payload = data.payload || {};

    logDebug(`Event: ${eventType}`);

    // Session metadata - marks new session
    if (eventType === "session_meta") {
      // Close any existing spans
      for (const [, info] of state.toolSpans) {
        info.span.end();
      }
      if (state.turnSpan) {
        state.turnSpan.end();
      }

      // Reset state
      state.sessionId = (payload.id as string) || "unknown";
      state.cwd = (payload.cwd as string) || "";
      state.version = (payload.cli_version as string) || "";
      state.allMessages = [];
      state.toolSpans = new Map();
      state.turnSpan = null;
      state.turnCtx = null;
      state.turnStart = null;
      state.hasAssistantResponse = false;

      logDebug(`New session: ${state.sessionId}`);
    }

    // Turn context - get model name
    else if (eventType === "turn_context") {
      state.model = (payload.model as string) || "";
    }

    // Compacted - context was compacted, use replacement history or summary
    else if (eventType === "compacted") {
      const replacementHistory = payload.replacement_history as Message[] | undefined;
      const summaryMessage = payload.message as string | undefined;
      const isRemote = replacementHistory && Array.isArray(replacementHistory);

      // Version of Codex templates used for parsing - update when Codex changes
      const codexTemplateVersion = "0.1.2505092016";

      // Create a span for the compaction itself
      const compactSpan = tracer.startSpan("compact", {
        attributes: {
          "lmnr.span.type": "LLM",
          "gen_ai.system": "OpenAI",
          "gen_ai.request.model": state.model,
          "lmnr.association.properties.session_id": state.sessionId,
          "codex.compaction.type": isRemote ? "remote" : "local",
          "codex.template_version": codexTemplateVersion,
        },
      });

      if (isRemote) {
        // Build input showing what was sent to OpenAI for compaction
        const remoteInput: InputMessage[] = [
          { role: "system", content: "[OpenAI remote compaction - prompt not accessible]" },
        ];
        for (const msg of state.allMessages) {
          if (msg.type === "message") {
            const text = msg.content?.map((c) => c.text).join("\n") || "";
            remoteInput.push({ role: msg.role || "user", content: text });
          }
        }
        compactSpan.setAttribute("lmnr.span.input", JSON.stringify(remoteInput));
        compactSpan.setAttribute("lmnr.span.output", JSON.stringify([
          { role: "assistant", content: "[Compacted via OpenAI server-side]" },
        ]));

        // Remote compaction: use the replacement history as new context
        state.allMessages = replacementHistory;
        logDebug(`Context compacted, using replacement history (${replacementHistory.length} items)`);
        // Log each item type for debugging
        for (const item of replacementHistory) {
          logDebug(`  - replacement item type: ${item.type}, role: ${item.role || "n/a"}`);
        }
      } else if (summaryMessage) {
        // Local compaction: keep existing user messages, add summary as user message
        // (Codex sends summary as user message to LLM, see compact.rs:284-288)
        const userMessages = state.allMessages.filter(
          (msg) => msg.type === "message" && msg.role === "user"
        );

        // Build input messages for the compaction span (what was sent to LLM)
        // System prompt from templates/compact/prompt.md
        const compactSystemPrompt = `You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work.`;

        // Full conversation history sent to compaction LLM
        const compactInput: InputMessage[] = [
          { role: "system", content: compactSystemPrompt },
        ];
        for (const msg of state.allMessages) {
          if (msg.type === "message") {
            const text = msg.content?.map((c) => c.text).join("\n") || "";
            compactInput.push({ role: msg.role || "user", content: text });
          }
        }

        // The summaryMessage includes a prefix (from summary_prefix.md) that Codex adds
        // Format: "{SUMMARY_PREFIX}\n{summary_suffix}" - see compact.rs:161
        // Extract just the LLM-generated part for the output
        const summaryPrefix = `Another language model started to solve this problem and produced a summary of its thinking process. You also have access to the state of the tools that were used by that language model. Use this to build on the work that has already been done and avoid duplicating work. Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:
`;
        const prefixMatched = summaryMessage.startsWith(summaryPrefix);
        const llmOutput = prefixMatched
          ? summaryMessage.slice(summaryPrefix.length)
          : `[summary_prefix.md may differ from codex ${codexTemplateVersion}]\n${summaryMessage}`;

        compactSpan.setAttribute("lmnr.span.input", JSON.stringify(compactInput));
        compactSpan.setAttribute("lmnr.span.output", JSON.stringify([
          { role: "assistant", content: llmOutput },
        ]));

        // Update state with compacted history
        state.allMessages = [
          ...userMessages,
          {
            type: "message",
            role: "user",
            content: [{ type: "input_text", text: summaryMessage }],
          },
        ];
        logDebug(`Context compacted (local), preserved ${userMessages.length} user messages + summary`);
      } else {
        // Fallback: just reset
        state.allMessages = [];
        logDebug("Context compacted, resetting message history");
      }

      compactSpan.setStatus({ code: SpanStatusCode.OK });
      compactSpan.end();
    }

    // Response item (message)
    else if (eventType === "response_item") {
      const msgType = payload.type as string;
      const role = payload.role as string;

      if (msgType === "message") {
        state.allMessages.push(payload as unknown as Message);

        // User message starts a new turn
        if (role === "user" && !state.turnSpan) {
          state.turnStart = new Date();
          logDebug(`Creating turn with session_id: ${state.sessionId}`);
          state.turnSpan = tracer.startSpan("codex.turn", {
            attributes: {
              "lmnr.span.type": "LLM",
              "gen_ai.system": "OpenAI",
              "gen_ai.request.model": state.model,
              "lmnr.association.properties.session_id": state.sessionId,
            },
          });
          state.turnCtx = trace.setSpan(context.active(), state.turnSpan);
        }

        // Assistant message marks turn ready to close
        else if (role === "assistant") {
          state.hasAssistantResponse = true;
        }
      }

      // Function call - track and start tool span
      else if (msgType === "function_call") {
        state.allMessages.push(payload as unknown as Message);
        if (state.turnCtx) {
          const callId = (payload.call_id as string) || "";
          const toolName = (payload.name as string) || "unknown";
          const args = (payload.arguments as string) || "{}";

          logDebug(`Tool call: ${toolName} (call_id=${callId})`);

          const toolSpan = tracer.startSpan(
            toolName,
            {
              attributes: {
                "lmnr.span.type": "TOOL",
                "ai.toolCall.name": toolName,
                "ai.toolCall.id": callId,
                "ai.toolCall.args": args,
                "lmnr.association.properties.session_id": state.sessionId,
              },
            },
            state.turnCtx
          );
          state.toolSpans.set(callId, {
            span: toolSpan,
            startTime: new Date(),
            name: toolName,
            args,
          });
        }
      }

      // Function call output - end tool span
      else if (msgType === "function_call_output") {
        state.allMessages.push(payload as unknown as Message);
        const callId = (payload.call_id as string) || "";
        const output = (payload.output as string) || "";

        const toolInfo = state.toolSpans.get(callId);
        if (toolInfo) {
          state.toolSpans.delete(callId);
          const durationMs = new Date().getTime() - toolInfo.startTime.getTime();

          toolInfo.span.setAttribute("ai.toolCall.result", output);
          toolInfo.span.setAttribute("duration_ms", durationMs);
          toolInfo.span.setStatus({ code: SpanStatusCode.OK });
          toolInfo.span.end();

          logDebug(`Tool complete: ${toolInfo.name} (${durationMs}ms)`);
        }
      }

      // Reasoning
      else if (msgType === "reasoning") {
        state.allMessages.push(payload as unknown as Message);
      }

      // Custom tool call (apply_patch, etc.)
      else if (msgType === "custom_tool_call") {
        state.allMessages.push(payload as unknown as Message);
        if (state.turnCtx) {
          const callId = (payload.call_id as string) || "";
          const toolName = (payload.name as string) || "unknown";
          const toolInput = (payload.input as string) || "";

          logDebug(`Custom tool call: ${toolName} (call_id=${callId})`);

          const toolSpan = tracer.startSpan(
            toolName,
            {
              attributes: {
                "lmnr.span.type": "TOOL",
                "ai.toolCall.name": toolName,
                "ai.toolCall.id": callId,
                "ai.toolCall.args": toolInput,
                "lmnr.association.properties.session_id": state.sessionId,
              },
            },
            state.turnCtx
          );
          toolSpan.setStatus({ code: SpanStatusCode.OK });
          toolSpan.end();
        }
      }
    }

    // Token count event - finalize turn
    else if (eventType === "event_msg" && (payload.type as string) === "token_count") {
      const info = payload.info as Record<string, unknown> | undefined;
      if (info && state.turnSpan && state.hasAssistantResponse) {
        const usage = info.last_token_usage as TokenUsage | undefined;

        // Build attributes from full conversation history
        const attrs = buildGenAiAttributes(state.allMessages, state.model, usage, logDebug);
        for (const [k, v] of Object.entries(attrs)) {
          state.turnSpan.setAttribute(k, v);
        }

        // Duration
        if (state.turnStart) {
          const durationMs = new Date().getTime() - state.turnStart.getTime();
          state.turnSpan.setAttribute("duration_ms", durationMs);
        }

        logDebug(`Ending turn span with ${state.allMessages.length} total messages`);

        state.turnSpan.setStatus({ code: SpanStatusCode.OK });
        state.turnSpan.end();
        state.turnSpan = null;
        state.turnCtx = null;
        state.turnStart = null;
        state.hasAssistantResponse = false;
        state.toolSpans = new Map();
      }
    }
  }

  // Watch sessions
  let lastFile: string | null = null;

  const watchInterval = setInterval(() => {
    if (!state.running) return;

    const currentFile = findLatestSessionFile(sessionsDir);

    if (currentFile && currentFile !== lastFile) {
      logDebug(`New session file: ${currentFile}`);
      lastFile = currentFile;
      state.filePos = 0;
    }

    if (currentFile && existsSync(currentFile)) {
      try {
        const content = readFileSync(currentFile, "utf-8");
        const lines = content.slice(state.filePos).split("\n");
        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed) {
            processLine(trimmed);
          }
        }
        state.filePos = content.length;
      } catch (e) {
        logDebug(`Error reading session: ${e}`);
      }
    }
  }, 100);

  // Run codex
  const args = process.argv.slice(2);
  const proc = spawn(codexBin, args, {
    stdio: "inherit",
  });

  const exitCode = await new Promise<number>((resolve) => {
    proc.on("close", (code) => resolve(code || 0));
    proc.on("error", (err) => {
      console.error(`Failed to start codex: ${err.message}`);
      resolve(1);
    });
  });

  // Stop watcher
  state.running = false;
  clearInterval(watchInterval);

  // Wait a bit for final processing
  await new Promise((r) => setTimeout(r, 500));

  // Cleanup spans
  for (const [, info] of state.toolSpans) {
    info.span.end();
  }
  if (state.turnSpan) {
    state.turnSpan.end();
  }

  // Flush traces
  const provider = getTracerProvider() as { forceFlush?: () => Promise<void> };
  await provider.forceFlush?.();

  if (debug) {
    appendFileSync(logPath, `Session ended: ${new Date().toISOString()}\n`);
  }

  return exitCode;
}

main().then((code) => process.exit(code));
