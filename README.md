# Amanni

A headless browser interface for agentic web navigation.

Based on [Lightpanda](https://github.com/lightpanda-io/browser.git).

## Overview

Amanni is a browser that navigates the web via an AI agent. The agent reads pages as structured Markdown DOM, decides what to click or where to navigate, and synthesizes a custom HTML interface for the user. The user interacts with the synthesized page; every click or input is routed back to the agent for the next step.

## Architecture

The system has three layers:

- **Browser engine** (Lightpanda): headless Chromium-compatible browser with V8 JavaScript engine
- **Agent loop**: LLM-driven agent that reads Markdown DOM, plans actions (click, input, navigate, capture, done)
- **Interface synthesizer**: LLM-driven renderer that builds a navigable HTML page from the agent's findings

### Agent loop

The agent receives the current page as Markdown DOM with numbered interactive elements `[0]`, `[1]`, `[2]`. It outputs a JSON array of tool calls. Supported tools: `navigate`, `click`, `input`, `scroll`, `back`, `forward`, `extract`, `capture`, `done`.

### Living sessions

Each user query spawns a session memory that accumulates:
- Captured snippets and artifacts
- Page digests (domain, title, summary)
- Design fingerprints for visual coherence
- Pending questions from the agent
- User seeds for future context

Sessions survive across page transitions. The interface remembers where the user has been and what they have found.

---

## Quick Start

```bash
# Navigate to a URL
./zig-out/bin/amanni https://example.com

# Search the web (DuckDuckGo)
./zig-out/bin/amanni "lightpanda headless browser"

# Launch the autonomous agent
./zig-out/bin/amanni agent "Find the latest release on GitHub"

# Open the native GUI interface
./zig-out/bin/amanni interface
```

---

## Interactive CLI Navigation

When you pass a URL or search query, Amanni loads the page, renders it as Markdown, displays indexed interactive elements, and drops you into a prompt (`>`).

### Commands

| Command | Description |
|---------|-------------|
| `help` | Show all available commands |
| `quit` / `exit` | Close the browser |
| `<number>` | Click the element at the given DOM index (e.g. `0`, `1`) |
| `<number> : <text>` | Fill an input/textarea at the given index (e.g. `0 : hello`) |
| `<url>` | Navigate to a URL directly (e.g. `https://example.com`, `http://example.com`) |
| `<query>` | Search DuckDuckGo for the query text |
| `/url <url>` | Explicit URL navigation (useful for ambiguous input) |
| `back` / `<` | Go back in navigation history |
| `forward` / `>` | Go forward in navigation history |
| `tabs` | List all open tabs |
| `new_tab` | Open a new parallel tab |
| `switch_tab <n>` | Switch focus to tab `n` |
| `close_tab <n>` | Close tab `n` (cannot close the last tab) |

### Search Results & DOM Index

On DuckDuckGo search result pages, the search results are indexed first (`[0]`, `[1]`, `[2]`...) and displayed in a `Results:` section. Other interactive elements (links, buttons, inputs) continue the numbering after the search results.

This means you can click search results directly by their displayed index:

```console
$ ./zig-out/bin/amanni "amanni headless browser"
# amanni headless browser at DuckDuckGo
Source: https://duckduckgo.com/...

## DOM
Results:
  [0] GitHub - dhamaniasad/HeadlessBrowsers ...
  [1] Best Headless Browsers of 2026 ...
  [2] Introducing Salesforce Headless 360 ...

> 0
# GitHub - dhamaniasad/HeadlessBrowsers
...
```

**Note**: `back` from a search result returns you to the DuckDuckGo results page with correct formatting (not raw DOM).

---

## Navigation Examples

### Basic URL Navigation

```console
$ ./zig-out/bin/amanni https://example.com
# Example Domain
Source: https://example.com

This domain is for use in documentation examples.

## DOM
Links:
  [0] More information — https://www.iana.org/domains/example

> 0
# IANA — Internet Assigned Numbers Authority
Source: https://www.iana.org/domains/example
...

> back
# Example Domain
Source: https://example.com
...

> quit
```

### Search → Click → Back

```console
$ ./zig-out/bin/amanni "lightpanda browser"
# lightpanda browser at DuckDuckGo
Source: https://duckduckgo.com/...

## DOM
Results:
  [0] Lightpanda | The headless browser — https://lightpanda.io/
  [1] GitHub - lightpanda-io/browser ...

> 0
# Lightpanda | The headless browser
Source: https://lightpanda.io/
...

> back
# lightpanda browser at DuckDuckGo
Source: https://duckduckgo.com/...

## DOM
Results:
  [0] Lightpanda | The headless browser — https://lightpanda.io/
...

> quit
```

### Form Filling

```console
$ ./zig-out/bin/amanni duckduckgo.com
# DuckDuckGo
Source: https://duckduckgo.com

## DOM
Inputs:
  [0] Untitled — placeholder="Search without being tracked"

> 0 : amanni browser
# amanni browser at DuckDuckGo
...

> quit
```

### Multi-Tab Session

```console
$ ./zig-out/bin/amanni example.com
# Example Domain
...

> new_tab
New tab [1] opened.

> https://duckduckgo.com
# DuckDuckGo
...

> tabs
Tabs:
  [0]   Example Domain — https://example.com
  [1] * DuckDuckGo — https://duckduckgo.com

> switch_tab 0
Switched to tab [0].

> close_tab 1
Closed tab [1]. Active: [0]

> quit
```

---

## Autonomous Agent

The agent mode runs an LLM-powered autonomous browser that navigates, searches, clicks, and extracts information on your behalf.

### Launch

```bash
./zig-out/bin/amanni agent "Find the latest release of Amanni on GitHub"
```

The agent:
1. Plans a sequence of actions using an LLM (configured via `llm_config.json`)
2. Navigates to relevant pages
3. Clicks links and fills forms as needed
4. Extracts and summarizes information
5. Returns a final answer

### Example Agent Tasks

```bash
# Research task
./zig-out/bin/amanni agent "What are the top 3 headless browsers in 2026 ?"

# Navigation + extraction
./zig-out/bin/amanni agent "Go to example.com and tell me what the page says"

# Multi-step research
./zig-out/bin/amanni agent "Find the Wikipedia page for Zig programming language and summarize its history"
```

---

## Native Interface

```bash
./zig-out/bin/amanni interface
```

The interface opens a native window with a WebKit view. Type a query in the address bar and the agent begins.

### Tabs

Virtual tabs store HTML snapshots. The active tab is rendered in the WebView. Background tabs show loading spinners until the agent finishes, then display a notification dot. Switching re-wraps the stored content with fresh chrome (tab bar, FAB, radar).

---

## Configuration

### Agent LLM

Create `llm_config.json` for the agent LLM:

```json
{
  "provider": "mistral",
  "api_key": "your-api-key",
  "model": "codestral-2508",
  "base_url": "https://api.mistral.ai/v1"
}
```

### Interface LLM

Create `ui_llm_config.json` for the interface renderer:

```json
{
  "provider": "mistral",
  "api_key": "your-api-key",
  "model": "mistral-small-latest",
  "base_url": "https://api.mistral.ai/v1"
}
```

Supported providers: `openai`, `anthropic`, `google gemini`, `groq`, `cerebras`, `mistral`, `ollama`, or any OpenAI-compatible endpoint. Set `provider`, `api_key`, `model`, and `base_url` as needed.

### Agent Behavior

Create `agent_config.json` for agent behavior:

```json
{
  "max_steps": 8,
  "max_actions_per_step": 3,
  "max_failures": 3,
  "llm_timeout_ms": 90000,
  "step_timeout_ms": 120000,
  "use_thinking": true
}
```

| Option | Description |
|--------|-------------|
| `max_steps` | Maximum agent reasoning steps before stopping |
| `max_actions_per_step` | Max actions per step (clicks, fills, navigations) |
| `max_failures` | Max consecutive failures before aborting |
| `llm_timeout_ms` | Timeout for LLM API calls |
| `step_timeout_ms` | Timeout per browsing step |
| `use_thinking` | Enable LLM thinking/reasoning mode |

---

## Build

### Build Modes

| Command | Speed | Safety | Use Case |
|---------|-------|--------|----------|
| `make build-dev` | Slow | Full checks | Development |
| `make build` (ReleaseFast) | Fast | No overflow checks | Production / Benchmark |
| `make build` with `-Doptimize=ReleaseSafe` | Fast | Overflow checks | Recommended for production |

```bash
# Debug build (current default)
./zig-0.15.2/zig build -Dprebuilt_v8_path=.lp-cache/prebuilt-v8/libc_v8_14.0.365.4_macos_x86_64.a

# Optimized release build
./zig-0.15.2/zig build -Doptimize=ReleaseFast -Dprebuilt_v8_path=.lp-cache/prebuilt-v8/libc_v8_14.0.365.4_macos_x86_64.a
```

---

## Tips & Troubleshooting

### Back / Forward on DuckDuckGo
DuckDuckGo inserts intermediate tracking pages in browser history. The CLI implements a **smart back** that automatically skips these empty intermediate pages and returns you directly to the search results.

### URL Navigation in Session
Type any URL directly at the prompt: `https://example.com`, `http://example.com`, `example.com`. The parser detects URLs before interpreting them as index commands.

### Index Out of Range
If you see `Error: index X out of range`, the page may have dynamically updated its DOM. Type `back` and then try again, or wait a moment for SPA hydration to complete.

### Empty Search Results
If DuckDuckGo shows "No results found", the page may still be loading JavaScript content. The CLI waits for SPA hydration, but some sites need more time. Try `back` then re-navigating.

### LLM Agent Timeouts
If the agent seems stuck, it may be waiting for the LLM API or the search engine backend. Check your `llm_config.json` credentials and network connectivity.

---

## License

GNU Affero General Public License v3. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
