# AGENTS.md

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to open a pull request (CLA, dev setup, pre-PR checks).

## Tests

```bash
make test                                       # Run all tests
make test F="server"                            # Filter by substring
TEST_FILTER="WebApi: #selector_all" make test   # Filter main + subtest (separator: #)
TEST_VERBOSE=true make test
TEST_FAIL_FIRST=true make test
METRICS=true make test                          # Capture allocation/duration metrics as JSON
```

The custom test runner (`src/test_runner.zig`) detects memory leaks in debug builds. **A test that allocates without freeing fails** — not just lints.

## Formatting

```bash
zig fmt --check ./*.zig ./**/*.zig    # Exact command CI runs
```

`zig build` depends on the fmt step, so a local build catches drift too.

## Conventions

Mirror the patterns in neighboring files. In particular:

- `@import` alias case follows the imported file's basename (`const Frame = @import("Frame.zig")`, `const ast = @import("ast.zig")`).
- Prefer struct-init type inference (`.{ ... }`) where the expected type is known from the function signature or variable annotation.

## Thread Safety

The interface mode runs the **entire browser pipeline on the main thread**.
`handleMessage` is invoked synchronously by the native window framework
(macOS: WKWebView callback on the main thread; Linux: GTK main loop).

Never spawn a `std.Thread` to execute agent/browser work. The Debug-mode
GPA is **not thread-safe**. Any concurrent alloc/free from a worker thread
while the main thread runs the browser will produce double-free / segfault.

**Known thread boundaries:**
- Main thread: window message loop → `handleMessage` → `processQuery` → browser
- Network thread: `app.network.run()` — isolated HTTP layer, communicates via
  `Inbox` (mutex-protected queue). Never touches browser / session / runner.
- Inference thread pool: local-only parallel compute (GEMV), no alloc/free
  from shared GPA.

## SPA Hydration Timeouts

Many modern sites (Fnac, Amazon, Twitter/X) inject content via JS long after
`DOMContentReady`. The runner considers the page "done" when the initial DOM
is ready, but the meaningful content arrives seconds later via JS execution.

Current delays after `runner.wait(.done)`:
- `navigateAndRender` / `navigateOnly`: 5s initial, + 8s retry if DOM empty
- `refreshStateOnly` (agent step refresh): 5s retry if DOM empty

If a site is still empty after ~13s total, it likely requires more aggressive
JS execution or is blocked by anti-bot / WAF (e.g. Les Echos "Access Denied").
