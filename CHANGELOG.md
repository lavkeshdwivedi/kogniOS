# Changelog

All notable changes to Kogni·OS are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Added
- `NvidiaModel` for NVIDIA NIM's free endpoints (build.nvidia.com, `NVIDIA_API_KEY`), which serve stronger models than the Groq and Gemini free tiers: Kimi K3.1 Pro, GLM 5.3 Flash, MiniMax M3.1 Flash and Qwen4 35B by default. Those endpoints queue on the free tier, so a call that sends nothing for `NVIDIA_TIMEOUT` seconds (default 20) gives up without retries and the chain moves on.

### Changed
- `free_tier_chain()` order is now Groq, Cerebras, OpenRouter, Gemini, NVIDIA, Mistral, Together, xAI, Anthropic, Ollama: OpenRouter's free GLM 5.3 answered a 30k-token request with tools in 3 to 10 seconds, the strongest free model that is also quick.
- OpenRouter's default models are now ones that are still free (`z-ai/glm-5.3:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, then the `openrouter/free` router); the old ones lost their `:free` versions.

### Fixed
- The gateway turns off the OpenAI SDK's own retries, so a rate-limited model hands the request to the next one at once instead of sitting out 20 to 30 seconds of backoff first.
- Gateway, from the review of #10: thinking tags split across stream chunks no longer leak or drop the answer; each choice of `n > 1` keeps its own state, and `n`, penalties, `logprobs`, `logit_bias`, `user` and `reasoning_effort` pass through; a probe that finds a machine up no longer cuts a 429 cooldown short; a large `max_tokens` no longer marks a model too small for modest requests; a model's own defaults (`free_tier_chain(max_tokens=...)`) apply; bad JSON is a 400, not a 500; `--paid` Anthropic goes through its adapter; `--min-interval` spaces calls to the same model; a stream or answer that says nothing falls back to the next model; the refusal log is bounded.

### Added
- **OpenAI-compatible gateway**: `kognios gateway` serves `free_tier_chain()` at `/v1/chat/completions` and `/v1/models`, with tools, streaming and an optional bearer key (`--key` or `KOGNIOS_GATEWAY_KEY`). `kognios.gateway.create_app(chain)` builds the same app around any chain.
- `free_tier_chain()` takes `ollama_models` (or `OLLAMA_MODELS`) and puts those local models last as a keyless fallback, and `paid=False` to leave Anthropic out.
- The gateway streams for real: the first model that accepts streams straight through, and a fallback happens only before the first token. It retires a model on 401/402/403/404, cools it on 429, marks a model family too small for a request size on 413 (or a context-length 400), and skips local models for prompts over `--local-max-tokens`. `/health` shows what was refused.
- New free-tier providers: `CerebrasModel`, `OpenRouterModel`, and `MistralModel` now takes `api_key`. `free_tier_chain()` orders them Groq, Cerebras, Gemini, Mistral, OpenRouter, Together, xAI, Anthropic, Ollama, and every provider's model list can be set with `<PROVIDER>_MODELS`.
- `ModelChain` treats 402 (payment required) as a dead model.
- Ollama models are asked to answer without thinking (`reasoning_effort: "none"`), so a short answer is not lost to the model's thinking; `OLLAMA_THINK=1` lets them think.
- A second Ollama on another machine, such as a GPU laptop that isn't always on: `OLLAMA_REMOTE_URL` and `OLLAMA_REMOTE_MODELS` (or `kognios gateway --remote-ollama URL --remote-model M`) put `RemoteOllamaModel` first in the chain (`OLLAMA_REMOTE_FIRST=0` puts it just before the local Ollama). It connects with a two-second timeout and no retries, takes prompts up to `OLLAMA_REMOTE_MAX_TOKENS` (default 32000), and the gateway probes it every 15 seconds, skipping it while it is down. `/health` shows it as up or down.

---

## [1.7.0] - 2026-12-10

### Added
- **MCP server and Claude plugin**: `kognios-mcp` gives Claude persistent local memory (`remember`, `recall`, `forget`, `save_note`, `search_notes`, `delete_note`) in one SQLite database. The plugin lives in `plugin/`. Needs the `mcp` extra, now `mcp>=1.23,<2`.
- `SQLiteKnowledge.replace(label, text)`, `delete(label)` and `search_words(text)`. `replace` stores text literally, without reading files or fetching URLs.
- `import kognios` now loads submodules on first use, so it starts much faster.
- A failed SQLite write now rolls back instead of leaving the connection locked, processes can create the same database at once, and a short tail no longer produces a duplicate chunk.
- **Checkpoints and resume**: `Agent(checkpointer=...)` with `run(message, run_id=...)` saves the run after every step (`MemoryCheckpointStore`, or `SQLiteCheckpointStore` on the same SQLite file as memory and knowledge). Calling `run` again with the same `run_id` continues from the last saved step, returns the saved result if the run finished, and never re-runs a tool that already ran. `store.history(run_id)` returns every step.
- **Approval gate**: `Agent(require_approval={"tool_name"})` pauses a run before any listed tool executes and raises `ApprovalRequired`. `agent.resume(run_id, decisions)` approves, rejects (the model is told), or approves with edited arguments. A paused turn holds back all of its tool calls, so a resume cannot repeat a side effect.
- New `agent_checkpoints` table, created automatically by the existing SQLite migration.

- **Async parity**: `arun(message, run_id=...)` and `aresume(run_id, decisions)` have the same checkpoint, resume and approval semantics as the sync methods, and share one decision path. `astream_events(message, run_id=..., decisions=...)` streams a run as dict events (`text`, `tool_call`, `tool_result`, `approval_required`, `done`) and is checkpointed. `astream` is unchanged and still yields text.

### Fixed
- `ToolRegistry.acall` ran a sync tool twice when a timeout was set (once to test for a coroutine, once in a thread), duplicating side effects on every async tool call. It now runs the call once.

- **Resumable plans**: `plan_and_run(goal, run_id=..., decisions=...)` and `aplan_and_run` save the plan and every step, skip finished work on a rerun, continue the step that stopped, and honor `require_approval`.
- **Resumable teams**: `Team(..., checkpointer=...)` makes `run`, `pipeline` and `broadcast` (and the async versions) resumable with a `run_id`. The routing decision is saved so a resume never routes twice. New `Team.resume` and `Team.arun`/`aresume`.
- Async checkpoint writes and loads now run in a worker thread so they no longer block the event loop.

Not yet checkpointed: `stream`, and a `Team` member run without its own checkpointer.

---

## [1.6.0] - 2026-10-19

### Added
- **Composite setup action** at `.github/actions/setup`. Downstream workflows can use `lavkeshdwivedi/kogniOS/.github/actions/setup@v1` instead of hand-typing `pip install kognios`. It installs Python and a pinned kognios spec, then imports the public API consumers rely on, so a missing or broken install fails in that step.
- **`collect_keys`** is now public (`from kognios import collect_keys`). It reads `PROVIDER_KEY`, `PROVIDER_KEY_2`, ... from the environment, skips gaps and de-duplicates. Downstream code was importing the private `_collect_keys`, which stays as an alias.
- `tests/test_consumer_api.py` guards the names that downstream repos import, so an API break fails kognios CI before it reaches a scheduled job elsewhere.

---

## [1.5.1] - 2026-10-02

### Fixed
- `free_tier_chain()` no longer includes `llama-3.3-70b-versatile` or `llama-3.1-8b-instant`. Groq shut both down in August 2026, so every call that reached them returned 404 and only added latency before the next fallback.
- A chain with no models (for example `free_tier_chain()` with no API keys set) now fails with a message naming the environment variables to set, instead of `Last error: None`.

---

## [1.5.0] - 2026-10-01

### Added
- **`ModelResponse.model` / `ModelChunk.model`**: both now carry the name of the model that actually served the request. Every built-in provider (`openai.py` and everything that subclasses it: Groq, Gemini, Together, xAI, Cohere, Mistral, Ollama; plus `anthropic.py`, `bedrock.py`, `vertex.py`) sets it directly; `ModelChain.complete()`/`acomplete()`/`stream()`/`astream()` also tag it as a fallback (`resp.model or model.model or type(model).__name__`) so a third-party `BaseModel` subclass that forgets to set it still gets tagged correctly by the chain.

  This closes a real blind spot: `free_tier_chain()`'s default order (Groq → Gemini → Together → xAI → Anthropic) means the free-tier provider practically never errors or rate-limits on typical workloads, so it quietly serves the large majority of requests regardless of how good the paid model later in the chain is. There was previously no way to see this from the calling side without reading `chain.py` and reasoning about it, a downstream pipeline spent real debugging effort working out that its output-quality problem was actually Groq's free llama-3.3-70b serving almost every request, not Claude. A caller can now just check `response.model`.
- `free_tier_chain()`'s docstring now says explicitly that free-tier-first is a quality/cost tradeoff, not just a cost optimization with no downside, and points at `preferred="anthropic"` and `ModelResponse.model` as the way to check or override it.

### Changed
- **Default model IDs refreshed (checked against each provider's model docs on 2026-10-01).** Several defaults pointed at models that were retired or never existed:
  - Anthropic: `claude-sonnet-4-6` -> `claude-sonnet-5-5` (Bedrock: `anthropic.claude-sonnet-5-5`).
  - OpenAI: `gpt-4o` -> `gpt-6.1-sol`; CLI default `gpt-4o-mini` -> `gpt-6-luna`.
  - Gemini: `gemini-2.5-flash` (closed to new projects) -> `gemini-3.8-flash`; Vertex default `gemini-2.0-flash-001` (shut down) -> `gemini-3.8-flash`. `free_tier_chain()` Gemini pool is now `gemini-3.8-flash`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, with `gemini-2.5-flash` and `gemini-2.5-flash-lite` kept last so keys already running on 2.5 keep working; the shut-down 2.0 models are removed.
  - xAI: `grok-4` -> `grok-4.7`; chain pool `grok-4`/`grok-3`/`grok-3-mini` (no longer listed) -> `grok-4.7`, `grok-4.5`, `grok-4.3`.
  - Groq: CLI default `llama-4-scout` (not a Groq model ID) -> `openai/gpt-oss-120b`; chain `qwen/qwen3.6-27b` -> `qwen/qwen3.8-27b`.
  - Together: `deepseek-ai/DeepSeek-V3` (no longer serverless) -> `deepseek-ai/DeepSeek-V4.1-Flash`; chain pool drops unlisted Qwen2.5 and Llama 3.1 8B.

---

## [1.4.4] - 2026-09-09

### Fixed
- **`ModelChain`**: `complete()`/`acomplete()` returned the first response that didn't raise, without checking whether `.content` survived cleaning, a model returning blank content, or one that burned its whole budget on an unclosed `<think>` block, was accepted as a valid completion instead of falling through to the next model in the chain. A response with no content and no `tool_calls` after cleaning is now treated the same as any other per-model failure.

---

## [1.4.3] - 2026-07-20

### Fixed
- **CI**: switched publish workflow from twine to `pypa/gh-action-pypi-publish`: twine 6.2.0 incorrectly rejects METADATA 2.4 fields before upload.

---

## [1.4.2] - 2026-07-20

### Fixed
- **PyPI publish**: changed `license = {text = "MIT"}` to SPDX expression `license = "MIT"` (PEP 639): prevents hatchling emitting a `License-File` wheel metadata field that PyPI rejected as unrecognized.
- **CI format check**: reformatted `kognios/guardrails/voice.py` with ruff (one BANNED_PHRASES entry per line).

---

## [1.4.0] - 2026-07-12

### Added
- **`HybridKnowledge`**: new `kognios/knowledge/hybrid.py`: combines `SQLiteKnowledge` (FTS5/BM25)
  and `NumpyVectorKnowledge` (cosine similarity) via Reciprocal Rank Fusion (`k=60` default).
  Implements the `KnowledgeBase` ABC so it drops in everywhere `knowledge=` is accepted.
  No new hard dependencies beyond the existing `[vector]` extra.
- **`kognios ingest --backend hybrid`**: new CLI choice that builds both an FTS5 index and a
  numpy vector store from a single document in one command.
- **`ShortTermMemory.compaction_model`**: optional `BaseModel` constructor param; when the
  sliding window would drop turns, calls `compaction_model.complete()` to summarise the dropped
  portion and prepends a concise `role: system` summary turn instead of silently deleting context.
  Async variant `ShortTermMemory.acompact()` available for callers on an async event loop.
- **`LongTermMemory.remember()` / `.forget()`**: ergonomic aliases for `store()` / `delete()`
  that match the README examples and common mental models.
- **`AzureOpenAIModel`**: new `kognios/models/azure.py`: Azure OpenAI provider, subclasses
  `OpenAIModel` and initialises `openai.AzureOpenAI`. Accepts `azure_endpoint`, `api_version`,
  `deployment_name`, and optional `api_key`.
- **`VertexAIModel`**: new `kognios/models/vertex.py`: Google Vertex AI (Gemini) provider.
  Wraps the `google-cloud-aiplatform` SDK; authenticates via Application Default Credentials.
  Optional `[vertexai]` extra: `pip install 'kognios[vertexai]'`.

### Fixed
- **`LongTermMemory.semantic_recall()` fallback**: when no embeddings are stored (e.g. facts
  were added before an `embed_fn` was configured), the fallback now performs a
  `WHERE key LIKE '%<first_token>%'` search instead of returning arbitrary first-N rows.

---

## [1.3.0] - 2026-07-12

### Added
- **`Agent.max_tool_errors`**: new `max_tool_errors: int = 3` constructor param; raises
  `RuntimeError` when any single tool returns an `"Error: ..."` string that many times,
  preventing the LLM from looping forever on a broken tool. Applied to all 4 entry points
  (`run`, `arun`, `stream`, `astream`).
- **`Agent.max_context_tokens`**: new `max_context_tokens: int | None = None` constructor
  param; trims the oldest conversation turns before each LLM call using a ~4-chars/token
  heuristic so long sessions never crash on context overflow.
- **Parallel sync tool calls in `Agent.run()`**: when the LLM returns more than one tool call
  in a single turn, `run()` now executes them concurrently via `ThreadPoolExecutor` (matches
  the `asyncio.gather` behaviour already in `arun()`).
- **`Team.pipeline()` / `Team.apipeline()`**: sequential multi-agent chain where the output
  of each agent becomes the input to the next.
- **`Team.broadcast()` / `Team.abroadcast()`**: fan-out to all agents in parallel, returning
  `dict[name, result]`; sync version uses `ThreadPoolExecutor`, async uses `asyncio.gather`.

### Changed
- **`OpenAIModel.structured_complete()`**: now uses `response_format={"type": "json_object"}`
  instead of prompt injection, producing valid JSON without extra prose. `GroqModel` inherits
  this automatically (both use the OpenAI-compatible API).

---

## [1.2.0] - 2026-07-12

### Added
- **`ModelChain.astream()`**: async streaming now works with multi-model chains; previously
  raised `NotImplementedError` and broke all `agent.astream()` calls using `ModelChain`.
- **xAI / Grok in `free_tier_chain()`**: `XAI_API_KEY` is now picked up automatically;
  adds `grok-4`, `grok-3`, `grok-3-mini` to the provider pool (before Anthropic).
- **`Agent.tool_timeout`**: new `tool_timeout: float = 30.0` constructor param; all tool
  calls (sync and async) are automatically cancelled after the deadline and return an error
  string so the agent can recover rather than hanging indefinitely.
- **Key-gap scanning in `_collect_keys`**: `PROVIDER_API_KEY`, `PROVIDER_API_KEY_3`
  (without `_2`) are now both picked up; previously scanning stopped at the first missing slot.

### Fixed
- `AnthropicModel` default model corrected: `claude-sonnet-5` (non-existent) → `claude-sonnet-4-6`.
- `XAIModel` now accepts an explicit `api_key=` argument (needed by `free_tier_chain`).
- `_GROQ_MODELS` purged of retired models (`meta-llama/llama-4-scout-17b-16e-instruct` and
  `qwen/qwen3-32b`, both retired July 17 2026). `GroqModel` default updated to
  `openai/gpt-oss-120b`.

### Changed
- `ModelChain.stream()` now respects `overall_timeout` and skips models whose cooldown would
  exceed the remaining deadline (matches the robustness already in `complete()`).
- `free_tier_chain()` default provider order: Groq → Gemini → Together → **xAI** → Anthropic.

---

## [1.1.4] - 2026-07-08

### Fixed
- README badge and inline links now use absolute GitHub URLs so they resolve correctly on PyPI (LICENSE, CONTRIBUTING.md, ROADMAP.md).

---

## [1.1.3] - 2026-07-08

### Changed
- Default models updated: Anthropic `claude-sonnet-5`, Bedrock `anthropic.claude-sonnet-5`.

---

## [1.1.2] - 2026-07-08

### Added
- **xAI provider** (`XAIModel`) via the OpenAI-compatible `https://api.x.ai/v1` endpoint; set `XAI_API_KEY`.

### Fixed
- Provider models (Mistral, Cohere, Groq, Gemini) no longer require `OPENAI_API_KEY` when their own key is absent; each now falls back to a provider-named placeholder so the client initialises cleanly.
- `numpy`, `fastapi`, and `uvicorn` added to dev extras so CI runs the full test suite without optional extras installed separately.

### Changed
- Default models updated: Groq `llama-4-scout`, Gemini `gemini-2.5-flash`, Cohere `command-a-plus-05-2026`, xAI `grok-4`, Bedrock `anthropic.claude-3-7-sonnet-20250219-v1:0`, Ollama `llama3.3`.

---

## [1.1.1] - 2026-07-07

### Changed
- Updated README: correct test count (154), refreshed Contributing section.

---

## [1.1.0] - 2026-07-07

### Added
- **`kognios serve` streaming**: `POST /stream` SSE endpoint; each token delivered as `data: {"text": "..."}`, terminated with `data: [DONE]`.
- **`kognios serve` session management**: `POST /session` creates a named session backed by `ShortTermMemory`; `POST /session/{id}/run` and `POST /session/{id}/stream` are stateful across turns; `DELETE /session/{id}` cleans up.
- **`kognios serve --kb <db>`**: attach a `SQLiteKnowledge` knowledge base (created by `kognios ingest`) to the served agent; all endpoints (stateless and session) use it for RAG.
- **`kognios serve` health endpoint**: `GET /health` returns `{"status": "ok", "provider": ..., "model": ...}`.
- **All 8 providers in `kognios serve`**: mistral, cohere, and bedrock now available via `--provider`.
- **`kognios eval <dataset.json>`**: CLI command to run a JSON eval dataset against any provider/model; supports `--scorer contains|exact_match|regex_match` and `--threshold`.
- **`kognios ingest <file>`**: CLI command to ingest documents (plain text, PDF, HTML, CSV, JSON, DOCX, URL) into a persistent SQLite knowledge base (`--backend fts|vector`). Reports chunk count on completion.
- **Smart fact injection**: `Agent._build_system` calls `LongTermMemory.semantic_recall(query, top_k=5)` instead of `all_facts()` when `embed_fn` is set, so only query-relevant facts enter the system prompt.
- **`LongTermMemory` safe as agent memory**: `Agent.run` and `arun` now guard `memory.append` with `hasattr`, so `LongTermMemory` can be passed as the `memory` argument without raising `AttributeError`.
- **`KnowledgeBase.load()` returns chunk count**: `SQLiteKnowledge.load()` and `NumpyVectorKnowledge.load()` now return `int` (number of chunks stored).

---

## [Unreleased - pre-1.1 additions]

### Added
- **Prometheus Tracer sink**: `prometheus_sink()` factory in `kognios/tracing.py`.
  Records span duration as `kognios_span_duration_seconds` (Histogram) and errors as
  `kognios_span_errors_total` (Counter), both labelled by `span.name`.
  Requires `prometheus-client>=0.17`; install via `pip install 'kognios[prometheus]'`.
  New `prometheus` optional extra added to `pyproject.toml`; also included in `[all]`.
- **Redis memory plugin example**: `examples/redis_memory_plugin/` with a
  `RedisLongTermMemory` class duck-typing the `LongTermMemory` interface
  (`remember`, `recall`, `facts`), Redis hash storage, optional TTL, lazy import,
  entry-point registration under `kognios.memory`, and 15 unit tests requiring no
  real Redis server.
- **PyPI build readiness**: `python -m build` produces `dist/kognios-1.0.0.whl`
  and `dist/kognios-1.0.0.tar.gz`; both pass `python -m twine check dist/*`.
  Ready to upload with `python -m twine upload dist/*`.

### Changed
- Default `pytest` run now excludes integration tests automatically via
  `addopts = "-m 'not integration'"` in `pyproject.toml`. Run integration
  tests explicitly with `pytest -m integration`.

---

## [1.0.0] - 2026-07-06

### Added
- **Plugin system**: third-party providers/tools/memory discoverable via Python entry points (`kognios.providers`, `kognios.tools`, `kognios.memory`)
- **`__version__`** attribute (importlib.metadata)
- **Stable public API** with semantic versioning guarantees from this release onward

### v1.0 features (all shipped in this release)
- `AgentEvaluator`: run test datasets through an agent; scorers: `exact_match`, `contains`, `regex_match`, `llm_judge`
- Guardrails: `block_keywords`, `max_length`, `pii_scrubber`, `profanity_filter`; `input_guardrails`/`output_guardrails` on `Agent`
- `Tracer`: span-based observability for LLM calls and tool executions; sink callbacks and OpenTelemetry stub

---

## [0.3.0] - 2026-07-06

### Added
- **Providers**: Ollama (local), Mistral, Cohere Command R+, AWS Bedrock
- **Parallel tool execution**: `asyncio.gather` across tool calls in `arun`/`astream`
- **Token counting**: `agent.last_usage` dict accumulated across the full run
- **Persistent sessions**: `ShortTermMemory.save(path)` / `.load(path)`
- **`NumpyVectorKnowledge`**: cosine similarity semantic search with pluggable `embed_fn`
- **`LongTermMemory.semantic_recall(query)`**: semantic search over stored facts
- **Knowledge loaders**: HTML, CSV, JSON, DOCX, GitHub repo crawler
- **Multi-step planning**: `Agent.plan_and_run()` / `aplan_and_run()`
- **Agent-to-agent messaging**: `Agent.send()` / `asend()`
- **`code_interpreter` builtin**: subprocess-isolated exec with timeout
- **`browse` builtin**: Playwright (headless Chromium) with urllib fallback
- **MCP client**: `MCPClient` connects agents to any MCP server via stdio or SSE
- **`kognios serve`**: FastAPI `POST /run` endpoint
- 115 tests (up from 38)

---

## [0.2.0] - 2026-06-01 (initial public release)

### Added
- `Agent` with ReAct loop, `@tool` decorator, JSON schema auto-gen
- `ShortTermMemory` (sliding-window RAM buffer)
- `LongTermMemory` (SQLite key/value, auto-injected into system prompt)
- `SQLiteKnowledge`: FTS5 BM25 full-text search
- `Team` routing: router LLM picks named sub-agent
- Streaming (`agent.stream()`) and async (`agent.arun()`, `agent.astream()`)
- Structured output via Pydantic models
- Providers: Anthropic, OpenAI, Groq, Gemini
- Built-in tools: `calculator`, `python_eval`, `read_file`, `write_file`, `http_get`, `web_search`
- CLI: `kognios chat`, `kognios ask`
- PDF ingestion (`kognios[pdf]`)
- 38 unit tests
