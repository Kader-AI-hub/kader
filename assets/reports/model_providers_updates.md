# Agentic Coding Models — Providers, Pricing & Reasoning-Effort Matrix

**Scope:** models for agentic coding only (terminal agents, Claude Code / Codex CLI / OpenCode / Cline-style harnesses, multi-step tool use, SWE-bench-class work). Non-agentic models (chat-only flagships, vision-only, completion-only models like Codestral, edge/ministral, audio models) are excluded even where the provider sells them.

**All prices are list price, USD per 1M tokens (in / out), as of the last-verified date shown.** Thinking/reasoning tokens are billed as output tokens on every provider below unless noted — the effort dial changes quality/latency, rarely the rate card. **"Always-on thinking"** = the model reasons on every call and the mode cannot be disabled; budget for it in your per-step cost math because agents resend context every step.

> ⚠️ **Read the caveats column before budgeting.** The real bill on every provider here is decided by (a) cache-hit rate on the resent agent context, (b) how many reasoning tokens the model burns per step at your chosen effort, (c) whether thinking is disableable, (d) gateway fees (OpenRouter/OpenCode) or promo windows (OpenCode's 60%/50%-off rows), (e) long-context tiers (>200–272K input triggers 1.5–2× rates on OpenAI & Gemini).

---

## 1. OpenAI

*Verified Dec 12, 2026 · source: OpenAI pricing page + platform docs (openai.com, developers.openai.com) + the `gpt-6.3-astra` model reference. Codex-Max retired Jul 23, 2026; **GPT-5, GPT-5.1 AND the GPT-5.6 family all shut down Dec 11, 2026** — do not build on them.*

### API (Responses API; `reasoning.effort` parameter)

*The GPT-6.2 family is marked superseded in the role column — GPT-6.3 Astra replaces it at identical pricing. The only live Codex reason to stay on 6.2 Astra is Ultrafast mode (3× rate, ends Feb 28, 2027).*

| Model (API ID) | Context | In /M | Cached in /M | Cache write | Out /M | Long-context tier | Agentic role |
|---|---|---|---|---|---|---|---|
| **GPT-6.3 Astra** (`gpt-6.3-astra`) — NEW FLAGSHIP (Dec 11, 2026) | 1.05M | **$8.00** | $0.40 | $10.00 (30-min) / $20.00 (12-h) | **$40.00** | >272K in: $16/$0.80/$60 · cache w $20/$40 | Hardest agentic passes; **persistent mode (Codex + Responses API): up to 24h autonomous runs per request**; native audio-in (20 tok/sec ≈ $0.58/hr of audio) + video via `video_read` tool; 25% faster serving than 6.2; **no Ultrafast mode** (6.2 keeps it at 3× until Feb 28, 2027) |
| **GPT-6.2 Astra** (`gpt-6.2-astra`) — superseded by 6.3 at same price | 1.05M | $8.00 | $0.40 | 1.25× | $40.00 | >272K: $16/$60 | Previous flagship; 62.1% TB 4.1 (Codex, max); still needed for Ultrafast |
| **GPT-6.2 Sol / GPT-6.1 Sol** (`gpt-6.2-sol` / `gpt-6.1-sol`) — the value agent tier | 1.05M | $2.00 | $0.10 | 1.25× | $10.00 | >272K: $4/$15 | Codex default-class workhorse; 6.1 Sol 60.9% TB 4.0 (max), ~AA Coding Agent Index parity with Astra |
| GPT-6 Sol (`gpt-6-sol`) | 1.05M | $2.00 | $0.20 | 1.25× | $10.00 | >272K: $4/$15 | Legacy tier |
| **GPT-6.1 Terra** (`gpt-6.1-terra`) | 1.05M | $1.00 | $0.05 | 1.25× | $5.00 | — | Balanced cheap tier |
| GPT-6 Luna / GPT-6.3-class Luna (`gpt-6-luna`) | 1.05M | $0.10 | $0.01 | 1.25× | $0.50 | — | High-volume agent steps, routing |
| GPT-5.3-Codex (`gpt-5.3-codex`) — Codex code-review model | 400K | $1.75 | $0.175 | — | $14.00 | Fast mode 2×: $3.50/$28 | Code review tooling; legacy |
| GPT-5.6 family (`gpt-5.6-sol/terra/luna`) — shut down Dec 11, 2026 | 1.05M | ~~$5 / $2 / $0.20~~ | — | 1.25× | ~~$30 / $12 / $1.20~~ | >272K 2×/1.5× | **RETIRED Dec 11, 2026** — migrate to GPT-6.x |

### Reasoning effort (the agent knob)

- **Parameter:** `reasoning.effort` in the Responses API. **Values: `none` / `low` / `medium` / `high` / `xhigh` / `max`** (GPT-5.6 added `max`; `ultra` is a ChatGPT-Work/Codex UI mode, not an API effort value — API equivalent is the multi-agent beta).
- **GPT-6.3 Astra adds "persistent mode" beyond the effort ladder** — Codex + Responses API only; a single request can run autonomously up to **24 hours** (OpenAI's open math-research set: 67.3% at max → **78.5%** with persistent). **Omit the effort parameter when a request uses persistent reasoning** (per OpenAI docs). This is the biggest agent-runtime change since compaction.
- **Default: `medium`** on GPT-5.6 and GPT-6.x (GPT-5.1 defaulted to `none` — a breaking change reversed in 5.6). Thinking tokens bill at the output rate; effort sets how many are burned per step. OpenAI says models reason adaptively across efforts (fewer tokens on simple tasks).
- **Agent guidance:** `low`–`medium` for tool-loop steps; `high`–`xhigh` for architecture/review; `max` for the hardest single passes (on GPT-6.2 Astra, AA data showed `xhigh` ≈ `max` quality at 60% of the per-task cost — sweep before defaulting to max). Community bug report: GPT-5.6 `usage.output_tokens` can over-report reasoning (re-summed per reasoning item) — watch your bills.

### Caching economics (agents: this is the lever)

- Cache **reads** = 90–95% off input (e.g. $0.20 vs $2.00 on Terra; $0.40 vs $8.00 on Astra). **Cache writes** bill at **1.25× input** on GPT-5.6/6 generations ($2.50/M on GPT-6 Sol); **GPT-6.3 Astra adds a two-retention cache-write schedule: $10.00/M (30-min) or $20.00/M (12-h)** ($20/$40 above 272K). Guaranteed 30-min minimum cache life; explicit cache breakpoints supported.
- Batch API = 50% off everything (not useful for interactive agents; fine for bulk review). Fast mode = 2× Standard (Business workspaces get Fast billed at Standard through Dec 31, 2026).

### Subscription surface (Codex)

- ChatGPT Plus $20/mo, Pro $100/$200/$500, Business $25+/seat. Usage = token-credit pools on a rolling 5h window + weekly cap; credit rates differ per model (e.g. GPT-6.2 Sol 50 credits/M in, 250/M out). **A credit's dollar price is not published** — check checkout. API keys bypass the pools at API rates.

---

## 2. Anthropic (Claude)

*Verified Dec 8, 2026 · source: Anthropic pricing page + platform.claude.com docs. Opus 4.x/4.5 deprecated on Anthropic-operated platforms; Sonnet 4.5 retired — excluded from the go-forward list.*

### API (Messages API)

| Model | Context | In /M | Cache read /M | Cache write (5m / 1h) | Out /M | Batch (50%) | Agentic role |
|---|---|---|---|---|---|---|---|
| **Claude Fable 5.2** — frontier reasoning agent | 200K | $8.00 | $0.20 | $10.00 / $16.00 | $40.00 | $4/$20 | Hardest agentic passes; safeguards-tier |
| **Claude Opus 5.5** — flagship coding agent | 1M (launch-era claims up to 1M) | $4.00 | $0.20 | $5.00 / $8.00 | $20.00 | $2/$10 | Claude Code default-class agent; Terminal-Bench leader |
| **Claude Sonnet 5.5** — production workhorse | 1M | $2.00 | $0.10 | $2.50 / $4.00 | $10.00 | $1/$5 | Best price/quality for daily agent loops |
| **Claude Haiku 5.5** | ≤100K prompt: $0.10 / $0.50 · >100K prompt: $0.50 / $2.50 | see left | $0.01 / $0.05 | 1.25× / 2× | $0.50 / $2.50 | $0.05/$0.25 | Sub-agent fan-out, classification, cheap steps |
| Claude Sonnet 5 / Haiku 4.5 (still callable) | 200K | $2 / $1 | 0.1× input | 1.25× / 2× | $10 / $5 | 50% | Legacy |
| Claude Opus 5 (`claude-opus-5`) | 1M | $5.00 | $0.50 | — | $25.00 | $2.50/$12.50 | Legacy flagship |

### Thinking & effort (the agent knob)

- **Adaptive thinking** is the current control: `thinking: {type: "adaptive"}` + **`output_config.effort`** with levels **`low` / `medium` / `high` (default) / `max` / `xhigh`** (per-model ladder; docs say "low to max", Sonnet 5.5 defaults `high`, Opus 5.5 defaults `medium`). Always on — cannot be disabled; `thinking: {type:"disabled"}` returns 400 on adaptive models.
- **Legacy path (Opus 4.5-era):** `thinking: {type:"enabled", budget_tokens: N}` (1,024 min; Opus 4.5 also takes `effort` alongside the budget). Older harnesses sending only `effort` to Opus 4.5 get a silent no-op — known bug class (KiloCode #12546).
- Migration rule: remove `budget_tokens`, set `thinking:{type:"adaptive"}`, control depth via `output_config.effort`. Thinking tokens bill as output; effort mainly scales thinking volume + tool-call patience.

### Caching economics

- Cache reads 5–10% of input on current models (Sonnet 5.5 $0.10 = 5%). Cache writes 1.25× (5-min) / 2× (1-h). Agents with stable system prompts + tool defs amortize almost all input cost.
- US-only inference on Claude 4.6+ = +10%.

### Subscription surface (Claude Code)

- Pro $20/mo (bundles Claude Code), Max $100/$200 (5×/20× + $100/$200 API credit), Premium seats. Quota = 5h rolling + weekly, per-model multipliers.

---

## 3. Google (Gemini)

*Verified Dec 8, 2026 · source: ai.google.dev pricing + tokencost/apidog tracking. Gemini 3.5 Pro estimates ($12–15/$36–45) are UNVERIFIED previews — excluded from the table.*

### API (Gemini API / Vertex; `thinking_level` parameter)

> ⚠️ **Gemini 4 family (Oct–Nov 2026) is now Google's agentic-coding flagship line — see §3a below.** The 3.x table below is kept for the models still actively sold, but for new agentic workloads start with Gemini 4 Neon/Hydrogen/Carbon, not 3.1 Pro. (Google fast-tracked the Gemini 4 sparse-MoE family to replace 3.1 Pro; Argon → deprecated, calls auto-route to Carbon from Dec 15, 2026.)

| Model | Context | In /M (<200K / >200K) | Out /M (<200K / >200K) | Cached in /M | Thinking default | Agentic role |
|---|---|---|---|---|---|---|
| **Gemini 3.1 Pro** (`gemini-3.1-pro-preview`) — superseded by Gemini 4 | 1M (2M+ claimed on Vertex) | $2.00 / $4.00 | $12.00 / $18.00 | $0.20 | high | Long-context repo agents, deep reasoning |
| **Gemini 3 Deep Think** (mode of 3.1 Pro) | 1M | same token rates as Pro | same | $0.20 | n/a (inference-time compute scaling) | Superhuman single-pass reasoning (ARC-AGI-2 84.6%, IMO gold); premium cost per task from extended inference, not per-token |
| **Gemini 3.5 Flash** (`gemini-3.5-flash`) | 1M | $1.50 | $9.00 | $0.15 | medium (retuned low for coding/agents) | **Google's agentic sweet spot** — beats 3.1 Pro on agentic evals at ¼ price |
| **Gemini 3.8 Flash** | 1M | intro (to Dec 31, 2026): $0.75 / $3.75; standard (Jan 1, 2027): $1.50 / $7.50 | see left | $0.075 intro / $0.15 std | high | Beats 3.1 Pro on Toolathlon/MCP Atlas tool-use evals |
| Gemini 3 Flash (stable) | 1M | $0.50 | $3.00 | $0.05 | high | Budget agentic loops |
| Gemini 3.1 Flash-Lite | 1M | $0.25 | $1.50 | $0.03 | high | Routing/filler steps |

### Thinking & effort (the agent knob)

- **Parameter: `thinking_level`** — string enum `minimal` / `low` / `medium` / `high` (the integer `thinking_budget` is gone on 3.5+; `minimal` errors on some 3.8 models). Default is model-dependent: 3 Flash ships **`high` by default**, 3.5 Flash **`medium`** with `low` specifically retuned for coding-agent traffic.
- **Thinking tokens bill at the output rate** and are reported separately (`usageMetadata.thoughtsTokenCount`) but not priced differently. A short answer at `high` can cost more than a long answer at `low`.
- Deep Think = separate reasoning mode on the Pro tier (same token rates, more compute per task).

### Caching economics

- Context caching $0.05–$0.20/M read + storage (~$0.50–1.00 per MTok-hour; 3.8 intro halves these). Batch = 50%. **Google Search grounding is metered separately**: 5,000 free req/mo shared across Gemini 3.x, then $14/1k calls — relevant if your agent grounds search.

### Subscription surface

- Gemini app / AI Studio free tier (rate-limited). No coding-agent subscription comparable to Claude Code; agent harnesses use the API. (Third-party AI coding plans list Gemini models but Google itself sells tokens.)

### 3a. Gemini 4 family — the current agentic frontier (ADDED Dec 10)

*The Gemini 4 generation shipped inside seven weeks (Oct–Nov 2026) and **replaces the 3.x line as Google's agentic-coding family**. Argon, the first, is already deprecated. Verified Dec 10, 2026 · sources: Google Cloud Vertex thinking docs, Gemini API pricing, The Register/TNW coverage, benchlm/themodelgap.*

| Model (API ID) | GA | Context | In /M | Cached in /M | Out /M (incl. thinking) | `thinking_level` values (default) | Batch/Flex (in/out) | Priority (in/out) | Free tier |
|---|---|---|---|---|---|---|---|---|---|
| **Gemini 4 Carbon** (`gemini-4-carbon`) — "most capable reasoning model"; cyber + long-horizon flagship | Nov 10, 2026 (intro $2/$10 ended **Nov 30**) | 1M unified | **$4.00** | $0.20 | **$20.00** | LOW/MEDIUM/HIGH (**MEDIUM**) | $2/$10 | $7.20/$36 | No |
| **Gemini 4 Neon** (`gemini-4-neon`) — "complex coding" middle tier; **default model in Antigravity** | Nov 18, 2026 | 1M unified | **$3.00** | $0.15 | **$15.00** | LOW/MEDIUM/HIGH/**XHIGH** (**HIGH**) | $1.50/$7.50 | $5.40/$27 | No |
| **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) — "everyday coding", high-speed sub-agent tier | Nov 12, 2026 | 1M unified | **$1.50** | $0.075 | **$7.50** | LOW/MEDIUM/HIGH/**XHIGH** (**HIGH**) | $0.75/$3.75 | $2.70/$13.50 | **Yes** (rate-limited, data used to improve Google products) |
| Gemini 4 Argon (`gemini-4-argon`) — deprecated frontier | Oct 13, 2026 | 1M | ~~$4/$20~~ | $0.20 | ~~$20~~ | LOW/MEDIUM/HIGH (MEDIUM) | =Carbon | =Carbon | No |

**Timeline note (so old quotes don't mislead):** Carbon launched at $2/$10 intro through Nov 30, 2026, then **doubled to $4/$20 on Dec 1**. Argon deprecated Dec 1; **API calls to Argon auto-route to Carbon from Dec 15, 2026**. Any comparison table still showing Carbon at $2/$10 is stale. Neon ($3/$15) has been the *cheaper* Carbon-class option since Dec 1 (−25%).

**Agentic-coding evidence (Google's own model cards + AA runs, all cheating-adjusted):**
- **Neon: #1 on the Artificial Analysis Coding Agent Index (58.6)**, 65.2% Terminal-Bench 4.1 (vs Opus 5.5's 65.8% — statistically a tie), CursorBench 4.1 65.4%, FrontierCode 2.0 46.2%. Google claims 32% lower cost-per-task than Carbon at default thinking.
- **Carbon: 65.2% TB 4.0**, #1 AA Intelligence Index v5.0 at launch, SEC-bench Pro 88.2% — the deep-reasoning flagship.
- **Hydrogen: 57.0% TB 4.1**, SWE-sweep 13.5% (vs Sonnet 5.5's 3.1% on Google's harness — harness-sensitive, treat with caution), Agents' Last Exam 71.6%. The sub-agent fan-out workhorse at half Neon's price.
- Caveat: most published Neon rows ran on **Google's own Antigravity-CLI harness at xhigh** — independent harnesses show a bigger gap to Opus 5.5. Run your own eval at `medium`/`high` before committing traffic.

**Thinking & effort mechanics (agent-critical):**
- **Thinking cannot be disabled** on Gemini 4 — output prices *include* thinking tokens. The only control is `thinking_level`. Carbon/Argon ladder tops at HIGH (default MEDIUM); Neon and Hydrogen add XHIGH (default HIGH).
- Default shifts matter when switching models: Argon defaulted `medium` at $4/$20; Neon defaults `high` at $3/$15 — moving an Argon workload to Neon unchanged gets a 25% cheaper rate card **and deeper default reasoning**. Set `thinking_level` explicitly on every request; `xhigh` "increases latency and token use" per Google's own guide.
- No thinking budget parameter on Gemini 4 (`thinking_budget` is the 2.5-and-earlier API); thought signatures preserve reasoning across multi-turn agent steps on Vertex.

**Caching (the agent lever, with a wrinkle):**
- **Implicit caching only** on all four models — 95% off on hits (Carbon $0.20, Neon $0.15, Hydrogen $0.075), applied automatically to prompts ≥4,096 tokens. **Explicit cache creation is not supported** — you can't pin a cache; keep prompt prefixes byte-stable and let it hit. No storage fee (that's the 3.x Flash family's model, not Gemini 4's).
- Batch and Flex = 50% off Standard on every Gemini 4 model (24h window vs best-effort). Priority = 1.8× Standard for guaranteed throughput.
- Grounding with Google Search stays metered separately: 5,000 free req/mo shared across Gemini 3+, then $14/1k.

**Positioning vs the rest of this report:** Gemini 4 Carbon/Neon now compete directly with Claude Opus 5.5 ($4/$20, same price as Carbon) and GPT-6.3 Astra ($8/$40) on the agentic flagship tier — Neon at $3/$15 with xhigh effort is the price/quality contender; **Hydrogen at $1.50/$7.50 with a free tier is the cheapest 1M-context agentic model on any frontier lab's first-party API** and the natural sub-agent tier. No long-context surcharge anywhere in the Gemini 4 family (unlike OpenAI's >272K tier or Gemini 3 Pro's >200K tier).

---

## 4. Mistral (La Plateforme)

*Verified Dec 8, 2026 · source: Mistral pricing + benchlm/writepapers trackers. Codestral deprecated Nov 30, 2026 (retires Dec 31, no replacement named). Medium 3.5 + Large 3 deprecated Oct 31, 2026 (retire Apr 30, 2027) in favor of Large 4 — Large 3 still listed, flagged transitional.*

### API

| Model | Context | In /M | Cached in /M | Out /M | Thinking? | Agentic role |
|---|---|---|---|---|---|---|
| **Mistral Large 4** (`mistral-large-4`, public preview) | 1M | $1.36 list ($0.68 promo seen) | $0.07 | $4.18 list ($2.09 promo) | configurable reasoning effort (Small-4-style toggle class) | Flagship agent model; native vision; function calling, agents with built-in tools |
| **Mistral Medium 3.5** | 262K | $1.50 | — | $7.50 | merged reasoning+coding (replaced Devstral 2 + Magistral) | Hardest-work tier (SWE-bench V 77.6% self-reported) |
| **Mistral Large 3** (transitional) | 262K | $0.50 | $0.05 | $1.50 | via "reasoning" variant pipeline; dedicated reasoning variant never shipped | Value workhorse while it lives |
| **Mistral Small 4** | 256K | $0.15 | — | $0.60 | **`reasoning_effort`: none → high, per request** | Budget agentic coding; unified instruct+reason+code model (Apache 2.0) |

### Thinking & effort

- Mistral's knob is **`reasoning_effort`** (`none` / low tiers / `high`) — pioneered on **Small 4** (one model, three modes: fast chat ↔ deep reasoning). Large 4 carries configurable reasoning into the flagship tier. No token-budget style parameter; no always-on model in the current agentic set.
- Agentic coding lineage: Devstral 2 was folded into Medium 3.5 (Apr 2026) then superseded by Large 4. Devstral Small remains open-weight (Apache 2.0) for self-hosting — no longer on the API.

### Caching economics

- Cached input cuts input up to **90%** ($0.07 on Large 4's $1.36 = 5%). Batch = 50%. **Agents API** exists with built-in tools (web search, code interpreter) — metered separately from tokens.

---

## 5. Ollama (Ollama Cloud)

*Verified Dec 8, 2026 · source: ollama.com/pricing. Local Ollama remains free forever — this table is the cloud route (per-token, credit-metered). 18-model catalog; agentic-relevant subset below. **Off-peak = half price**, outside 12:00–18:00 UTC weekdays and all weekend.*

### Plans

| Plan | Price | Credits/mo | Concurrency |
|---|---|---|---|
| Pay as you go | $0 sub (buy credits) | — | 3 |
| Pro | $20/mo ($200/yr) | **$60** | 3 |
| Max | $100/mo | **$300** | 10 |
| Team | $500/mo | $1,000 shared | 10 |

**Every paid plan buys 3× its price in credits** (2× on Team). Credits pay tokens at the model's rate; no service fee. Credits don't roll over.

### Agentic-relevant cloud models (per 1M tokens, standard / off-peak)

| Model | Context | In | Cached in | Out | Thinking | Agentic role |
|---|---|---|---|---|---|---|
| **kimi-k3.1-pro** | 1M | $2.00 | $0.20 | $10.00 | always-on, `reasoning_effort: max` only | Frontier agentic coding via Ollama |
| **glm-5.3** | 1M | $1.40 | $0.26 | $4.40 | always-on, effort low/high/max | Z.ai flagship, same rate as direct |
| **deepseek-v4-pro** | 1M | $1.32 / $0.66 | $0.044 | $3.96 / $1.98 | thinking | Deep reasoning agent |
| **deepseek-v4.1-flash** | 1M | $0.30 / $0.15 | $0.006 | $1.20 / $0.60 | dual mode | High-volume agent loops (cheapest credible) |
| **kimi-k2.7-code** | 256K | $0.95 | $0.19 | $4.00 | always-on | Coding specialist |
| **glm-5.4** | 1M | $1.40 | $0.26 | $4.40 | n/a (plan-gated on Z.ai) | Newest GLM, same rate |
| **mistral-large-4** | 1M | $0.70 / $0.68 | $0.07 | $2.10 / $2.09 | configurable | (promo-priced row) |
| **qwen3.5:397b** | 262K | $0.60 | **$0.60 (no discount)** | $3.60 | — | ⚠ cache reads at full price — expensive for agents |
| **minimax-m3** | 512K | $0.60 | $0.12 | $2.40 | — | 1M-ctx coding MoE (59% SWE-Pro) |
| **gpt-oss:120b** | 128K | $0.15 | $0.014 | $0.60 | configurable | Cheap tool-loop steps |
| nemotron-3-ultra / super | 262K | $0.10 / $0.015 | $0.10 / $0.015 | $3.00 / $0.60 | — | Budget tier |

### Agent-relevant caveats

- **Cached-input column is the trap**: qwen3.5 bills cached reads at full $0.60 (0% discount) while deepseek-v4.1-flash reads at $0.006 (~3% of input). For agent loops (95% cache-hit typical), effective cost order inverts vs headline price.
- Off-peak halves everything — schedule batch agent runs accordingly.
- OpenAI-compatible API; same balance spans all vendors' models; no training on prompts.

---

## 6. OpenAI-compatible providers (all OpenAI-protocol endpoints unless noted)

### 6.1 Moonshot AI (Kimi) — `api.moonshot.ai` (Intl) / platform.moonshot.cn (CN, ¥)

*Verified Dec 8, 2026.*

| Model | Context | In (cache miss) /M | Cached in /M | Out /M | Thinking | Agentic role |
|---|---|---|---|---|---|---|
| **Kimi K3.1 Pro** (`kimi-k3.1-pro`) — current flagship | 1M | $2.00 | $0.20 | $10.00 | **always-on; `reasoning_effort` accepts only `max` today** (more "coming soon") | Best agentic coding on Kimi; reasoning-effort control + vision + tool calling; Highspeed variant 2–3× speed at 2× price ($4/$20) |
| Kimi K3 (`kimi-k3`) — previous flagship | 1M | $3.00 | $0.30 | $15.00 | always-on, effort=max only | Superseded; 2.8T open-weight |
| **Kimi K2.7 Code** (`kimi-k2.7-code`) | 256K | $0.95 | $0.19 | $4.00 | always-on (thinking + sampling params not disableable) | Coding specialist, ~30% more token-efficient than K2.6; **K2 series closed to new users Oct 31, 2026, retiring end of Dec 2026** |
| Kimi K2.7 Code HighSpeed | 256K | $1.90 | $0.38 | $8.00 | always-on | Latency tier |
| Kimi K2.6 | 256K | $0.95 | $0.16 | $4.00 | switchable | General agentic |

- **Cache writes on K3/K3.1**: separate line — 5-min write at input rate, 1-h write at 2× input. Batch = 60% of list (K2 models; K3 not batch-listed).
- **The budget trap**: K3/K3.1 always reason and bill reasoning as output. At effort=max every trivial step pays full output price. Kimi Code (subscription, below) exists partly to escape this.
- **Subscription: Kimi Code** — Plus **$19**/mo (Kimi Code CLI/VS Code/desktop + API key for Claude Code/OpenCode/Codex/Hermes; K3.1 Pro, K3, K2.8 Preview; no 1M context on Plus; quota unpublished; rolling 5h + monthly pool), Pro $39, Max $99, Ultra $199. Extra Usage = prepaid balance at ~API rates.

### 6.2 Z.ai (Zhipu GLM) — `api.z.ai`

*Verified Dec 8, 2026 (catalog read Nov 20–30).*

| Model | Context | In /M | Cached in /M | Out /M | Thinking | Agentic role |
|---|---|---|---|---|---|---|
| **GLM-5.3** (`glm-5.3`) — flagship | 1M | $1.40 | $0.26 | $4.40 | **always-on: `thinking.type` only accepts `enabled`; `disabled` errors. `reasoning_effort`: low / high / max — Z.ai recommends `max` for coding** | Claude-Code-compatible agentic coding (via devpack); function calling, MCP, structured output; text-only (vision is separate GLM-5V line) |
| GLM-5.2 / GLM-5.1 | 1M / 200K | $1.40 | $0.26 | $4.40 | `disabled` still accepted on 5.2 | Same rates as 5.3 |
| **GLM-5.3-Flash** | 1M | $0.15 | $0.03 | $0.50 | always-on, effort low/high/max; ~3× quota on Coding Plan | High-volume agent loops |
| **GLM-5.3-FlashX** | 1M | $0.37 | — | $1.25 | — | Mid tier |
| GLM-4.7 / GLM-4.6 | 200K | $0.60 | $0.11 | $2.20 | switchable | Legacy workhorse |
| GLM-4.5-Air | 131K | $0.20 | $0.03 | $1.10 | switchable | Cheapest paid |
| GLM-4.7-Flash / GLM-4.5-Flash | — | **Free** | Free | **Free** | — | Prototyping only |
| **GLM-5.4** — newest | 1M | **no API price published** (Coding Plan + ZCode only; resellers ~$0.56/$1.76 unofficial) | — | — | `thinking.type` only `enabled` | Current Coding Plan headline model; open weights "held back, no date" |

- **Cache storage** currently limited-time free.
- **GLM Coding Plan** (the thing people actually buy): Lite **$18**/mo (2,000 credits/5h, 10,000/wk) · Pro $80 (12,000/5h, 60,000/wk) · Max $168 (28,000/5h, 140,000/wk) — third-party-reported for Pro/Max, Z.ai's docs publish only the Lite price. Credits: output 24/10k tokens, cached input 1.7/10k; quota ≈15–30× the fee at API prices; models = GLM-5.4/5.3/5.3-Flash only; works with Claude Code, Codex, OpenCode, Cline, Roo, Kilo, Crush, Goose (20+ tools); annual ≈30% off. **Since Oct 16, 2026, Coding Plan keys and API keys are separate** — a plan key never draws from your account balance.

### 6.3 OpenRouter — `openrouter.ai/api/v1`

*Verified Dec 8, 2026 (fees re-verified Dec 7).*

**Economics model:** per-token prices = **provider list price, zero markup**. OpenRouter earns on: **credit purchases 5.5% by card ($0.80 min) / 5% crypto / 8% Business**; **BYOK free to $25k/mo list-price usage, then 5%** (announced to become a flat subscription; Enterprise custom, free to $200k/mo).

- **Catalog:** 416+ priced models across 80+ providers — this is the one-stop shop for comparing the same agentic model across hosts. Same model, different hosts, different prices (e.g. Claude Opus 4.5 $5.00/$25.00 standard routing, $5.50/$27.50 on some endpoints; GLM-5.3 from $0.07 FP4-quant on Wafer to $1.40/$4.40 full-precision).
- **Agentic model pointers (OpenRouter IDs):** `anthropic/claude-opus-4.5` $5/$25 · `openai/gpt-6.2-sol` $2/$10 · `openai/gpt-6.3-astra` $8/$40 · `google/gemini-4-neon` $3/$15 · `z-ai/glm-5.3` $0.07–$1.40/$1.40–$4.40 · `moonshotai/kimi-k2.7-code` $0.95/$4 · `moonshotai/kimi-k3.1-pro` $2/$10 · `z-ai/glm-5.3-flash` $0.15/$0.50. *(Legacy pointers `openai/gpt-5.1-codex` $1.25/$10 and `openai/gpt-5.4-mini` $0.75/$4.50 remain listed on OpenRouter but their upstream models shut down Dec 11, 2026 — verify listing status before routing.)*
- **Reasoning/thinking control is normalized** via the `reasoning` parameter (OpenAI-style effort mapping): `reasoning.effort` supported on OpenAI reasoning models + Grok; `reasoning.max_tokens` maps to `thinking_budget` on Gemini/Anthropic/Qwen-thinking models. The legacy `:thinking` model-suffix variant is **deprecated** — use the `reasoning` param. Thinking tokens bill as output everywhere.
- **Routing variants relevant to agents:** `:nitro` (throughput sort), `:floor` (price sort), `:exacto` (tool-calling quality sort — the agentic one), `:extended` (long-context providers), `:free` (rate-limited evaluation tier).
- **Agent-relevant gotchas:** cheapest route may change per request (stickiness/quality varies by host); `openrouter/auto` omits reasoning fields; failed-request fallbacks are not charged.

### 6.4 OpenCode — Zen (Console, PAYG) & Go (subscription)

*Verified Dec 8, 2026 (Zen table read Nov 29; promo rows Dec 7).*

**Zen = prepaid credits, per-token, + 4.6% + $0.31 fee per credit purchase. No seat fees.** Hosted web search $0.01/successful search.

| Model (agentic subset) | In /M | Out /M | Cached read /M | Promo status |
|---|---|---|---|---|
| **GLM-5.3** | **$0.56** | **$1.76** | $0.104 | **60% off list ($1.40/$4.40) — no published end date** |
| **DeepSeek V4.1 Flash** | **$0.12** | **$0.48** | $0.0024 | **60% off list ($0.30/$1.20) — no published end date** |
| Kimi K3.1 Pro | $2.00 | $10.00 | $0.20 / w $2.00 | list |
| Kimi K3 | $3.00 | $15.00 | $0.30 / w $3.00 | list |
| DeepSeek V4 Pro | $1.74 | $3.48 | $0.145 | list |
| Qwen3.8 Max | $2.00 | $6.00 | — | list |
| MiniMax M3 | $0.30 | $1.20 | $0.06 | list |
| Mistral Large 4 | $0.68 | $2.09 | — | 50% off ($1.36/$4.18) |
| Gemini 3.8 Flash | $0.75 | $3.75 | — | 50% off through **Dec 31, 2026** (then $1.50/$7.50) |
| Gemini 4 Argon | $2.00 | $10.00 | $0.10 | 50% off **ended Nov 30, 2026** |
| GPT-5.3 Codex / Spark | $1.75 | $14.00 | $0.175 | list |
| Gemini 3.5 Flash Lite | $0.30 | $2.50 | $0.03 | list |
| LongCat-2.0 | $0.30 | $1.20 | $0.006 | list |

- Many models carry a **second, higher rate above a context threshold** (e.g. GPT-6 Sol >272K: $4/$15).
- **Go = monthly subscription:** **$10/mo, Go Plus $40, Go Teams $20/member (2-min).** ~33 paid models, mostly open-weight (+ Claude Haiku 5.5, GPT-6 Luna, Gemini 4 Argon, Grok 4.7). Mechanics: **one shared allowance, stated as a monthly DOLLAR cap per model** (e.g. $200 GLM-5.3, $100 DeepSeek V4.1 Flash, $60 GLM-5.3-Flash / Kimi K2.7 Code / Step 5, $15 most flagships — Go Plus multiplies ×2–4), drawn at the model's listed per-token rates, enforced **20% per 5h / 50% per week**. Optional **Extra Usage** falls back to Console credits past the caps.
- **Key insight:** Go's dollar-allowance design means OpenCode can move each model's cap independently (GLM-5.3 raised $15→$200 on Nov 23; Kimi K3.1 Pro $15→$60 on Nov 30; Gemini 4 Argon cut $30→$15 on Dec 7; Step 5 promo $60 through Dec 7). **Check the live allowance table before subscribing** — the value ratio per model ranges 1.5× to 20×.
- **Zen vs Go on the same model:** Go meters at **list** price (GLM-5.3 $1.40/$4.40, DeepSeek V4.1 Flash peak $0.30/$1.20) while Console currently sells the same at 60% off — so the $10 Go subscription buys *fewer* tokens on those two than the same dollars of Console credit, but Go's allowance still nets 15–20× value on GLM-5.3/DeepSeek-flash.
- **Reasoning knobs follow the upstream model's** (GLM-5.3: effort low/high/max, always-on; Kimi: effort=max only; OpenAI: full effort ladder; opencode maps none/minimal/low→low etc. on the Coding Plan).

### 6.5 Groq — `api.groq.com/openai/v1`

*Verified Dec 8, 2026 (rate card snapshots Jun–Nov 2026).*

**Pitch: LPU latency, not price.** Per-token, no subscription; batch and prompt caching each halve rates and **stack** (cached-batch ≈ 25% of on-demand).

| Model | Context | In /M | Cached in /M | Out /M | Thinking | Agentic role |
|---|---|---|---|---|---|---|
| **Kimi K2** (`moonshotai/kimi-k2`) | 1M | $1.00 | $0.50 | $3.00 | — | Flagship-class agent model at Groq latency |
| **GPT-OSS 120B** | 131K | $0.15 | — | $0.60 | reasoning-toggle (oai-harmony) | Fast tool-loop steps |
| GPT-OSS 20B / Safeguard 20B | 131K | $0.075 | — | $0.30 | — | Routing/classification |
| Qwen3 32B | 131K | $0.29 | — | $0.59 | thinking-capable | Mid agent steps |
| Llama 4 Scout / Maverick | — | $0.11 / $0.20 | — | $0.34 / $0.60 | — | Generic tool calls |
| Llama 3.3 70B Versatile | 128K | $0.59 | — | $0.79 | — | Legacy |
| Llama 3.1 8B Instant | 8K | $0.05 | — | $0.08 | — | Cheapest text tier |

- **Agentic caveat:** Groq's catalog is open-model only — no Claude/GPT/Gemini frontiers; Kimi K2 (1T-class) is the ceiling for serious agent work. Strength = tokens/sec for interactive loops and parallel sub-agents.
- **Console session surface** (cookie collector, not API): Groq's Enterprise Prometheus `rate5m` gauges are the spend surface CreditMirror already collects (`groq_api`). Standard keys 404 — Enterprise only.

---

## 7. Cross-provider comparison — the 30-second version

### Per-step cost of a typical agent loop (100K input, 90% cache-hit, 5K out incl. thinking)

| Model | Math | Cost/step |
|---|---|---|
| DeepSeek V4.1 Flash (OpenCode promo) | 10K×$0.12 + 5K×$0.48 | **$0.0036** |
| GLM-5.3-Flash (Z.ai) | 10K×$0.15 + 5K×$0.50 | $0.0040 |
| GLM-5.3 (OpenCode promo) | 10K×$0.56 + 5K×$1.76 | $0.0144 |
| GPT-6.1 Terra | 10K×$0.05 + 5K×$5 | $0.025 |
| Kimi K3.1 Pro | 10K×$0.20 + 5K×$10 | $0.052 |
| Claude Sonnet 5.5 | 10K×$0.10 + 5K×$10 | $0.051 |
| Claude Opus 5.5 | 10K×$0.20 + 5K×$20 | $0.102 |
| Gemini 4 Neon | 10K×$0.15 + 5K×$15 | $0.09 |
| Gemini 4 Hydrogen | 10K×$0.075 + 5K×$7.50 | $0.038 |
| Claude Fable 5.2 | 10K×$0.20 + 5K×$40 | $0.202 |

*Take with salt: real agent loops vary 3–10× in tokens/step by model (token efficiency differs); thinking-heavy models at high effort burn 2–6× the output tokens of a low-effort step.*

### The three knobs that decide your actual bill

1. **Cache-hit rate** — agent loops resend context every step; a 95% hit rate is normal. Compare the *cached-read* column, not the input column (qwen3.5 on Ollama = 0% discount; Sonnet 5.5 = 95% discount).
2. **Thinking policy** — always-on models (GLM-5.3, Kimi K3/K3.1, Gemini-4-default-high, Claude adaptive) burn output tokens on every step even for trivial tool calls. Disableable models (GPT-6.x `none`, Mistral Small 4 `none`) let you mix cheap router steps with expensive thinking steps in one agent.
3. **Effort level** — roughly linear in thinking tokens: OpenAI none→max, GLM low→max, Claude low→max, Gemini minimal→high. Z.ai explicitly recommends `max` for coding; Kimi only offers `max` today; Google retuned `low` specifically for agent traffic.

### Where each provider wins for agentic coding

| Provider | Best for | Avoid if |
|---|---|---|
| **OpenAI** | Effort-ladder control + adaptive reasoning; persistent 24h mode (6.3 Astra); multi-agent beta; huge ecosystem | Output-heavy loops on Astra ($40/M out); long-context tier trips >272K |
| **Anthropic** | Terminal-Bench-class agentic coding (Opus 5.5), best cache economics (5% reads) | Fable-tier output price ($40/M) unless you need it |
| **Google** | Agentic-per-dollar (Gemini 4 Hydrogen/Neon), 1M unified context, Hydrogen free tier | Thinking-default-high inflating bills (Neon/Hydrogen ship high); implicit-only caching |
| **Mistral** | Budget unified agent model (Small 4 @ $0.15/$0.60, effort knob), open weights | No frontier-class agent model; Devstral retired from API |
| **Ollama Cloud** | One balance across vendors' open models, 3× credit plans, off-peak half-price | No frontier models; watch the cached-read column per model |
| **Moonshot (Kimi)** | 1M context at $2/$10 (K3.1 Pro); Kimi Code subscription for harness users | Always-on effort=max reasoning on every step (API); K2 retiring |
| **Z.ai (GLM)** | Claude-Code-compatible coding at $1.40/$4.40 (60%-off via OpenCode), Coding Plan 15–30× quota | Thinking cannot be disabled; Lite-only published pricing |
| **OpenRouter** | One key, 416+ models, cross-host price discovery, `:exacto` tool-quality routing | 5.5% credit fee; cheapest-host quality variance |
| **OpenCode Go/Zen** | GLM-5.3 + DeepSeek Flash at 60% off (Zen) or 15–20× dollar allowances (Go $10) | Go caps per model run out mid-month on flagships; promos end without notice |
| **Groq** | Latency for parallel sub-agents; stacked batch+cache discounts | Open-model ceiling (Kimi K2 max); small contexts on cheap tiers |

---

## 8. Verification log

| Provider | Primary source | Cross-checked | Last verified |
|---|---|---|---|
| OpenAI | openai.com GPT-5.6 post; pricing page; developers.openai.com reasoning docs; **GPT-6.3 Astra added Dec 12 (launch Dec 11): OpenAI API model reference for `gpt-6.3-astra`, launch posts** | benchlm.ai, llmbill, codex pricing trackers, community billing reports, litellm, mixroute, alphacorp, datastudios, toolcolumn | Dec 12, 2026 |
| Anthropic | platform.claude.com pricing + extended-thinking/effort docs | benchlm.ai, aibusinessweekly, api.market | Dec 8, 2026 |
| Google | ai.google.dev pricing (via tokencost/apidog trackers); **Gemini 4 family added Dec 10: Google Cloud Vertex thinking docs (thinking_level defaults per model), Gemini API pricing, The Register/TNW price-change coverage, benchlm/themodelgap benchmark tracking** | eesel, thinkpeak, da-claw-journal, cloudinsight, ustechautomations, aipricecompare | Dec 10, 2026 |
| Mistral | Mistral pricing page (via benchlm) | writeWorks, margindash, subconscious.dev | Dec 8, 2026 |
| Ollama | ollama.com/pricing | usagepricing, leanopstech, felloai, swfte | Dec 8, 2026 |
| Moonshot | Moonshot pricing page (via benchlm) | maximem, iadecider, requesty, getapipulse | Dec 8, 2026 |
| Z.ai | docs.z.ai pricing | maximem, layer3labs, costgoat, aireiter | Dec 8, 2026 |
| OpenRouter | openrouter.ai pricing + docs | leanopstech, routerplus, spheron, cloudzero | Dec 8, 2026 |
| OpenCode | opencode.ai/docs/go, opencode.ai/zen | usagepricing, replicas.dev, sulat news, toolcolumn | Dec 8, 2026 |
| Groq | Groq pricing (via preprice/capitalandcompute) | devgems, aitoolbox, gpuwerk | Dec 8, 2026 |

**Known data gaps (flagged honestly):**
- Z.ai Pro/Max Coding Plan prices are third-party-reported ($80/$168), unverified on z.ai.
- Gemini 3.5 Pro pricing is estimate-only — excluded from tables.
- Gemini 4: most Neon benchmark rows ran on Google's own Antigravity harness at xhigh — independent-harness parity with Opus 5.5 is unproven; batch dates for Flex (best-effort preview) not fixed-date.
- Hydrogen free-tier rate limits are per-project, viewable only in AI Studio (no published numbers).
- Gemini 4 Hydrogen/Argon invite-only "Contributor" tier exists (cheaper, data used for training) — price equal to Batch, access unpublished.
- Ollama credit amounts on the Free plan are unpublished.
- Kimi Code quota sizes unpublished.
- OpenRouter is migrating the BYOK fee to a fixed subscription (price not yet set).
- GLM-5.4 has no official API price (Coding Plan/ZCode only).
- o3 and GPT-5 shut down Dec 11, 2026 — any doc still listing them is stale.
- **GPT-5.6 family (Sol/Terra/Luna) ALSO shut down Dec 11, 2026** — same-day as GPT-6.3 Astra's launch; tables still quoting GPT-5.6 as "current" are stale (including older versions of this file — now marked RETIRED).
- Gemini 4 Argon auto-routes to Carbon from Dec 15, 2026 — budget tables referencing Argon pricing are dead after that.
- GPT-6.3 Astra benchmark rows: OpenAI's launch table (7/9 wins, Fable 5.2 leads the other two) vs Vals' independent index (71.7% at max, +4.8 over 6.2) — harness sensitivity again; no AA Coding Agent Index row published for 6.3 yet at verification time.
- Persistent mode (GPT-6.3 Astra, up to 24h/request) has no published token-metering doc — the bill for a 24h run is not characterizable from public data yet; treat as uncapped-risk.

**Refresh cadence:** OpenAI/Google/Anthropic move monthly (promo windows especially — OpenCode's Gemini 50%-off died Nov 30, 2026, its GLM/DeepSeek 60%-off has no published end). Re-verify this file before any budget commitment.