# ADK 2.0 Sample Agents

A collection of agents built with [Google's Agent Development Kit (ADK) 2.0](https://google.github.io/adk-docs/), demonstrating progressively more advanced workflow patterns: chat agents, static graph workflows, human-in-the-loop, and dynamic workflows.

## Agents

| Folder | What it shows |
|---|---|
| `travel_concierge` | Interactive itinerary builder with HITL refinement loop (`RequestInput`) |
| `customer_support` | Static graph workflow: classifier → router → one-shot specialist |
| `support_with_review` | Static graph + HITL approval step (APPROVE / EDIT / REJECT branches) |
| `dynamic_code` | Dynamic workflow: code generation → lint → fix loop via `ctx.run_node()` |
| `number_game` | Dynamic workflow: LLM does binary search until it guesses the secret |

## Prerequisites

- Python 3.10+
- One of:
  - A GCP project with the Vertex AI API enabled, and `gcloud` CLI authenticated, **or**
  - A Google AI Studio API key (free at https://aistudio.google.com/apikey)

## Setup

```bash
# 1. Clone
git clone https://github.com/angwanqi/adk-2.0-samples.git
cd adk-2.0-samples

# 2. Virtualenv
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure auth — copy each agent's .env.example to .env and fill in
for d in customer_support dynamic_code number_game support_with_review travel_concierge; do
  cp "$d/.env.example" "$d/.env"
done
# Then edit each .env: set GOOGLE_CLOUD_PROJECT to your GCP project,
# OR uncomment Option 2 and paste a GOOGLE_API_KEY.
```

### If using Vertex AI

```bash
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com --project=YOUR_PROJECT_ID
```

## Run

From the repo root:

```bash
source .venv/bin/activate
adk web
```

Open the printed URL (usually http://localhost:8000), pick an agent from the dropdown, and chat.

> Running on a remote VM? Add `--host 0.0.0.0 --port 8000` and open a GCP firewall rule for TCP 8000 scoped to your IP. SSH tunneling is safer if you have a choice.

---

## Sample prompts

### `travel_concierge`
Interactive workflow that builds a travel itinerary and lets you refine it.

**Phase 1 — initial input:**
```
Lisbon, 28, love live music and rooftop bars, 3 days
```
```
Bangkok
```

**Phase 2 — feedback on the itinerary:**
- To refine: `Drop the temple tour, add live jazz at night`
- To exit: `looks good`, `perfect`, `done`, or `exit`

---

### `customer_support`
Classifies the user message, routes to one of three specialist handlers, each gives a brief acknowledgement and a ticket ID.

**BUG:**
```
The checkout button does nothing when I click it on Safari
```
**CUSTOMER_SUPPORT:**
```
How do I change the email on my account?
```
**LOGISTICS:**
```
Where is my order #98231? It's been 2 weeks
```

---

### `support_with_review`
Same routing pattern plus a human approval gate before the response is "sent".

1. Send any of the prompts above to trigger a draft.
2. When asked to review, reply with one of:
   - `APPROVE` → marks as sent
   - `REJECT` → escalates to a senior agent
   - Any edit notes (e.g. `Add a sentence offering 10% off for the delay`) → reviser rewrites, then sends

---

### `dynamic_code`
Generates Python code, syntax-checks it with `ast.parse()`, and loops with a fixer agent until clean (max 3 iterations).

**Clean first time:**
```
Write a function that returns the nth Fibonacci number
```
**Often triggers the fix loop:**
```
Write a complex regex parser for ISO 8601 dates with full error reporting
```

---

### `number_game`
LLM tries to guess a secret integer 1–100 using binary search. Function node checks and reports too-high/too-low.

Type anything to start:
```
play
```
```
go
```

Output shows turn-by-turn guesses with verdicts and the final result.

---

## Notes on ADK 2.0 patterns used

- **HITL** uses `RequestInput` from `google.adk.events.request_input` (yielded from a function node, becomes the node's output on resume because auto-wrapped `FunctionNode` has `rerun_on_resume=False` by default).
- **Static graph workflows** use `Workflow(edges=[...])` with tuple chains. Routed edges use a routing-map dict: `(router, {"BUG": handler, ...})`. Routes are set via `ctx.route = "..."` inside a function node.
- **Dynamic workflows** decorate a function with `@node(rerun_on_resume=True)` (required for `ctx.run_node`) and dispatch child nodes imperatively. A node can produce at most one output, so collect progress and yield once at the end.
- **Chat-mode LlmAgents** cannot be used as static graph nodes with incoming edges from other nodes — the framework rejects them. Use single-turn handlers in workflows, or build a chat coordinator with sub-agents instead.
