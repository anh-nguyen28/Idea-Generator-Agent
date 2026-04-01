# Hackathon Idea Generator

A Streamlit demo showing multi-agent orchestration in action. Enter a hackathon theme and watch a lead agent spawn parallel subagents, evaluate their output, and iteratively refine ideas — all streamed live.

## What it does

**One-shot mode** — single API call, instant result.

**Agent system mode** — a 5-phase orchestration:

1. **Lead agent plans** — analyzes the theme, creates an exploration brief
2. **3 subagents run in parallel** — Wild Ideas, Success Scratch (past wins), Research & Trends
3. **Lead agent evaluates** — scores all 9 ideas on Feasibility/Novelty/Impact, picks the best, decides to PROCEED or REFINE
4. **Refinement loop** — if score < 22/30, spawns targeted subagents with specific critique (up to 2 rounds)
5. **Tech + Pitch stream in parallel** — tech stack recommendation and pitch structure, built on the winning idea with full context

The sidebar shows token usage per agent, total cost, and round count so you can compare the one-shot vs. agent system approach directly.

## Architecture

```
User Input (theme)
      │
      ▼
 Lead Agent (planning)
      │
      ├── Wild Ideas Agent ──┐
      ├── Success Scratch    ├── parallel
      └── Research & Trends ─┘
                │
                ▼
         Lead Agent (evaluate + score)
                │
          PROCEED / REFINE
                │
         ┌──────┴──────┐
         ▼             ▼
    Tech Stack      Pitch Writer    ← parallel
         │             │
         └──────┬───────┘
                ▼
          Final Output + Attribution
```

No frameworks (LangChain, CrewAI, etc.) — just `google-genai`, `ThreadPoolExecutor`, and Streamlit.

## Setup

```bash
git clone <repo>
cd "Idea Generator Agent"

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Add your Gemini API key to .env
```

Get a Gemini API key at [aistudio.google.com](https://aistudio.google.com).

## Run

```bash
streamlit run app.py
```

## Environment

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Gemini API key |
| `GEMINI_MODEL` | No | Model override (default: `gemini-2.0-flash`) |

## Files

```
app.py            # Everything — agents, UI, orchestration
requirements.txt  # Dependencies
.env.example      # Environment template
```
