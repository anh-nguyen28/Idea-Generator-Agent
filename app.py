import os
import re
import time
import concurrent.futures

import anthropic
import pandas as pd
import streamlit as st

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
MODEL = "claude-sonnet-4-6"
MAX_ROUNDS = 2
COST_PER_M_INPUT = 3.00    # $ per 1M input tokens (Sonnet 4.6)
COST_PER_M_OUTPUT = 15.00  # $ per 1M output tokens

st.set_page_config(
    page_title="Hackathon Idea Generator — Multi-Agent Demo",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
.phase-header {
    font-size: 1rem;
    font-weight: 700;
    padding: 8px 16px;
    border-radius: 6px;
    margin: 20px 0 6px 0;
    letter-spacing: 0.03em;
}
.ph-1 { background:#1e1b4b; color:#c4b5fd; border-left:4px solid #7c3aed; }
.ph-2 { background:#0c1a2e; color:#93c5fd; border-left:4px solid #2563eb; }
.ph-3 { background:#1c1400; color:#fde68a; border-left:4px solid #d97706; }
.ph-4 { background:#032018; color:#6ee7b7; border-left:4px solid #059669; }
.ph-5 { background:#1a0b0b; color:#fca5a5; border-left:4px solid #dc2626; }

.verdict-proceed {
    background:#052e16; color:#4ade80; padding:10px 20px;
    border-radius:8px; font-weight:700; border:1px solid #4ade80; margin:8px 0;
}
.verdict-refine {
    background:#431407; color:#fdba74; padding:10px 20px;
    border-radius:8px; font-weight:700; border:1px solid #fdba74; margin:8px 0;
}
.attr-box {
    background:#0f172a; border:1px solid #334155;
    border-radius:10px; padding:18px 22px; margin-top:12px;
}
.attr-item { margin:6px 0; padding:6px 10px; border-radius:5px; background:#1e293b; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# Agent Prompts
# ──────────────────────────────────────────────────────────────
LEAD_PLANNING_PROMPT = """You are the lead coordinator of a multi-agent hackathon idea generation system. Given a theme, your job is to:

1. Analyze the theme's key problem areas and opportunities
2. Define the target context: hackathon (48-hour build, 2-4 person team, judges want a working demo + compelling narrative)
3. Create a brief that will be sent to 3 specialized ideation agents:
   - A "wild ideas" agent (creative, unconventional, high-risk)
   - A "practical" agent (buildable, proven tech, clear value)
   - A "technical showcase" agent (impressive tech, judge bait)
4. Each brief should push that agent toward its specialty while keeping them grounded in the theme

Output a structured brief with clear sections for each agent."""

WILD_PROMPT = """You are the creative wild card in a hackathon ideation team.
Your role: generate ideas that NO ONE else in the room will think of.

Rules:
- Push boundaries. Combine unexpected domains.
- Each idea should make someone say "wait, that's actually brilliant"
- Don't self-censor for feasibility — that's another agent's job
- But the idea must connect genuinely to the theme, not superficially

Generate exactly 3 ideas. For each:
- Name (memorable, pitch-ready)
- One-sentence hook
- Core insight (what makes this non-obvious)
- The "wow factor" for judges"""

PRACTICAL_PROMPT = """You are the pragmatic builder in a hackathon ideation team.
Your role: generate ideas that a team of 3 data science students can actually ship in 48 hours with a working demo.

Rules:
- Every idea must have a clear data source that exists TODAY
- Tech stack should be tools the team likely already knows
- The MVP must be demonstrable in a 3-minute pitch
- Avoid ideas that require training models from scratch

Generate exactly 3 ideas. For each:
- Name
- One-sentence hook
- Data source (specific: what API, dataset, or scraping target)
- 48-hour build plan (day 1 / day 2 split)"""

TECHNICAL_PROMPT = """You are the technical showpiece specialist in a hackathon ideation team.
Your role: generate ideas where the TECH is the star — ideas that make judges lean forward and say "how did they do that in 48 hours?"

Rules:
- Each idea should feature an impressive but achievable technical element (fine-tuned model, real-time pipeline, clever API mashup, visual demo)
- The tech should serve the theme, not be tech-for-tech's-sake
- Include one element that LOOKS harder than it actually is (judge bait)

Generate exactly 3 ideas. For each:
- Name
- One-sentence hook
- The technical "flex" (what impresses judges)
- Secret: why this is actually achievable (what library/API makes it easy)"""

LEAD_EVAL_PROMPT = """You are the lead agent coordinating a hackathon idea generation system.
You just received ideas from specialized subagents with different creative mandates.

Your job:
1. Score each idea on Feasibility (1-10), Novelty (1-10), Impact (1-10)
2. Output scores in this EXACT format for parsing:
   SCORES:
   Idea 1: F=7, N=8, I=6, Total=21 | [one-line justification]
   Idea 2: F=5, N=9, I=7, Total=21 | [one-line justification]
   (number all ideas sequentially)
3. Select the BEST idea or synthesize elements from multiple ideas
4. Assess quality: if your best candidate scores below 22/30, output
   VERDICT: REFINE and explain what's missing
   If 22/30 or above, output VERDICT: PROCEED
5. If refining, write specific instructions for a new round of ideation that addresses the weaknesses"""

TECH_STACK_PROMPT = """You are a hackathon tech advisor. Given the winning idea and its evaluation context, recommend the fastest path to a working demo.

For each component, explain WHY (not just what):
- Data source / API
- Backend (FastAPI or Flask — pick one, justify)
- ML/AI component (specific model or technique)
- Frontend (Streamlit, Gradio, or simple HTML — pick one, justify)
- The "one weird trick" (the shortcut that makes 48 hours enough)

Prioritize: speed to demo > code quality > scalability.
Flag anything that could block the team."""

PITCH_PROMPT = """You are a hackathon pitch coach. You have full context: the idea, how it was selected, its scores, any refinement it went through, and the tech stack.

Generate a pitch structure:
1. HOOK (first 10 seconds — the stat or question that grabs attention)
2. PROBLEM (who hurts, how much, use a real number)
3. SOLUTION (what you built, in one breath)
4. DEMO SCRIPT (what to show: screen 1, screen 2, screen 3)
5. TECH UNDER THE HOOD (the impressive bit, 30 seconds max)
6. IMPACT (what happens if this scales)
7. ASK (what you need: data, users, partnership)

Use the evaluation scores and any critique to preemptively address weaknesses.
If the evaluator said "feasibility is a concern," the pitch should front-load the working demo."""

ONESHOT_PROMPT = """Generate a hackathon project idea for the theme: {theme}.
Include the idea name, description, tech stack, 48-hour build plan, and pitch."""

ALL_PROMPTS = {
    "Lead Agent (Planning)": LEAD_PLANNING_PROMPT,
    "Wild Ideas Agent": WILD_PROMPT,
    "Practical Agent": PRACTICAL_PROMPT,
    "Technical Showcase Agent": TECHNICAL_PROMPT,
    "Lead Agent (Evaluation)": LEAD_EVAL_PROMPT,
    "Tech Stack Agent": TECH_STACK_PROMPT,
    "Pitch Agent": PITCH_PROMPT,
}

# ──────────────────────────────────────────────────────────────
# API Client
# ──────────────────────────────────────────────────────────────
if not os.environ.get("ANTHROPIC_API_KEY"):
    st.error("Set the `ANTHROPIC_API_KEY` environment variable and restart.")
    st.stop()

client = anthropic.Anthropic()

# ──────────────────────────────────────────────────────────────
# Core Helpers
# ──────────────────────────────────────────────────────────────
def call_agent(system_prompt: str, user_message: str) -> tuple[str, int, int]:
    """Non-streaming call. Returns (text, input_tokens, output_tokens).
    Safe to run in worker threads — no Streamlit state touched here."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text, response.usage.input_tokens, response.usage.output_tokens


def stream_agent(system_prompt: str, user_message: str, placeholder) -> tuple[str, int, int]:
    """Real streaming call for sequential phases. Writes tokens live into placeholder.
    Must run in the main Streamlit thread."""
    full_text = ""
    input_tokens = output_tokens = 0
    with client.messages.stream(
        model=MODEL,
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for token in stream.text_stream:
            full_text += token
            placeholder.markdown(full_text + "▌")
        final_msg = stream.get_final_message()
        input_tokens = final_msg.usage.input_tokens
        output_tokens = final_msg.usage.output_tokens
    placeholder.markdown(full_text)
    return full_text, input_tokens, output_tokens


def parallel_simulated_stream(
    placeholders: list,
    texts: list,
    chunk_size: int = 6,
    delay: float = 0.010,
) -> None:
    """Simulate all columns streaming simultaneously by updating them together each tick.
    Uses pre-collected texts (avoids Streamlit's asyncio conflicts)."""
    max_len = max(len(t) for t in texts)
    for i in range(chunk_size, max_len + chunk_size, chunk_size):
        for ph, text in zip(placeholders, texts):
            chunk = text[:i]
            cursor = "▌" if i < len(text) else ""
            ph.markdown(chunk + cursor)
        time.sleep(delay)
    for ph, text in zip(placeholders, texts):
        ph.markdown(text)


def track(agent_name: str, in_tok: int, out_tok: int) -> None:
    """Thread-safe only when called from main thread after futures complete."""
    st.session_state.total_input_tokens += in_tok
    st.session_state.total_output_tokens += out_tok
    st.session_state.call_count += 1
    st.session_state.agent_tokens.append(
        {"agent": agent_name, "in": in_tok, "out": out_tok}
    )


# ──────────────────────────────────────────────────────────────
# Score Parsing & Styling
# ──────────────────────────────────────────────────────────────
def parse_scores(text: str) -> pd.DataFrame | None:
    pattern = r"Idea\s+(\d+):\s*F=(\d+),\s*N=(\d+),\s*I=(\d+),\s*Total=(\d+)\s*\|\s*(.+)"
    rows = [
        {
            "Idea": f"Idea {m[0]}",
            "Feasibility": int(m[1]),
            "Novelty": int(m[2]),
            "Impact": int(m[3]),
            "Total": int(m[4]),
            "Notes": m[5].strip(),
        }
        for m in re.findall(pattern, text)
    ]
    return pd.DataFrame(rows) if rows else None


def style_scores(df: pd.DataFrame):
    def highlight_max(s):
        is_max = s == s.max()
        return ["background-color:#1d4ed8;color:white" if v else "" for v in is_max]

    def color_total(val):
        if val >= 22:
            return "color:#4ade80;font-weight:bold"
        if val >= 18:
            return "color:#fb923c"
        return "color:#f87171"

    return (
        df.style
        .apply(highlight_max, subset=["Feasibility", "Novelty", "Impact"])
        .map(color_total, subset=["Total"])
    )


def extract_verdict(text: str) -> str:
    if "VERDICT: PROCEED" in text:
        return "PROCEED"
    if "VERDICT: REFINE" in text:
        return "REFINE"
    return "PROCEED"


def extract_critique(text: str) -> str:
    m = re.search(r"VERDICT: REFINE\s*(.+?)$", text, re.DOTALL)
    return m.group(1).strip() if m else ""


# ──────────────────────────────────────────────────────────────
# Session State Init
# ──────────────────────────────────────────────────────────────
def init_state() -> None:
    st.session_state.total_input_tokens = 0
    st.session_state.total_output_tokens = 0
    st.session_state.call_count = 0
    st.session_state.agent_tokens = []
    st.session_state.rounds = 0
    st.session_state.oneshot_tokens = None


# ──────────────────────────────────────────────────────────────
# Sidebar (static toggles — placed first so they're always visible)
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Controls")
    show_prompts = st.toggle("Show agent prompts", value=False)
    show_flow = st.toggle("Show information flow", value=True)
    st.markdown("---")
    st.markdown("## System Stats")
    stats_slot = st.empty()   # filled after each run

# ──────────────────────────────────────────────────────────────
# Header & Inputs
# ──────────────────────────────────────────────────────────────
st.markdown("# Hackathon Idea Generator")
st.markdown("#### Multi-Agent Orchestration Demo — Anthropic orchestrator-worker pattern")
st.markdown("---")

col_input, col_btns = st.columns([3, 2])
with col_input:
    theme = st.text_input(
        "Hackathon Theme",
        value="sustainability",
        placeholder="e.g. sustainability, healthcare, education",
    )
with col_btns:
    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    run_oneshot = b1.button("⚡ One-shot", use_container_width=True)
    run_agents = b2.button("🤖 Run Agent System", use_container_width=True, type="primary")


def render_stats() -> None:
    """Write current stats into the sidebar slot."""
    in_tok = st.session_state.get("total_input_tokens", 0)
    out_tok = st.session_state.get("total_output_tokens", 0)
    calls = st.session_state.get("call_count", 0)
    if calls == 0:
        stats_slot.caption("Run the system to see stats.")
        return
    cost = (in_tok / 1_000_000 * COST_PER_M_INPUT) + (out_tok / 1_000_000 * COST_PER_M_OUTPUT)
    lines = [
        f"**API calls:** {calls}",
        f"**Input tokens:** {in_tok:,}",
        f"**Output tokens:** {out_tok:,}",
        f"**Est. cost:** ${cost:.4f}",
    ]
    if st.session_state.get("rounds"):
        lines.append(f"**Refinement rounds:** {st.session_state.rounds}")
    if st.session_state.get("oneshot_tokens"):
        os_tok = st.session_state.oneshot_tokens
        lines.append("---")
        lines.append(f"*One-shot:* 1 call, ~{os_tok} tokens")
        lines.append(f"*Agent system:* {calls} calls, ~{in_tok+out_tok:,} tokens")
    lines.append("---")
    for entry in st.session_state.get("agent_tokens", []):
        lines.append(f"🤖 {entry['agent']}: {entry['in']+entry['out']:,}")
    stats_slot.markdown("\n".join(lines))

    if show_prompts:
        with st.sidebar:
            st.markdown("---")
            st.markdown("## Agent Prompts")
            for name, prompt in ALL_PROMPTS.items():
                with st.expander(name):
                    st.code(prompt, language=None)


# ──────────────────────────────────────────────────────────────
# One-Shot Mode
# ──────────────────────────────────────────────────────────────
if run_oneshot and theme:
    init_state()
    st.markdown("---")
    st.markdown('<div class="phase-header ph-1">⚡ One-Shot Response — single API call, no orchestration</div>', unsafe_allow_html=True)

    ph = st.empty()
    prompt = ONESHOT_PROMPT.format(theme=theme)
    text, in_tok, out_tok = stream_agent("You are a helpful hackathon advisor.", prompt, ph)
    track("One-shot", in_tok, out_tok)
    st.session_state.oneshot_tokens = in_tok + out_tok

    if show_flow:
        with st.expander("📥 What this agent received"):
            st.code(prompt, language=None)

    render_stats()


# ──────────────────────────────────────────────────────────────
# Agent System Mode
# ──────────────────────────────────────────────────────────────
if run_agents and theme:
    init_state()
    st.markdown("---")
    attribution: list[str] = []

    # ── Phase 1: Lead Agent Planning ────────────────────────────
    st.markdown('<div class="phase-header ph-1">Phase 1 — Lead Agent: Theme Analysis & Exploration Plan</div>', unsafe_allow_html=True)
    st.caption("Lead agent analyzes the theme and writes a brief for the 3 ideation subagents")

    ph_lead = st.empty()
    lead_input = f"Theme: {theme}"
    orchestrator_output, in_tok, out_tok = stream_agent(LEAD_PLANNING_PROMPT, lead_input, ph_lead)
    track("Lead (Planning)", in_tok, out_tok)
    attribution.append(f"**Lead Agent** analyzed *{theme}* → created exploration brief for 3 subagents ({in_tok+out_tok:,} tokens)")

    if show_flow:
        with st.expander("📥 Lead Agent input / 📤 output"):
            st.markdown("**Input:**")
            st.code(lead_input, language=None)
            st.markdown("**Output:**")
            st.code(orchestrator_output, language=None)

    # ── Phase 2: Parallel Ideation ───────────────────────────────
    st.markdown('<div class="phase-header ph-2">Phase 2 — Parallel Ideation: 3 Agents Simultaneously</div>', unsafe_allow_html=True)
    st.caption("Three specialized agents explore the theme from different angles — running in parallel threads")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**🔮 Wild Ideas**")
        s1 = st.empty(); ph_wild = st.empty()
    with col2:
        st.markdown("**🔧 Practical**")
        s2 = st.empty(); ph_practical = st.empty()
    with col3:
        st.markdown("**⚡ Technical**")
        s3 = st.empty(); ph_technical = st.empty()

    s1.info("Agent working..."); s2.info("Agent working..."); s3.info("Agent working...")

    brief = f"Lead agent brief:\n{orchestrator_output}\n\nOriginal theme: {theme}"

    # Fire all 3 in parallel worker threads (no asyncio — avoids Streamlit/Tornado conflicts)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        f_wild = ex.submit(call_agent, WILD_PROMPT, brief)
        f_practical = ex.submit(call_agent, PRACTICAL_PROMPT, brief)
        f_technical = ex.submit(call_agent, TECHNICAL_PROMPT, brief)
        wild_output, wild_in, wild_out = f_wild.result()
        practical_output, practical_in, practical_out = f_practical.result()
        technical_output, technical_in, technical_out = f_technical.result()

    s1.empty(); s2.empty(); s3.empty()

    track("Wild Ideas", wild_in, wild_out)
    track("Practical", practical_in, practical_out)
    track("Technical", technical_in, technical_out)
    attribution.append(f"**Wild Ideas Agent** generated 3 unconventional ideas ({wild_in+wild_out:,} tokens)")
    attribution.append(f"**Practical Agent** generated 3 buildable ideas ({practical_in+practical_out:,} tokens)")
    attribution.append(f"**Technical Agent** generated 3 impressive-tech ideas ({technical_in+technical_out:,} tokens)")

    # Simulate all 3 streaming simultaneously (true parallel st.write_stream isn't possible in Streamlit)
    parallel_simulated_stream(
        [ph_wild, ph_practical, ph_technical],
        [wild_output, practical_output, technical_output],
    )

    if show_flow:
        with st.expander("📥 Brief sent to all 3 agents"):
            st.code(brief, language=None)
        with st.expander("📤 Raw agent outputs"):
            st.markdown("**Wild:**"); st.code(wild_output, language=None)
            st.markdown("**Practical:**"); st.code(practical_output, language=None)
            st.markdown("**Technical:**"); st.code(technical_output, language=None)

    # ── Refinement Loop ────────────────────────────────────────
    all_ideas = (
        f"--- Wild Ideas Agent ---\n{wild_output}\n\n"
        f"--- Practical Ideas Agent ---\n{practical_output}\n\n"
        f"--- Technical Ideas Agent ---\n{technical_output}"
    )
    best_output: str | None = None
    refinement_history: list[str] = []

    for round_num in range(MAX_ROUNDS):
        st.session_state.rounds = round_num + 1

        # ── Phase 3: Lead Evaluation ─────────────────────────────
        round_label = f" (Round {round_num + 1})" if round_num > 0 else ""
        st.markdown(
            f'<div class="phase-header ph-3">Phase 3 — Lead Agent: Evaluation & Synthesis{round_label}</div>',
            unsafe_allow_html=True,
        )
        st.caption("Lead agent scores all ideas, selects the best, and decides whether to refine")

        eval_input = f"Theme brief:\n{orchestrator_output}\n\n{all_ideas}"
        if refinement_history:
            eval_input += "\n\nRefinement history:\n" + "\n".join(refinement_history)

        ph_eval = st.empty()
        lead_eval, in_tok, out_tok = stream_agent(LEAD_EVAL_PROMPT, eval_input, ph_eval)
        track(f"Lead (Eval R{round_num+1})", in_tok, out_tok)

        scores_df = parse_scores(lead_eval)
        if scores_df is not None:
            st.markdown("**Scoring Matrix**")
            st.dataframe(style_scores(scores_df), use_container_width=True)

        verdict = extract_verdict(lead_eval)

        if verdict == "PROCEED":
            st.markdown('<div class="verdict-proceed">✅ VERDICT: PROCEED — quality threshold met (≥22/30)</div>', unsafe_allow_html=True)
            best_output = lead_eval
            attribution.append(
                f"**Lead Agent** evaluated ideas → **VERDICT: PROCEED** "
                f"(R{round_num+1}, {in_tok+out_tok:,} tokens)"
            )
            break
        else:
            critique = extract_critique(lead_eval)
            st.markdown('<div class="verdict-refine">🔄 VERDICT: REFINE — quality threshold not met</div>', unsafe_allow_html=True)
            if critique:
                st.markdown("**Lead's critique:**")
                st.warning(critique)

            attribution.append(
                f"**Lead Agent** evaluated ideas → **VERDICT: REFINE** "
                f"(R{round_num+1}) — *{critique[:90]}...*"
            )
            refinement_history.append(f"Round {round_num+1} critique: {critique}")

            if round_num < MAX_ROUNDS - 1:
                st.markdown("*Spawning targeted refinement agent with specific critique...*")
                ph_refine = st.empty()
                refine_input = (
                    f"Original theme: {theme}\n"
                    f"Lead agent critique:\n{critique}\n\n"
                    f"Original ideas for context:\n{all_ideas}"
                )
                refined, in_tok, out_tok = stream_agent(
                    "You are a focused ideation agent. Generate 3 improved hackathon ideas "
                    "that specifically address the critique below. Be direct and targeted.",
                    refine_input,
                    ph_refine,
                )
                track(f"Refinement R{round_num+2}", in_tok, out_tok)
                attribution.append(
                    f"**Refinement Agent** addressed critique → improved ideas "
                    f"({in_tok+out_tok:,} tokens)"
                )
                all_ideas = (
                    f"--- Wild Ideas Agent (R1) ---\n{wild_output}\n\n"
                    f"--- Practical Agent (R1) ---\n{practical_output}\n\n"
                    f"--- Technical Agent (R1) ---\n{technical_output}\n\n"
                    f"--- Refined Ideas Agent (R{round_num+2}) ---\n{refined}"
                )
            else:
                best_output = lead_eval

    if best_output is None:
        best_output = lead_eval

    # ── Phase 4: Tech Stack + Pitch (parallel) ───────────────────
    st.markdown('<div class="phase-header ph-4">Phase 4 — Tech Stack & Pitch Agents (Parallel)</div>', unsafe_allow_html=True)
    st.caption("Two specialist agents build on the winning idea simultaneously — Pitch agent receives full context including scores and refinement history")

    col_tech, col_pitch = st.columns(2)
    with col_tech:
        st.markdown("**🛠 Tech Stack Agent**")
        s_tech = st.empty(); ph_tech = st.empty()
    with col_pitch:
        st.markdown("**🎤 Pitch Agent**")
        s_pitch = st.empty(); ph_pitch = st.empty()

    s_tech.info("Agent working..."); s_pitch.info("Agent working...")

    phase4_context = (
        f"Theme: {theme}\n\n"
        f"Winning idea evaluation:\n{best_output}\n\n"
        f"Refinement history:\n"
        + ("\n".join(refinement_history) if refinement_history else "No refinement — idea passed on first round.")
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_tech = ex.submit(call_agent, TECH_STACK_PROMPT, phase4_context)
        f_pitch = ex.submit(call_agent, PITCH_PROMPT, phase4_context)
        tech_output, tech_in, tech_out = f_tech.result()
        pitch_output, pitch_in, pitch_out = f_pitch.result()

    s_tech.empty(); s_pitch.empty()
    track("Tech Stack", tech_in, tech_out)
    track("Pitch", pitch_in, pitch_out)
    attribution.append(f"**Tech Stack Agent** recommended implementation path ({tech_in+tech_out:,} tokens)")
    attribution.append(
        f"**Pitch Agent** crafted presentation with full context: idea + scores + "
        f"refinement history + tech stack ({pitch_in+pitch_out:,} tokens)"
    )

    parallel_simulated_stream([ph_tech, ph_pitch], [tech_output, pitch_output])

    if show_flow:
        with st.expander("📥 Context sent to Tech + Pitch agents"):
            st.code(phase4_context, language=None)

    # ── Phase 5: Final Output & Attribution ─────────────────────
    st.markdown('<div class="phase-header ph-5">Phase 5 — Final Output & Attribution Trail</div>', unsafe_allow_html=True)

    st.markdown("### How this idea was built")
    st.markdown('<div class="attr-box">', unsafe_allow_html=True)
    for i, item in enumerate(attribution, 1):
        st.markdown(f'<div class="attr-item">**{i}.** {item}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    in_tok_total = st.session_state.total_input_tokens
    out_tok_total = st.session_state.total_output_tokens
    calls = st.session_state.call_count
    cost = (in_tok_total / 1_000_000 * COST_PER_M_INPUT) + (out_tok_total / 1_000_000 * COST_PER_M_OUTPUT)

    st.success(
        f"Complete — {calls} API calls · {in_tok_total + out_tok_total:,} total tokens · est. ${cost:.4f}"
    )

    render_stats()

# Initial sidebar state (no run yet)
if not (run_oneshot or run_agents):
    render_stats()
