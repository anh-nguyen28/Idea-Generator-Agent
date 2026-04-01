import os
import time
import concurrent.futures

import streamlit as st

from src.config import (
    API_ENV_KEY,
    COST_PER_M_INPUT,
    COST_PER_M_OUTPUT,
    MAX_ROUNDS,
)
from src.events import WorkflowEvent, append_event
from src.llm_client import call_agent, create_client, stream_agent
from src.parsers import extract_critique, extract_verdict, parse_scores, style_scores
from src.prompts import (
    ALL_PROMPTS,
    LEAD_EVAL_PROMPT,
    LEAD_PLANNING_PROMPT,
    ONESHOT_PROMPT,
    PITCH_PROMPT,
    SUCCESS_SCRATCH_PROMPT,
    REFINEMENT_SYSTEM,
    RESEARCH_TRENDS_PROMPT,
    TECH_STACK_PROMPT,
    WILD_PROMPT,
)
from src.ui.workflow_timeline import render_workflow_timeline

st.set_page_config(
    page_title="Hackathon Idea Generator — Multi-Agent Demo",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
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
.verdict-unknown {
    background:#1e1b4b; color:#c4b5fd; padding:10px 20px;
    border-radius:8px; font-weight:700; border:1px solid #7c3aed; margin:8px 0;
}
.attr-box {
    background:#0f172a; border:1px solid #334155;
    border-radius:10px; padding:18px 22px; margin-top:12px;
}
.attr-item { margin:6px 0; padding:6px 10px; border-radius:5px; background:#1e293b; }
</style>
""",
    unsafe_allow_html=True,
)

if not os.environ.get(API_ENV_KEY):
    st.error(
        f"Set `{API_ENV_KEY}` in a `.env` file in the project root (see `.env.example`) "
        "or export it in your environment, then restart."
    )
    st.stop()

client = create_client(os.environ[API_ENV_KEY])


def parallel_simulated_stream(
    placeholders: list,
    texts: list,
    chunk_size: int = 6,
    delay: float = 0.010,
) -> None:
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
    st.session_state.total_input_tokens += in_tok
    st.session_state.total_output_tokens += out_tok
    st.session_state.call_count += 1
    st.session_state.agent_tokens.append({"agent": agent_name, "in": in_tok, "out": out_tok})


def reset_run_metrics() -> None:
    st.session_state.total_input_tokens = 0
    st.session_state.total_output_tokens = 0
    st.session_state.call_count = 0
    st.session_state.agent_tokens = []
    st.session_state.rounds = 0
    st.session_state.workflow_events = []


def wait_parallel_jobs(
    label_to_future: dict[str, concurrent.futures.Future],
    status_placeholders: dict[str, object],
    poll_sec: float,
) -> dict[str, tuple[str, int, int]]:
    """Poll futures; update status while workers run (workshop-friendly liveness)."""
    pending = dict(label_to_future)
    results: dict[str, tuple[str, int, int]] = {}
    t0 = time.monotonic()
    while pending:
        for name, fut in list(pending.items()):
            if fut.done():
                try:
                    results[name] = fut.result()
                except Exception as e:  # noqa: BLE001
                    results[name] = (f"[Agent error: {e}]", 0, 0)
                del pending[name]
        elapsed = time.monotonic() - t0
        for name, fut in label_to_future.items():
            if name not in results:
                ph = status_placeholders.get(name)
                if ph is not None:
                    ph.info(f"{name}: running… ({elapsed:.1f}s)")
        if pending:
            time.sleep(poll_sec)
    for name, ph in status_placeholders.items():
        if ph is not None:
            text, tin, tout = results.get(name, ("", 0, 0))
            tot = tin + tout
            if text.startswith("[Agent error:"):
                ph.error(f"{name}: failed — {text}")
            else:
                ph.success(f"{name}: done ({tot:,} tokens)")
    return results


with st.sidebar:
    st.markdown("## Controls")
    show_prompts = st.toggle("Show agent prompts", value=False)
    show_flow = st.toggle("Show information flow", value=True)
    stream_delay = st.slider("Replay chunk delay (parallel columns)", 0.0, 0.05, 0.01, 0.005)
    poll_interval = st.slider("Parallel status poll (sec)", 0.05, 0.5, 0.2, 0.05)
    st.markdown("---")
    if st.button("Reset token benchmark (one-shot baseline)"):
        st.session_state.pop("baseline_oneshot_tokens", None)
        st.toast("Baseline cleared.")
    st.markdown("---")
    st.markdown("## System Stats")
    stats_slot = st.empty()

st.markdown("# Hackathon Idea Generator")
st.markdown(
    "#### Multi-Agent Orchestration — Gemini lead agent + parallel worker subagents"
)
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
    run_oneshot = b1.button("One-shot", use_container_width=True)
    run_agents = b2.button("Run agent system", use_container_width=True, type="primary")


def render_prompts_sidebar() -> None:
    if not show_prompts:
        return
    st.sidebar.markdown("---")
    st.sidebar.markdown("## Agent prompts")
    for name, prompt in ALL_PROMPTS.items():
        with st.sidebar.expander(name):
            st.code(prompt, language=None)


def render_stats() -> None:
    in_tok = st.session_state.get("total_input_tokens", 0)
    out_tok = st.session_state.get("total_output_tokens", 0)
    calls = st.session_state.get("call_count", 0)
    if calls == 0:
        stats_slot.caption("Run the system to see stats.")
    else:
        cost = (in_tok / 1_000_000 * COST_PER_M_INPUT) + (out_tok / 1_000_000 * COST_PER_M_OUTPUT)
        lines = [
            f"**API calls:** {calls}",
            f"**Input tokens:** {in_tok:,}",
            f"**Output tokens:** {out_tok:,}",
            f"**Est. cost:** ${cost:.4f}",
        ]
        if st.session_state.get("rounds"):
            lines.append(f"**Refinement rounds:** {st.session_state.rounds}")
        baseline = st.session_state.get("baseline_oneshot_tokens")
        if baseline is not None:
            lines.append("---")
            lines.append(f"*Baseline one-shot:* ~{baseline:,} tokens")
            lines.append(f"*This multi-agent run:* ~{in_tok + out_tok:,} tokens")
        lines.append("---")
        for entry in st.session_state.get("agent_tokens", []):
            lines.append(f"{entry['agent']}: {entry['in'] + entry['out']:,}")
        stats_slot.markdown("\n".join(lines))
    render_prompts_sidebar()


def emit(events: list[WorkflowEvent], **kwargs) -> None:
    append_event(events, **kwargs)
    st.session_state.workflow_events = events


if run_oneshot and theme:
    reset_run_metrics()
    events: list[WorkflowEvent] = []
    emit(events, kind="run_started", message=f"One-shot run for theme: {theme}")
    st.markdown("---")
    st.markdown(
        '<div class="phase-header ph-1">One-shot — single model call</div>',
        unsafe_allow_html=True,
    )
    ph = st.empty()
    prompt = ONESHOT_PROMPT.format(theme=theme)
    text, in_tok, out_tok = stream_agent(
        client, "You are a helpful hackathon advisor.", prompt, ph
    )
    track("One-shot", in_tok, out_tok)
    st.session_state.baseline_oneshot_tokens = in_tok + out_tok
    emit(events, kind="agent_completed", message="One-shot complete", agent="One-shot")
    emit(events, kind="run_completed", message="Run finished")

    if show_flow:
        with st.expander("What this agent received"):
            st.code(prompt, language=None)

    render_workflow_timeline(events)
    render_stats()


if run_agents and theme:
    reset_run_metrics()
    events = []
    emit(events, kind="run_started", message=f"Multi-agent run: {theme}")
    st.markdown("---")
    attribution: list[str] = []

    st.markdown(
        '<div class="phase-header ph-1">Phase 1 — Lead: theme brief for subagents</div>',
        unsafe_allow_html=True,
    )
    st.caption("Orchestrator streams a plan; workers receive an isolated brief (context isolation).")
    emit(events, kind="phase_started", message="Planning", phase="Phase1")
    ph_lead = st.empty()
    lead_input = f"Theme: {theme}"
    orchestrator_output, in_tok, out_tok = stream_agent(
        client, LEAD_PLANNING_PROMPT, lead_input, ph_lead
    )
    track("Lead (Planning)", in_tok, out_tok)
    emit(
        events,
        kind="agent_completed",
        message="Lead planning done",
        agent="Lead",
        phase="Phase1",
    )
    emit(events, kind="phase_ended", message="Planning complete", phase="Phase1")
    attribution.append(
        f"**Lead** analyzed *{theme}* → brief for 3 workers ({in_tok + out_tok:,} tokens)"
    )

    if show_flow:
        with st.expander("Lead handoff"):
            st.code(lead_input, language=None)
            st.code(orchestrator_output, language=None)

    st.markdown(
        '<div class="phase-header ph-2">Phase 2 — Parallel workers (wild, success scratch, research)</div>',
        unsafe_allow_html=True,
    )
    st.caption("Three workers in parallel; status updates while API calls run, then synchronized replay.")
    emit(events, kind="phase_started", message="Parallel ideation", phase="Phase2")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Wild ideas**")
        s1 = st.empty()
        ph_wild = st.empty()
    with col2:
        st.markdown("**Success scratch**")
        s2 = st.empty()
        ph_scratch = st.empty()
    with col3:
        st.markdown("**Research & trends**")
        s3 = st.empty()
        ph_research = st.empty()

    brief = f"Lead agent brief:\n{orchestrator_output}\n\nOriginal theme: {theme}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        f_wild = ex.submit(call_agent, client, WILD_PROMPT, brief)
        f_scratch = ex.submit(call_agent, client, SUCCESS_SCRATCH_PROMPT, brief)
        f_research = ex.submit(call_agent, client, RESEARCH_TRENDS_PROMPT, brief)
        results = wait_parallel_jobs(
            {
                "Wild Ideas": f_wild,
                "Success scratch": f_scratch,
                "Research & trends": f_research,
            },
            {
                "Wild Ideas": s1,
                "Success scratch": s2,
                "Research & trends": s3,
            },
            poll_sec=poll_interval,
        )

    wild_output, wild_in, wild_out = results["Wild Ideas"]
    scratch_output, scratch_in, scratch_out = results["Success scratch"]
    research_output, research_in, research_out = results["Research & trends"]

    track("Wild Ideas", wild_in, wild_out)
    track("Success scratch", scratch_in, scratch_out)
    track("Research & trends", research_in, research_out)
    emit(events, kind="phase_ended", message="Workers finished", phase="Phase2")
    attribution.append(f"**Wild** ({wild_in + wild_out:,} tok)")
    attribution.append(f"**Success scratch** ({scratch_in + scratch_out:,} tok)")
    attribution.append(f"**Research** ({research_in + research_out:,} tok)")

    parallel_simulated_stream(
        [ph_wild, ph_scratch, ph_research],
        [wild_output, scratch_output, research_output],
        delay=stream_delay,
    )

    if show_flow:
        with st.expander("Brief to all workers"):
            st.code(brief, language=None)
        with st.expander("Raw worker outputs"):
            st.markdown("**Wild:**")
            st.code(wild_output, language=None)
            st.markdown("**Success scratch:**")
            st.code(scratch_output, language=None)
            st.markdown("**Research:**")
            st.code(research_output, language=None)

    all_ideas = (
        f"--- Wild Ideas Agent ---\n{wild_output}\n\n"
        f"--- Success Scratch Agent (past wins / similar themes) ---\n{scratch_output}\n\n"
        f"--- Research & Trends Agent ---\n{research_output}"
    )
    best_output: str | None = None
    refinement_history: list[str] = []

    for round_num in range(MAX_ROUNDS):
        st.session_state.rounds = round_num + 1
        round_label = f" (round {round_num + 1})" if round_num > 0 else ""

        st.markdown(
            f'<div class="phase-header ph-3">Phase 3 — Lead: evaluate & gate{round_label}</div>',
            unsafe_allow_html=True,
        )
        st.caption("Orchestrator scores and chooses PROCEED vs REFINE (explicit verdict line).")
        emit(events, kind="phase_started", message=f"Evaluation{round_label}", phase="Phase3")

        eval_input = f"Theme brief:\n{orchestrator_output}\n\n{all_ideas}"
        if refinement_history:
            eval_input += "\n\nRefinement history:\n" + "\n".join(refinement_history)

        ph_eval = st.empty()
        lead_eval, in_tok, out_tok = stream_agent(client, LEAD_EVAL_PROMPT, eval_input, ph_eval)
        track(f"Lead (Eval R{round_num + 1})", in_tok, out_tok)

        verdict = extract_verdict(lead_eval)
        if verdict == "UNKNOWN":
            st.markdown(
                '<div class="verdict-unknown">Verdict missing — retrying with stricter format</div>',
                unsafe_allow_html=True,
            )
            emit(events, kind="warning", message="VERDICT missing; retry", phase="Phase3")
            ph_eval2 = st.empty()
            lead_eval, in_tok2, out_tok2 = stream_agent(
                client,
                LEAD_EVAL_PROMPT,
                eval_input
                + "\n\nREMINDER: Output exactly one line: VERDICT: PROCEED or VERDICT: REFINE.",
                ph_eval2,
            )
            track(f"Lead (Eval retry R{round_num + 1})", in_tok2, out_tok2)
            in_tok, out_tok = in_tok + in_tok2, out_tok + out_tok2
            verdict = extract_verdict(lead_eval)
        if verdict == "UNKNOWN":
            verdict = "REFINE"
            emit(events, kind="warning", message="Falling back to REFINE", phase="Phase3")

        scores_df = parse_scores(lead_eval)
        if scores_df is not None:
            st.markdown("**Scoring matrix**")
            st.dataframe(style_scores(scores_df), use_container_width=True)

        if verdict == "PROCEED":
            st.markdown(
                '<div class="verdict-proceed">VERDICT: PROCEED — threshold met (best total ≥ 22/30)</div>',
                unsafe_allow_html=True,
            )
            best_output = lead_eval
            attribution.append(
                f"**Lead** → PROCEED (R{round_num + 1}, {in_tok + out_tok:,} tokens)"
            )
            emit(events, kind="phase_ended", message="PROCEED", phase="Phase3")
            break

        critique = extract_critique(lead_eval)
        st.markdown(
            '<div class="verdict-refine">VERDICT: REFINE</div>',
            unsafe_allow_html=True,
        )
        if critique:
            st.warning(critique)
        crit_snip = (critique[:120] + "…") if len(critique) > 120 else critique
        attribution.append(
            f"**Lead** → REFINE (R{round_num + 1})" + (f" — {crit_snip}" if crit_snip else "")
        )
        refinement_history.append(f"Round {round_num + 1} critique: {critique}")

        if round_num < MAX_ROUNDS - 1:
            st.markdown("*Refinement worker (targeted)*")
            ph_refine = st.empty()
            refine_input = (
                f"Original theme: {theme}\nLead critique:\n{critique}\n\nContext:\n{all_ideas}"
            )
            refined, in_tok_r, out_tok_r = stream_agent(
                client, REFINEMENT_SYSTEM, refine_input, ph_refine
            )
            track(f"Refinement R{round_num + 2}", in_tok_r, out_tok_r)
            attribution.append(f"**Refinement** ({in_tok_r + out_tok_r:,} tok)")
            all_ideas = (
                f"--- Wild (R1) ---\n{wild_output}\n\n"
                f"--- Success scratch (R1) ---\n{scratch_output}\n\n"
                f"--- Research (R1) ---\n{research_output}\n\n"
                f"--- Refined (R{round_num + 2}) ---\n{refined}"
            )
        else:
            best_output = lead_eval
        emit(events, kind="phase_ended", message="REFINE step done", phase="Phase3")

    if best_output is None:
        best_output = lead_eval

    st.markdown(
        '<div class="phase-header ph-4">Phase 4 — Tech stack, then pitch (sequential handoff)</div>',
        unsafe_allow_html=True,
    )
    st.caption("Pitch runs after tech so the deck matches the recommended stack.")
    emit(events, kind="phase_started", message="Tech then pitch", phase="Phase4")

    phase4_context = (
        f"Theme: {theme}\n\n"
        f"Winning idea evaluation:\n{best_output}\n\n"
        f"Refinement history:\n"
        + (
            "\n".join(refinement_history)
            if refinement_history
            else "No refinement — passed on first evaluation."
        )
    )

    ph_tech = st.empty()
    tech_output, tech_in, tech_out = stream_agent(
        client, TECH_STACK_PROMPT, phase4_context, ph_tech
    )
    track("Tech Stack", tech_in, tech_out)

    pitch_input = phase4_context + "\n\n--- Tech stack (use in demo script) ---\n" + tech_output
    ph_pitch = st.empty()
    pitch_output, pitch_in, pitch_out = stream_agent(client, PITCH_PROMPT, pitch_input, ph_pitch)
    track("Pitch", pitch_in, pitch_out)
    attribution.append(f"**Tech stack** ({tech_in + tech_out:,} tok)")
    attribution.append(f"**Pitch** (with tech context, {pitch_in + pitch_out:,} tok)")
    emit(events, kind="phase_ended", message="Phase 4 complete", phase="Phase4")

    if show_flow:
        with st.expander("Context → tech"):
            st.code(phase4_context, language=None)
        with st.expander("Tech → pitch"):
            st.code(pitch_input, language=None)

    st.markdown(
        '<div class="phase-header ph-5">Phase 5 — Attribution</div>',
        unsafe_allow_html=True,
    )
    st.markdown("### How this run was orchestrated")
    st.markdown('<div class="attr-box">', unsafe_allow_html=True)
    for i, item in enumerate(attribution, 1):
        st.markdown(f'<div class="attr-item">**{i}.** {item}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    in_tok_total = st.session_state.total_input_tokens
    out_tok_total = st.session_state.total_output_tokens
    calls = st.session_state.call_count
    cost = (in_tok_total / 1_000_000 * COST_PER_M_INPUT) + (
        out_tok_total / 1_000_000 * COST_PER_M_OUTPUT
    )
    st.success(
        f"Done — {calls} API calls · {in_tok_total + out_tok_total:,} tokens · ~${cost:.4f}"
    )
    emit(events, kind="run_completed", message="Run finished")
    render_workflow_timeline(events)
    render_stats()

if not (run_oneshot or run_agents):
    render_stats()
