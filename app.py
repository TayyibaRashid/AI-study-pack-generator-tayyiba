"""AI Study Pack Generator with a five-stage Groq workflow.

Colab prototype: set APP_UI=gradio, then run this file.
Streamlit deployment: leave APP_UI unset and use `streamlit run app.py`.
"""

import os
import time
import hmac
import json
from typing import Callable

import gradio as gr
import streamlit as st
from groq import (
    Groq,
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    RateLimitError,
)


MODEL = "openai/gpt-oss-20b"

STAGES = [
    ("planning", "Plan the learning path", 900),
    ("content", "Write the study material", 1800),
    ("assessment", "Create practice and answers", 1300),
    ("review", "Review alignment and clarity", 900),
    ("refinement", "Refine the final study pack", 2600),
]


class WorkflowFailure(Exception):
    """An error that keeps successful earlier stages available for retry."""

    def __init__(self, stage_id, message, context):
        super().__init__(message)
        self.stage_id = stage_id
        self.context = context


def get_secret(name):
    """Read a secret from environment variables or Streamlit secrets."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def make_request(topic, subject, level, goal, hours_per_week, language, quiz_count):
    topic = (topic or "").strip()
    subject = (subject or "").strip()
    if not topic:
        raise ValueError("Enter a topic you want to study.")
    if not subject:
        raise ValueError("Enter a subject area.")
    if len(topic) > 120:
        raise ValueError("Keep the topic under 120 characters.")
    if not 0.5 <= float(hours_per_week) <= 40:
        raise ValueError("Study time must be between 0.5 and 40 hours per week.")
    return {
        "subject": subject,
        "topic": topic,
        "learner_level": level,
        "learning_goal": (goal or "").strip()[:800]
        or "Build a solid understanding of this topic",
        "study_hours_per_week": float(hours_per_week),
        "language": language,
        "quiz_question_count": int(quiz_count),
    }


STAGE_INSTRUCTIONS = {
    "planning": """STAGE 1 — PLANNING
Act as an instructional designer. Create a concise blueprint for the study pack.
List 3–5 measurable objectives, prerequisite knowledge, the concept sequence,
likely misconceptions, and a short session plan that fits the learner's weekly
time. Do not write the full lesson or quiz yet. Use the learner profile below.""",
    "content": """STAGE 2 — CONTENT GENERATION
Use the learner profile and planning blueprint passed below. Draft the study
material only: a clear topic overview, step-by-step explanations, worked examples,
and a short glossary. Match the requested level and language. Do not create the
quiz or answer key in this stage. Flag any point that depends on uncertain facts.""",
    "assessment": """STAGE 3 — ASSESSMENT GENERATION
Use the learner profile, blueprint, and draft content passed below. Create exactly
the requested number of questions. Mix recall, understanding, and application
questions where appropriate. Place all answers and short explanations after the
questions in a separate answer-key section. Map questions to the learning objectives.""",
    "review": """STAGE 4 — REVIEW
Review the blueprint, draft content, and assessment passed below for: level fit,
coverage of objectives, internal consistency, clarity, quiz count, answer-key
alignment, workload realism, and unsupported factual claims. You cannot browse or
independently verify facts, so flag claims that need checking instead of saying
they are verified. Return a short report beginning with exactly 'Verdict: PASS'
or 'Verdict: REVISE', followed by specific issues and concrete fixes. Do not rewrite
the entire pack in this stage.""",
    "refinement": """STAGE 5 — REFINEMENT AND FINAL ASSEMBLY
Create the complete final study pack using all prior context and the review report.
Apply the reviewer's concrete fixes. Keep the quiz and answer key in separate
sections, include the objectives, explanations, examples, glossary, and a realistic
study schedule. Preserve the requested quiz count and learner level. Add further
learning resources only when you know the exact resource name; include a URL only
when confident it is correct. Do not claim that the review independently verified
facts or that this pack guarantees mastery. Return only the polished final pack in
readable Markdown.""",
}


def context_for_stage(stage_id, request, artifacts):
    needed = {
        "planning": [],
        "content": ["planning"],
        "assessment": ["planning", "content"],
        "review": ["planning", "content", "assessment"],
        "refinement": ["planning", "content", "assessment", "review"],
    }[stage_id]
    parts = ["LEARNER PROFILE\n" + json.dumps(request, ensure_ascii=False, indent=2)]
    for key in needed:
        if key in artifacts:
            parts.append(f"PREVIOUS STAGE — {key.upper()}\n{artifacts[key]}")
    return "\n\n---\n\n".join(parts)


def friendly_api_error(exc):
    if isinstance(exc, AuthenticationError):
        return "Groq rejected the API key. Check the GROQ_API_KEY secret."
    if isinstance(exc, RateLimitError):
        return "Groq rate limit reached. Wait before retrying; completed stages are saved."
    if isinstance(exc, APIConnectionError):
        return "Could not connect to Groq after a retry. Check the connection and retry."
    if isinstance(exc, APIStatusError):
        return f"Groq returned HTTP {exc.status_code}. Completed stages are saved for retry."
    return "An unexpected error stopped this stage. Completed stages are saved for retry."


def call_stage(client, stage_id, request, artifacts, token_limit):
    messages = [
        {
            "role": "system",
            "content": (
                "You are one stage in a careful educational content workflow. "
                "Follow the stage instructions, use only the supplied learner context, "
                "adapt to the learner, and do not invent citations or resources."
            ),
        },
        {
            "role": "user",
            "content": (
                STAGE_INSTRUCTIONS[stage_id]
                + "\n\nCONTEXT PASSED INTO THIS STAGE\n"
                + context_for_stage(stage_id, request, artifacts)
            ),
        },
    ]

    # Retry only connection/server failures once. Do not repeat rate-limited calls.
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_completion_tokens=token_limit,
            )
            text = response.choices[0].message.content
            if not text or not text.strip():
                raise RuntimeError("The model returned an empty result.")
            return text.strip()
        except APIConnectionError:
            if attempt == 0:
                time.sleep(1)
                continue
            raise
        except APIStatusError as exc:
            if exc.status_code >= 500 and attempt == 0:
                time.sleep(1)
                continue
            raise


def run_workflow(request, context=None, on_update: Callable | None = None):
    """Run stages in order, pass artifacts forward, and retain partial results."""
    if context is None or context.get("request") != request:
        context = {"request": request, "artifacts": {}, "last_error": None}
    context.setdefault("artifacts", {})
    context["last_error"] = None

    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        raise WorkflowFailure(
            "planning",
            "GROQ_API_KEY is missing. Add it to Colab Secrets or Streamlit app secrets.",
            context,
        )

    try:
        client = Groq(api_key=api_key, max_retries=0)
    except Exception as exc:
        context["last_error"] = {"stage": "planning", "message": "Could not initialize the Groq client."}
        raise WorkflowFailure("planning", context["last_error"]["message"], context) from exc
    total = len(STAGES)
    for index, (stage_id, title, token_limit) in enumerate(STAGES, start=1):
        if stage_id in context["artifacts"]:
            if on_update:
                on_update(index, total, stage_id, "skipped", title, context)
            continue

        if on_update:
            on_update(index, total, stage_id, "running", title, context)
        try:
            context["artifacts"][stage_id] = call_stage(
                client, stage_id, request, context["artifacts"], token_limit
            )
        except Exception as exc:
            message = friendly_api_error(exc)
            if isinstance(exc, RuntimeError) and str(exc):
                message = str(exc)
            context["last_error"] = {"stage": stage_id, "message": message}
            if on_update:
                on_update(index, total, stage_id, "error", title, context)
            raise WorkflowFailure(stage_id, message, context) from exc

        if on_update:
            on_update(index, total, stage_id, "done", title, context)

    context["last_error"] = None
    return context


def workflow_summary(context):
    artifacts = context.get("artifacts", {})
    return [
        {"stage": title, "status": "complete" if stage_id in artifacts else "not complete"}
        for stage_id, title, _ in STAGES
    ]


def generate_for_gradio(topic, subject, level, goal, hours, language, quiz_count,
                        progress=gr.Progress()):
    try:
        request = make_request(topic, subject, level, goal, hours, language, quiz_count)

        def update(index, total, stage_id, state, title, context):
            progress(index / total, desc=f"{title}: {state}")

        context = run_workflow(request, on_update=update)
        return context["artifacts"]["refinement"], workflow_summary(context)
    except (ValueError, WorkflowFailure) as exc:
        raise gr.Error(str(exc)) from exc


def launch_gradio():
    app_password = get_secret("APP_PASSWORD")
    if not app_password:
        raise RuntimeError("Set APP_PASSWORD in the Colab setup cell before launching Gradio.")

    with gr.Blocks(title="AI Study Pack Generator", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 📚 AI Study Pack Generator\n"
            "A five-stage workflow plans, writes, assesses, reviews, and refines your pack."
        )
        with gr.Row():
            with gr.Column():
                topic = gr.Textbox(label="Topic", placeholder="e.g., Fractions")
                subject = gr.Textbox(label="Subject", placeholder="e.g., Mathematics")
                level = gr.Dropdown(
                    ["Middle school", "High school", "College", "Adult learner", "Other"],
                    value="High school", label="Learner level",
                )
                goal = gr.Textbox(label="Learning goal (optional)", lines=2)
                hours = gr.Slider(0.5, 40, value=4, step=0.5, label="Study hours per week")
                language = gr.Dropdown(
                    ["English", "Arabic", "Spanish", "French", "Other"],
                    value="English", label="Pack language",
                )
                quiz_count = gr.Slider(3, 15, value=8, step=1, label="Quiz questions")
                create = gr.Button("Create study pack", variant="primary")
            with gr.Column():
                output = gr.Markdown(label="Final study pack")
                trace = gr.JSON(label="Workflow stage status")

        create.click(
            fn=generate_for_gradio,
            inputs=[topic, subject, level, goal, hours, language, quiz_count],
            outputs=[output, trace],
        )

    demo.launch(share=True, auth=("learner", app_password), debug=True)


def check_streamlit_password():
    app_password = get_secret("APP_PASSWORD")
    if not app_password:
        st.error("The app owner needs to add APP_PASSWORD to the app's secrets.")
        st.stop()

    if st.session_state.get("authenticated", False):
        return

    st.subheader("App sign-in")
    with st.form("login_form"):
        entered = st.text_input("App password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if hmac.compare_digest(entered, app_password):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("That password did not match.")
    st.stop()


def display_workflow(context):
    artifacts = context.get("artifacts", {})
    for index, (stage_id, title, _) in enumerate(STAGES, start=1):
        if stage_id in artifacts:
            with st.expander(f"Stage {index}: {title} — complete", expanded=False):
                st.markdown(artifacts[stage_id])
    if context.get("last_error"):
        error = context["last_error"]
        st.warning(
            f"Workflow stopped at **{error['stage']}**: {error['message']} "
            "Earlier stage results are saved. Use Retry to continue from the first unfinished stage."
        )
    final_pack = artifacts.get("refinement")
    if final_pack:
        st.markdown("## Your refined study pack")
        st.markdown(final_pack)
        st.download_button(
            "Download final study pack (.md)",
            data=final_pack,
            file_name="study_pack.md",
            mime="text/markdown",
        )


def execute_streamlit_workflow(request, context=None):
    progress = st.progress(0, text="Preparing workflow...")
    with st.status("Running the study-pack workflow", expanded=True) as status:
        def update(index, total, stage_id, state, title, current_context):
            if state == "running":
                progress.progress((index - 1) / total, text=f"Stage {index} of {total}: {title}")
                status.write(f"⏳ Stage {index}: {title}")
            elif state == "done":
                progress.progress(index / total, text=f"Completed: {title}")
                status.write(f"✅ Stage {index}: complete")
            elif state == "error":
                status.write(f"⚠️ Stage {index}: stopped")

        try:
            completed = run_workflow(request, context=context, on_update=update)
            st.session_state["workflow_context"] = completed
            status.update(label="All five stages completed", state="complete", expanded=False)
            progress.progress(1.0, text="Study pack is ready")
        except WorkflowFailure as exc:
            st.session_state["workflow_context"] = exc.context
            status.update(label="Workflow paused with saved progress", state="error", expanded=True)
            progress.empty()


def run_streamlit():
    st.set_page_config(page_title="AI Study Pack Generator", page_icon="📚", layout="wide")
    st.title("📚 AI Study Pack Generator")
    st.caption("Plan → Generate → Assess → Review → Refine")
    check_streamlit_password()

    with st.form("study_pack_form"):
        topic = st.text_input("Topic", placeholder="For example: fractions")
        subject = st.text_input("Subject", placeholder="For example: mathematics")
        level = st.selectbox(
            "Learner level",
            ["Middle school", "High school", "College", "Adult learner", "Other"],
        )
        goal = st.text_area(
            "Learning goal (optional)",
            placeholder="For example: add fractions with unlike denominators",
        )
        hours = st.number_input(
            "Study hours per week", min_value=0.5, max_value=40.0, value=4.0, step=0.5
        )
        language = st.selectbox(
            "Pack language", ["English", "Arabic", "Spanish", "French", "Other"]
        )
        quiz_count = st.slider("Number of quiz questions", 3, 15, 8)
        submitted = st.form_submit_button("Generate study pack", type="primary")

    if submitted:
        try:
            request = make_request(topic, subject, level, goal, hours, language, quiz_count)
            st.session_state["workflow_context"] = {
                "request": request, "artifacts": {}, "last_error": None
            }
            execute_streamlit_workflow(request)
        except ValueError as exc:
            st.error(str(exc))

    context = st.session_state.get("workflow_context")
    if context:
        if context.get("last_error") and st.button("Retry from saved progress"):
            execute_streamlit_workflow(context["request"], context=context)
            context = st.session_state.get("workflow_context", context)
        display_workflow(context)


if os.environ.get("APP_UI", "streamlit").lower() == "gradio":
    launch_gradio()
else:
    run_streamlit()
