from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.events.request_input import RequestInput
from google.adk.workflow import Workflow
from google.genai import types


async def capture_query(ctx: Context, node_input):
    text = node_input.parts[0].text if hasattr(node_input, "parts") and node_input.parts else str(node_input)
    ctx.state["user_query"] = text
    yield node_input


classifier = LlmAgent(
    name="classifier",
    model="gemini-2.5-flash",
    instruction="""Classify the user message into "BUG", "CUSTOMER_SUPPORT", or "LOGISTICS".
    Reply with ONLY the category name in uppercase, nothing else.""",
)


async def router(ctx: Context, node_input):
    text = node_input if isinstance(node_input, str) else node_input.parts[0].text
    ctx.route = text.split(",")[0].strip().upper()
    yield ctx.state["user_query"]


bug_drafter = LlmAgent(
    name="bug_drafter",
    model="gemini-2.5-flash",
    instruction="""Draft a reply to a bug report. Include:
    - Brief acknowledgement
    - One-sentence summary of the issue
    - Ticket ID BUG-#### (random 4-digit)
    - Sign off as "Engineering Triage"
    Output ONLY the draft text, nothing else.""",
)


customer_support_drafter = LlmAgent(
    name="customer_support_drafter",
    model="gemini-2.5-flash",
    instruction="""Draft a reply to a customer support question. Include:
    - Brief acknowledgement
    - Ticket ID CS-#### (random 4-digit)
    - Sign off as "Customer Support Team"
    Output ONLY the draft text.""",
)


logistics_drafter = LlmAgent(
    name="logistics_drafter",
    model="gemini-2.5-flash",
    instruction="""Draft a reply to a logistics question. Include:
    - Brief acknowledgement
    - Reference LOG-#### (random 4-digit)
    - Sign off as "Logistics Team"
    Output ONLY the draft text.""",
)


async def human_approval(ctx: Context, node_input):
    """Pauses the workflow and asks a human reviewer to approve/edit/reject the draft."""
    draft = node_input if isinstance(node_input, str) else node_input.parts[0].text
    ctx.state["draft"] = draft
    yield RequestInput(
        message=(
            "Please review this draft reply to the customer:\n\n"
            f"---\n{draft}\n---\n\n"
            "Reply with one of:\n"
            "  APPROVE  — send as-is\n"
            "  REJECT   — escalate to a senior agent, don't send\n"
            "  (anything else) — your edit notes; the draft will be revised"
        ),
        response_schema=str,
    )


async def review_router(ctx: Context, node_input):
    """Routes based on the reviewer's response."""
    response = (node_input if isinstance(node_input, str) else node_input.parts[0].text).strip()
    upper = response.upper()
    if upper == "APPROVE":
        ctx.route = "APPROVE"
        yield ctx.state["draft"]
    elif upper == "REJECT":
        ctx.route = "REJECT"
        yield ctx.state["user_query"]
    else:
        ctx.route = "EDIT"
        yield f"Original draft:\n{ctx.state['draft']}\n\nReviewer feedback: {response}"


reviser = LlmAgent(
    name="reviser",
    model="gemini-2.5-flash",
    instruction="""You are given an original draft reply and a reviewer's feedback.
    Produce a revised reply that incorporates the feedback.
    Output ONLY the revised reply.""",
)


async def send_approved(node_input):
    text = node_input if isinstance(node_input, str) else node_input.parts[0].text
    yield types.ModelContent(f"✓ Sent to customer:\n\n{text}")


async def escalate(node_input):
    query = node_input if isinstance(node_input, str) else node_input.parts[0].text
    yield types.ModelContent(
        f"⚠ Escalated to a senior agent. No auto-reply was sent.\n\nOriginal query:\n{query}"
    )


root_agent = Workflow(
    name="support_with_human_review",
    rerun_on_resume=True,
    edges=[
        ("START", capture_query, classifier, router, {
            "BUG": bug_drafter,
            "CUSTOMER_SUPPORT": customer_support_drafter,
            "LOGISTICS": logistics_drafter,
        }),
        ((bug_drafter, customer_support_drafter, logistics_drafter), human_approval),
        (human_approval, review_router, {
            "APPROVE": send_approved,
            "EDIT": reviser,
            "REJECT": escalate,
        }),
        (reviser, send_approved),
    ],
)
