from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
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
    If the message applies to more than one category, reply with a comma-separated list.
    Reply with ONLY the category name(s) in uppercase, nothing else.
    """,
)


async def router(ctx: Context, node_input):
    text = node_input if isinstance(node_input, str) else node_input.parts[0].text
    ctx.route = text.split(",")[0].strip().upper()
    yield ctx.state["user_query"]


bug_handler = LlmAgent(
    name="bug_handler",
    model="gemini-2.5-flash",
    instruction="""The user is reporting a bug. Briefly acknowledge their issue, summarize what
    they reported in one sentence, and tell them the report has been logged with ID BUG-####
    (random 4-digit) and will be passed to a human engineer for review. Do NOT ask any
    clarifying questions. Sign off as "Engineering Triage".""",
)


customer_support_handler = LlmAgent(
    name="customer_support_handler",
    model="gemini-2.5-flash",
    instruction="""The user has a customer support question. Briefly acknowledge their request,
    summarize it in one sentence, and tell them ticket CS-#### (random 4-digit) has been
    opened and a human support agent will follow up shortly. Do NOT ask any clarifying
    questions or attempt to answer the question yourself. Sign off as "Customer Support Team".""",
)


logistics_handler = LlmAgent(
    name="logistics_handler",
    model="gemini-2.5-flash",
    instruction="""The user has a logistics question (shipping, delivery, returns, exchanges).
    Briefly acknowledge their request, summarize it in one sentence, and tell them reference
    LOG-#### (random 4-digit) has been created and a human logistics agent will follow up
    shortly. Do NOT ask any clarifying questions. Sign off as "Logistics Team".""",
)


root_agent = Workflow(
    name="routing_workflow",
    edges=[
        ("START", capture_query, classifier, router, {
            "BUG": bug_handler,
            "CUSTOMER_SUPPORT": customer_support_handler,
            "LOGISTICS": logistics_handler,
        }),
    ],
)
