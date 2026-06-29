from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.events.request_input import RequestInput
from google.adk.workflow import Workflow
from google.genai.types import UserContent
from pydantic import BaseModel


class ActivitiesList(BaseModel):
    """Itinerary should be a list of dictionaries for each activity. Each
    activity has a name and a description"""

    itinerary: list[dict[str, str]]


concierge_agent = LlmAgent(
    name="concierge_agent",
    model="gemini-2.5-flash",
    instruction="""
        You are the concierge agent as part of a larger workflow. You receive
        the user's inputs as the conversation message and return a list of
        activities in accordance with those inputs. The input needs to contain
        at LEAST a place. If there is no place given, then re-prompt the user
        for their desired place specifically.

        If the user gives you more details about themselves then take those into
        account when compiling a list of activities to do for the user.
    """,
    output_schema=ActivitiesList,
)


async def initial_prompt(ctx: Context):
    """Gives the user the initial prompt that faces the user."""
    input_message = """
        This is an interactive concierge workflow tasked with making you a great
        itinerary for you in your city of choice. If you give some details about
        yourself or what you are generally looking for I can better personalize
        your itinerary.
        For example, input your:
            City (Required),
            Age,
            Hobby,
            Example of attraction you liked
    """
    yield RequestInput(message=input_message, response_schema=str)


async def get_user_feedback(node_input: ActivitiesList):
    """Retrieves the user's thoughts on the agents initial itinerary."""
    message = f"""
        Here is your recommended base itinerary:\n{node_input}\n\n
        Which of these items appeal to you (if any)?
        """

    yield RequestInput(
        message=message,
        payload=node_input,
        response_schema=str,
    )


_EXIT_WORDS = ("done", "exit", "stop", "quit", "no thanks", "that's all", "thats all", "perfect", "looks good")


async def process_feedback(ctx: Context, node_input: str):
    lower = node_input.lower().strip()
    ctx.route = "done" if any(w in lower for w in _EXIT_WORDS) else "refine"
    yield UserContent(f"Feedback: {node_input}.")


async def farewell(node_input):
    yield UserContent("Enjoy your trip!")


root_agent = Workflow(
    name="root_agent",
    rerun_on_resume=True,
    edges=[
        (
            "START",
            initial_prompt,
            concierge_agent,
            get_user_feedback,
            process_feedback,
            {"refine": concierge_agent, "done": farewell},
        ),
    ],
)
