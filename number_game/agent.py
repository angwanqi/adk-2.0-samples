import random
import re

from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.workflow import Workflow, node


MIN_NUM, MAX_NUM = 1, 100
MAX_TURNS = 8


guesser_agent = LlmAgent(
    name="guesser_agent",
    model="gemini-2.5-flash",
    instruction=f"""You are playing a guessing game. The hidden number is between {MIN_NUM} and {MAX_NUM}.
    You will be told your prior guesses and whether each was too high or too low.
    Use binary search: pick the midpoint of the remaining range.
    Output ONLY a single integer (your guess), nothing else.""",
)


def _extract_int(text: str) -> int | None:
    m = re.search(r"-?\d+", text)
    return int(m.group()) if m else None


async def check_guess(node_input: dict):
    g, s = node_input["guess"], node_input["secret"]
    if g == s:
        verdict = "correct"
    elif g < s:
        verdict = "too low"
    else:
        verdict = "too high"
    yield {"guess": g, "verdict": verdict}


@node(rerun_on_resume=True)
async def game_workflow(ctx: Context, node_input):
    secret = random.randint(MIN_NUM, MAX_NUM)
    ctx.state["secret"] = secret
    history: list[dict] = []
    log: list[str] = [f"🎲 Secret picked between {MIN_NUM} and {MAX_NUM}. Agent will guess."]

    for turn in range(1, MAX_TURNS + 1):
        if not history:
            prompt = f"Make your first guess between {MIN_NUM} and {MAX_NUM}."
        else:
            lines = [f"  guess {i+1}: {h['guess']} → {h['verdict']}" for i, h in enumerate(history)]
            prompt = (
                "Prior guesses:\n" + "\n".join(lines) +
                "\n\nMake your next guess. Output only the number."
            )

        guess_content = await ctx.run_node(guesser_agent, prompt)
        guess_text = guess_content.parts[0].text if hasattr(guess_content, "parts") else str(guess_content)
        guess = _extract_int(guess_text)
        if guess is None:
            log.append(f"⚠ Turn {turn}: guesser returned non-numeric output {guess_text!r}. Aborting.")
            yield "\n".join(log)
            return

        result = await ctx.run_node(check_guess, {"guess": guess, "secret": secret})
        history.append(result)
        ctx.state["history"] = history
        log.append(f"Turn {turn}: guessed {guess} → {result['verdict']}")

        if result["verdict"] == "correct":
            log.append(f"\n✓ Got it in {turn} turn(s)! Secret was {secret}.")
            yield "\n".join(log)
            return

    log.append(f"\n✗ Out of turns. Secret was {secret}. Guesses: {[h['guess'] for h in history]}")
    yield "\n".join(log)


root_agent = Workflow(
    name="number_game",
    edges=[("START", game_workflow)],
)
