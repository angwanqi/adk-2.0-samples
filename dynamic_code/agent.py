import ast

from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.workflow import Workflow, node


coder_agent = LlmAgent(
    name="coder_agent",
    model="gemini-2.5-flash",
    instruction="""You are a Python coder. Given a user request, write Python code that satisfies it.
    Output ONLY the code. Do not wrap it in markdown fences. Do not add explanations.""",
)


fixer_agent = LlmAgent(
    name="fixer_agent",
    model="gemini-2.5-flash",
    instruction="""You are given Python code that has issues, plus the list of issues.
    Produce a corrected version that addresses all the issues.
    Output ONLY the corrected code. Do not wrap it in markdown fences. Do not add explanations.""",
)


def _coerce_text(x) -> str:
    if isinstance(x, str):
        return x
    if hasattr(x, "parts") and x.parts:
        return x.parts[0].text or ""
    if isinstance(x, dict) and "code" in x:
        return x["code"]
    return str(x)


def _strip_fences(code: str) -> str:
    s = code.strip()
    if s.startswith("```"):
        lines = s.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines)
    return s


async def compile_lint_check(node_input):
    code = _strip_fences(_coerce_text(node_input))
    findings = []
    try:
        ast.parse(code)
    except SyntaxError as e:
        findings.append(f"SyntaxError at line {e.lineno}, col {e.offset}: {e.msg}")
    yield {"findings": findings, "code": code}


@node(rerun_on_resume=True)
async def code_workflow(ctx: Context, node_input):
    user_request = _coerce_text(node_input)

    code = await ctx.run_node(coder_agent, user_request)
    check = await ctx.run_node(compile_lint_check, code)

    iteration = 0
    MAX_ITERS = 3
    while check["findings"] and iteration < MAX_ITERS:
        iteration += 1
        ctx.state["iteration"] = iteration
        ctx.state["findings"] = check["findings"]
        ctx.state["code"] = check["code"]

        fix_prompt = (
            f"Code:\n{check['code']}\n\n"
            f"Issues:\n" + "\n".join(f"- {f}" for f in check["findings"])
        )
        code = await ctx.run_node(fixer_agent, fix_prompt)
        check = await ctx.run_node(compile_lint_check, code)

    if check["findings"]:
        status = f"⚠ {len(check['findings'])} issue(s) remain after {iteration} fix iteration(s)."
    else:
        status = f"✓ Code passed lint check after {iteration} fix iteration(s)."

    yield f"{status}\n\n```python\n{check['code']}\n```"


root_agent = Workflow(
    name="dynamic_code_workflow",
    edges=[("START", code_workflow)],
)
