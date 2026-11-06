"""Prompt templates shared by the substep SFT experiments."""

MATH_EXACT_PROMPT_TEMPLATE = (
    "You are a math expert. I am going to give you a math Problem that you need to solve. "
    "When you respond, respond only with the Solution, thinking step by step. At the end of the Solution, "
    'when you give your final answer, write it in the form "Final Answer: The final answer is $\\boxed{{answer}}$. '
    'I hope it is correct."\n\nProblem:\n{problem}\n\nSolution:'
)


def exact_math_prompt(problem: str) -> str:
    return MATH_EXACT_PROMPT_TEMPLATE.format(problem=problem.strip())
