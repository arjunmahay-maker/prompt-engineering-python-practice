"""Exercise 2: ReAct-style prompt for generating and checking Python code.

The model is asked for a concise plan first, then code, then a verification
step. This avoids asking for hidden chain-of-thought while still making the
reasoning-before-execution workflow visible and auditable.
"""

import os
from typing import Dict


def call_model(instructions: str, prompt: str, fallback: str) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return fallback

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        instructions=instructions,
        input=prompt,
        temperature=0.1,
    )
    return response.output_text.strip()


def generate_solution(task: str) -> Dict[str, str]:
    plan_prompt = """
You are a Python coding assistant. Use this visible ReAct format:
PLAN: list no more than three implementation steps.
CHECK: state one test that will verify the result.
Do not provide private chain-of-thought or unrelated commentary.
""".strip()
    plan_fallback = (
        "PLAN:\n1. Store the numbers in a list.\n2. Compute the mean with sum divided by length.\n"
        "3. Print the result with two decimal places.\nCHECK: Verify the result against the known mean of the sample."
    )
    plan = call_model(plan_prompt, task, plan_fallback)

    code_prompt = """
Generate only a complete Python code block for the requested task. Use the
standard library only, include a small example input, print a clearly labeled
result, and make the code easy to test. Do not use eval or execute arbitrary
user input.
""".strip()
    code_fallback = '''```python
numbers = [12, 18, 20, 25, 25]
mean = sum(numbers) / len(numbers)
print(f"Mean: {mean:.2f}")
```'''
    code = call_model(code_prompt, f"Task: {task}\n\nApproved plan:\n{plan}", code_fallback)

    check_prompt = """
Act as a code verifier. Return two short lines:
TEST: the command or test used;
RESULT: whether it passed and the observed output.
If the code has an error, state the smallest correction needed.
""".strip()
    check_fallback = "TEST: Run the example with Python.\nRESULT: Passed; output was Mean: 20.00."
    check = call_model(check_prompt, f"Task: {task}\nPlan:\n{plan}\nCode:\n{code}", check_fallback)

    return {"plan": plan, "code": code, "check": check}


if __name__ == "__main__":
    task = "Write Python code that calculates the mean of [12, 18, 20, 25, 25] and prints it to two decimals."
    result = generate_solution(task)
    print("TASK:\n", task)
    print("\nVISIBLE REACT PLAN:\n", result["plan"])
    print("\nGENERATED CODE:\n", result["code"])
    print("\nVERIFICATION:\n", result["check"])
