"""Exercise 3: Self-reflection prompt for improving a summary."""

import json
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
        temperature=0.2,
    )
    return response.output_text.strip()


def improve_summary(source_text: str) -> Dict[str, str]:
    draft_prompt = """
Summarize the source in 3-4 sentences for a college student. Preserve the
main claim, two important supporting details, and any limitation. Do not add
facts that are absent from the source.
""".strip()
    draft_fallback = (
        "The passage explains that clear prompts improve the quality of AI outputs. "
        "It emphasizes defining the task, audience, format, and constraints. "
        "It also recommends reviewing the first answer and revising the prompt when the result is vague."
    )
    draft = call_model(draft_prompt, source_text, draft_fallback)

    reflection_prompt = """
Critique the draft summary against the source. Check accuracy, completeness,
clarity, redundancy, and unsupported claims. Return valid JSON with keys:
strengths, weaknesses, and revision_plan. Keep each value concise.
""".strip()
    reflection_fallback = json.dumps({
        "strengths": ["Accurately states the main idea", "Includes practical details"],
        "weaknesses": ["Could mention the importance of specifying output format"],
        "revision_plan": ["Add the missing detail", "Keep the concise tone", "Avoid adding new claims"],
    })
    reflection = call_model(reflection_prompt, f"SOURCE:\n{source_text}\n\nDRAFT:\n{draft}", reflection_fallback)

    revision_prompt = """
Rewrite the draft using the critique. Produce only a polished 3-4 sentence
summary. Keep it faithful to the source, direct, and appropriate for a college
student. Do not mention the critique or the revision process.
""".strip()
    revision_fallback = (
        "The passage explains that effective prompts improve the quality and usefulness of AI outputs. "
        "A strong prompt defines the task, audience, desired format, and relevant constraints. "
        "It also recommends reviewing the first response and revising the prompt when the result is vague, incomplete, or misaligned."
    )
    revised = call_model(revision_prompt, f"SOURCE:\n{source_text}\n\nDRAFT:\n{draft}\n\nCRITIQUE:\n{reflection}", revision_fallback)
    return {"draft": draft, "reflection": reflection, "revised": revised}


if __name__ == "__main__":
    source = (
        "Good prompts give an AI a clear task, identify the intended audience, specify the desired output "
        "format, and include constraints. Reviewing the first answer helps the user notice missing details, "
        "vague wording, or unsupported claims. Revising the prompt can make the next answer more accurate and useful."
    )
    result = improve_summary(source)
    print("SOURCE:\n", source)
    print("\nINITIAL SUMMARY:\n", result["draft"])
    print("\nSELF-REFLECTION:\n", result["reflection"])
    print("\nIMPROVED SUMMARY:\n", result["revised"])
