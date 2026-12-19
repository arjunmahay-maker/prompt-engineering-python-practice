"""Exercise 1: Prompt chaining for a customer-support AI.

The chain uses three focused prompts: classify the request, draft a response,
and run a quality check. Set OPENAI_API_KEY to use the OpenAI API; otherwise,
the script runs with a deterministic demo fallback.
"""

import json
import os
from typing import Dict


def call_model(system_prompt: str, user_prompt: str, fallback: str) -> str:
    """Call OpenAI when configured, otherwise return a reproducible demo result."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return fallback

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        instructions=system_prompt,
        input=user_prompt,
        temperature=0.2,
    )
    return response.output_text.strip()


def run_support_chain(customer_message: str) -> Dict[str, str]:
    classification_prompt = """
Classify the customer message into exactly one category: billing, technical,
account, shipping, or other. Return valid JSON with keys category, urgency,
and reason. Urgency must be low, medium, or high.
""".strip()
    classification_fallback = json.dumps({
        "category": "technical",
        "urgency": "medium",
        "reason": "The customer cannot access a feature after an update."
    })
    classification = call_model(classification_prompt, customer_message, classification_fallback)

    response_prompt = """
You are a helpful customer-support agent. Write a concise response to the
customer using the classification below. Acknowledge the issue, give two
practical troubleshooting steps, and state when the customer should contact
support again. Do not invent refunds, policies, or account-specific facts.
""".strip()
    response_input = f"Customer message: {customer_message}\nClassification: {classification}"
    response_fallback = (
        "I’m sorry the feature stopped working after the update. Please sign out and back in, "
        "then restart the app and check whether the latest version is installed. If the issue "
        "continues, reply with your device type and app version so support can investigate further."
    )
    draft = call_model(response_prompt, response_input, response_fallback)

    review_prompt = """
Review the draft for empathy, clarity, unsupported promises, and actionable
steps. Return valid JSON with keys pass, issue, and revised_response. Keep the
revised response under 70 words. Set pass to true only if no meaningful issue
is found.
""".strip()
    review_input = f"Original message: {customer_message}\nDraft response: {draft}"
    review_fallback = json.dumps({
        "pass": True,
        "issue": "No major issue found.",
        "revised_response": draft,
    })
    review = call_model(review_prompt, review_input, review_fallback)

    return {"classification": classification, "draft": draft, "review": review}


if __name__ == "__main__":
    message = "After yesterday's update, the mobile app closes whenever I try to upload a receipt."
    result = run_support_chain(message)
    print("CUSTOMER:", message)
    print("\nSTEP 1 - CLASSIFICATION:\n", result["classification"])
    print("\nSTEP 2 - DRAFT RESPONSE:\n", result["draft"])
    print("\nSTEP 3 - QUALITY REVIEW:\n", result["review"])
