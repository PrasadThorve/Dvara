"""Dvara quickstart: make one real call per provider and look at the traces.

Needs real API keys in the environment (never put keys in code):

    export OPENAI_API_KEY=...       # optional
    export ANTHROPIC_API_KEY=...    # optional
    uv run python examples/quickstart.py

Providers without a key (or without their package installed) are skipped.
Each call uses a small, cheap model and a tiny max token count.
"""

from __future__ import annotations

import os

import dvara

METADATA = {"example": "quickstart"}
PROMPT = "Say hello in exactly five words."


def run_openai() -> bool:
    """Make one traced OpenAI call. Returns False if skipped."""
    if not os.environ.get("OPENAI_API_KEY"):
        print("- OpenAI: skipped (OPENAI_API_KEY not set)")
        return False
    try:
        from openai import OpenAI
    except ImportError:
        print('- OpenAI: skipped (pip install "dvara-ai[openai]")')
        return False

    client = dvara.wrap(OpenAI(), metadata=METADATA)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=20,
        messages=[{"role": "user", "content": PROMPT}],
    )
    print(f"- OpenAI ({response.model}): {response.choices[0].message.content}")
    return True


def run_anthropic() -> bool:
    """Make one traced Anthropic call. Returns False if skipped."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("- Anthropic: skipped (ANTHROPIC_API_KEY not set)")
        return False
    try:
        from anthropic import Anthropic
    except ImportError:
        print('- Anthropic: skipped (pip install "dvara-ai[anthropic]")')
        return False

    client = dvara.wrap(Anthropic(), metadata=METADATA)
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=50,
        messages=[{"role": "user", "content": PROMPT}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    print(f"- Anthropic ({response.model}): {text}")
    return True


def main() -> int:
    """Run the example."""
    print("Calling providers...")
    ran = [run_openai(), run_anthropic()]
    if not any(ran):
        print("\nNo API keys found. Set OPENAI_API_KEY and/or ANTHROPIC_API_KEY and run again.")
        return 0

    print("\nRecorded traces:")
    for trace in dvara.get_traces(limit=sum(ran)):
        cost = "unknown" if trace["cost_usd"] is None else f"${trace['cost_usd']:.6f}"
        print(
            f"- {trace['model']}: {trace['input_tokens']} in / {trace['output_tokens']} out, "
            f"{cost}, {trace['latency_ms']:.0f} ms, {trace['status']}"
        )
    print("\nNext: run `dvara logs`, `dvara stats` or `dvara ui`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
