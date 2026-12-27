"""Three-prompt LangChain observability demo. No tracing decorators required."""
import os
import sys
import time
from dotenv import load_dotenv

# Load local settings before importing/constructing LangChain integrations.
load_dotenv(override=True)


def preflight():
    """Validate local tracing configuration without printing credentials."""
    required = ("OPENAI_API_KEY", "LANGCHAIN_API_KEY", "LANGCHAIN_PROJECT")
    missing = [key for key in required if not os.getenv(key) or os.getenv(key, "").startswith("replace_with")]
    if missing:
        raise RuntimeError("Missing/placeholder environment settings: " + ", ".join(missing))

    if os.getenv("LANGCHAIN_TRACING_V2", "").lower() != "true":
        raise RuntimeError("LANGCHAIN_TRACING_V2 must be true")
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        raise RuntimeError("LANGSMITH_TRACING must be true")
    if os.getenv("LANGSMITH_API_KEY") != os.getenv("LANGCHAIN_API_KEY"):
        raise RuntimeError("LANGSMITH_API_KEY and LANGCHAIN_API_KEY must match")
    if os.getenv("LANGSMITH_PROJECT") != os.getenv("LANGCHAIN_PROJECT"):
        raise RuntimeError("LANGSMITH_PROJECT and LANGCHAIN_PROJECT must match")
    if os.getenv("LANGCHAIN_PROJECT", "").lower() == "default":
        raise RuntimeError("Use a custom LANGCHAIN_PROJECT name")

    print("[PASS] Local tracing configuration enabled")
    print("[PASS] OpenAI and LangSmith keys present (values hidden)")
    print("[PASS] Project:", os.environ["LANGCHAIN_PROJECT"])
    print("[NOTE] Local checks do not prove remote trace delivery.")

def main():
    preflight()

    if "--check" in sys.argv:
        return

    # LangChain automatically traces when tracing is enabled.
    from langchain_openai import ChatOpenAI
    from langsmith import Client

    model = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        max_tokens=900
    )

    prompts = [
        (
            "short_factual",
            "What is the capital of Japan? Answer in one sentence."
        ),
        (
            "medium_reasoning",
            "A team has 120 tasks. It completes 25% on Monday "
            "and 30% of the remaining tasks on Tuesday. "
            "How many tasks remain? Show each calculation briefly."
        ),
        (
            "long_generation",
            "Write a practical 600-word beginner guide to "
            "LangChain observability. Include setup, tracing, "
            "prompt inspection, token accounting, latency diagnosis, "
            "and five troubleshooting tips."
        ),
    ]

    print("\nRunning three prompts...\n")

    # Table headers
    headers = [
        "Elapsed (local)",
        "Input tokens",
        "Output tokens",
        "Total tokens"
    ]

    for label, prompt in prompts:

        start = time.perf_counter()

        try:
            response = model.invoke(
                prompt,
                config={
                    "run_name": label,
                    "tags": [label]
                }
            )

        except Exception as exc:
            print(f"[{label}] FAILED: {type(exc).__name__}: {exc}")
            continue

        elapsed = time.perf_counter() - start

        usage = response.usage_metadata or {}

        input_tokens = usage.get("input_tokens", "not reported")
        output_tokens = usage.get("output_tokens", "not reported")
        total_tokens = usage.get("total_tokens", "not reported")

        print(f"\n=== {label} ===")
        print("Prompt:", prompt)
        print("Response:\n", response.content)

        # Horizontal metrics table
        print("\n" + "-" * 69)

        print(
            f"{headers[0]:<18} | "
            f"{headers[1]:<12} | "
            f"{headers[2]:<13} | "
            f"{headers[3]:<12}"
        )

        print("-" * 69)

        print(
            f"{elapsed:<17.2f}s | "
            f"{str(input_tokens):<12} | "
            f"{str(output_tokens):<13} | "
            f"{str(total_tokens):<12}"
        )

        print("-" * 69)
        print()

    # Allow background trace submissions to finish before the process exits.
    try:
        Client().flush()
        print("[PASS] Trace flush requested. Inspect LangSmith for delivery.")
    except Exception as exc:
        print(f"[WARN] Trace flush could not be confirmed: {exc}")


if __name__ == "__main__":
    main()



"""
def main():
    preflight()
    if "--check" in sys.argv:
        return

    # LangChain automatically traces these invocations when tracing is enabled.
    from langchain_openai import ChatOpenAI
    from langsmith import Client

    model = ChatOpenAI(model="gpt-4o-mini", temperature=0, max_tokens=900)
    prompts = [
        ("short_factual", "What is the capital of Japan? Answer in one sentence."),
        ("medium_reasoning", "A team has 120 tasks. It completes 25% on Monday and 30% of the remaining tasks on Tuesday. How many tasks remain? Show each calculation briefly."),
        ("long_generation", "Write a practical 600-word beginner guide to LangChain observability. Include setup, tracing, prompt inspection, token accounting, latency diagnosis, and five troubleshooting tips."),
    ]

    print("\nRunning three prompts...\n")
    for label, prompt in prompts:
        start = time.perf_counter()
        try:
            response = model.invoke(prompt, config={"run_name": label, "tags": [label]})
        except Exception as exc:
            print(f"[{label}] FAILED: {type(exc).__name__}: {exc}")
            continue
        elapsed = time.perf_counter() - start
        usage = response.usage_metadata or {}
        print(f"=== {label} ===")
        print("Prompt:", prompt)
        print("Response:\n", response.content)
        print(f"Elapsed (local): {elapsed:.2f}s")
        print("Input tokens:", usage.get("input_tokens", "not reported"))
        print("Output tokens:", usage.get("output_tokens", "not reported"))
        print("Total tokens:", usage.get("total_tokens", "not reported"))
        print()

    # Allow background trace submissions to finish before the process exits.
    try:
        Client().flush()
        print("[PASS] Trace flush requested. Inspect LangSmith for delivery.")
    except Exception as exc:
        print(f"[WARN] Trace flush could not be confirmed: {exc}")


if __name__ == "__main__":
    main()
"""
