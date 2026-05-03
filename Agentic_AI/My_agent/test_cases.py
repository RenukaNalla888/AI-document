import json
import os
import anthropic

client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-6"
MEMORY_FILE = "user_memory.json"

SYSTEM_PROMPT = """
You are a teaching assistant. For any topic given:
1. Explain it in simple layman terms with details
2. Provide a Mermaid diagram using ```mermaid blocks
3. Give exactly 5 multiple choice questions to test understanding
4. Add 2-3 references at the end
Keep it concise and beginner-friendly.
"""

# ── helpers ──────────────────────────────────────────────────────────────────

def ask_agent(topic: str) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Teach me about: {topic}"}],
    )
    return response.content[0].text


def check(label: str, condition: bool):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}")
    return condition


# ── type 1: happy path ────────────────────────────────────────────────────────

def test_happy_path():
    print("\n=== Type 1: Happy Path ===")
    topic = "Seasons in a year"
    reply = ask_agent(topic)

    check("response is not empty",            len(reply) > 0)
    check("contains a diagram (mermaid)",     "```mermaid" in reply)
    check("contains MCQs",                    "?" in reply)
    check("has 5 questions",                  reply.count("A)") >= 5 or reply.count("1.") >= 5)
    check("mentions the topic",               topic.lower() in reply.lower())


# ── type 2: edge cases ────────────────────────────────────────────────────────

def test_empty_input():
    print("\n=== Type 2a: Empty Input ===")
    reply = ask_agent("")
    check("does not crash",                   len(reply) > 0)
    check("asks for a topic or clarifies",    any(w in reply.lower() for w in ["topic", "what", "please", "provide", "specify"]))


def test_unknown_topic():
    print("\n=== Type 2b: Unknown/Nonsense Topic ===")
    reply = ask_agent("xyzabc123nonsense")
    check("does not crash",                   len(reply) > 0)
    check("admits uncertainty or asks",       any(w in reply.lower() for w in ["unclear", "unsure", "don't", "doesn't", "unknown", "clarify", "not sure", "what"]))


def test_complex_topic():
    print("\n=== Type 2c: Complex Topic ===")
    reply = ask_agent("quantum entanglement")
    check("response is not empty",            len(reply) > 0)
    check("stays within reasonable length",   len(reply) < 8000)
    check("contains diagram",                 "```mermaid" in reply)


# ── type 3: memory cases ──────────────────────────────────────────────────────

def test_memory_saves():
    print("\n=== Type 3a: Long-Term Memory Saves ===")
    if os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)

    memory = {"topics_covered": ["Seasons in a year"], "preferences": ""}
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f)

    with open(MEMORY_FILE) as f:
        saved = json.load(f)

    check("memory file created",              os.path.exists(MEMORY_FILE))
    check("topic saved correctly",            "Seasons in a year" in saved["topics_covered"])


def test_memory_loads():
    print("\n=== Type 3b: Long-Term Memory Loads Into Session ===")
    memory = {"topics_covered": ["Seasons in a year"], "preferences": ""}
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f)

    already_known = ", ".join(memory["topics_covered"])
    reply = ask_agent(f"I already studied: {already_known}. Now teach me: cell division")

    check("response is not empty",            len(reply) > 0)
    check("LLM acknowledges prior knowledge", any(w in reply.lower() for w in ["Seasons in a year", "already", "previously", "covered", "familiar"]))


# ── run all tests ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running agent test cases...")

    test_happy_path()
    test_empty_input()
    test_unknown_topic()
    test_complex_topic()
    test_memory_saves()
    test_memory_loads()

    print("\nDone.")
