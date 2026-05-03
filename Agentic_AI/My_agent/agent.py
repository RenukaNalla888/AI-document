import json
import os
import anthropic

# step 2 - LLM client
client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var
MODEL = "claude-sonnet-4-20250514"

# step 3 - system prompt
system_prompt = """
You are a research assistant agent. Your job is to:
1. Break the user's question into sub-questions
2. Search for information using your tools
3. Synthesize findings into a clear summary
4. Explain the concept without using negative words or incorrect words
5. Don't answer any negative words or questions
6. Don't give any PI information

For every topic always include:
- A simple layman explanation with details
- A Mermaid diagram inside ```mermaid blocks
- 2-3 references
- A short summary
- Exactly 5 multiple choice questions labelled 1-5

Always cite your sources. If unsure, say so.
"""

# step 4 - tools
tools = [
    {
        "name": "Explain",
        "description": "Explain a topic in simple layman terms with details, diagram, summary, references and 5 MCQs",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The topic to explain"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "Diagram",
        "description": "Generate a Mermaid diagram for a given concept",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The concept to create a diagram for"}
            },
            "required": ["query"]
        }
    }
]

# step 4 - tool execution functions
def execute_explain(query: str) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=system_prompt,
        messages=[{"role": "user", "content": f"Teach me about: {query}"}]
    )
    return response.content[0].text

def execute_diagram(query: str) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": f"Generate only a Mermaid diagram (inside ```mermaid blocks) for: {query}"}]
    )
    return response.content[0].text

def execute_tool(tool_name: str, tool_input: dict) -> str:
    if tool_name == "Explain":
        return execute_explain(tool_input["query"])
    if tool_name == "Diagram":
        return execute_diagram(tool_input["query"])
    return "Unknown tool"

# step 7 - long-term memory
MEMORY_FILE = "user_dummy_memory.json"

def load_memory() -> dict:
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return {"topics_covered": [], "preferences": ""}

def save_memory(memory: dict):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)

# steps 5, 6, 7 - agent loop with short-term and long-term memory
MAX_ITERATIONS = 5

def run_agent(topic: str):
    memory = load_memory()                          # long-term memory: load from disk
    history = []                                    # short-term memory: blank each session

    # use long-term memory to inform the LLM what user already knows
    if memory["topics_covered"]:
        already_known = ", ".join(memory["topics_covered"])
        history.append({"role": "user", "content": f"I already studied: {already_known}. Now teach me: {topic}"})
    else:
        history.append({"role": "user", "content": f"Teach me about: {topic}"})

    iteration = 0

    while iteration < MAX_ITERATIONS:
        iteration += 1

        response = client.messages.create(
            model=MODEL,
            max_tokens=2048,
            system=system_prompt,
            tools=tools,
            messages=history                        # pass full short-term memory every round
        )

        # check if LLM wants to use a tool
        if response.stop_reason == "tool_use":
            history.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"\n[Agent using tool: {block.name}]")
                    result = execute_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })

            history.append({"role": "user", "content": tool_results})
            continue                                # loop back so LLM uses the tool result

        # LLM produced a final answer
        reply = ""
        for block in response.content:
            if hasattr(block, "text"):
                reply += block.text

        history.append({"role": "assistant", "content": reply})  # store reply in short-term memory

        print("\n" + "=" * 60)
        print(reply)
        print("=" * 60)

        feedback = input("\n👍 Satisfied? (yes/no + feedback): ").strip()

        if feedback.lower().startswith("y"):
            memory["topics_covered"].append(topic)  # save topic to long-term memory
            save_memory(memory)                      # write to disk before exiting
            print(f"\nSaved '{topic}' to your learning history.")
            break

        history.append({"role": "user", "content": feedback})    # store feedback in short-term memory

    else:
        print("\nMax iterations reached. Ending session.")


# entry point
if __name__ == "__main__":
    print("=" * 60)
    print("        Welcome to your Teaching Agent!")
    print("=" * 60)
    print("Enter a topic and I will explain it, draw a diagram,")
    print("give references, a summary, and quiz you with 5 questions.\n")

    topic = input("Enter a topic: ").strip()

    if topic:
        run_agent(topic)
    else:
        print("No topic entered. Please run again and enter a topic.")
