---
title: Test Agent
date: 2026-05-03
---
## - is heading of subtopic
# - Pointers in subtopic

## step 1 - Define a goal
...
# Goal Ask yourself:
# - What task should the agent complete?
    When a topic is give it should understand and explain to the person in laymen terms with details in concise & discriptive, pictures, diagrams, references, and summary along with 5 multiple choice questions to check the understanding of the topic
# - What inputs does it receive? (text, files, URLs?)
    it would take the text as input
# - What is the final output? (answer, action, file?)
    Text, diagram and questions
# - Does it need to loop / re-try, or is one pass enough?
    loop it until the customer is satisfied with the answer by giving thumps up for each response

## step 2 - choose your LLM - Agent's brain
...
import anthropic

client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var

# Claude Sonnet 4 - great balance of speed & intelligence
MODEL = "claude-sonnet-4-20250514"

##  Step 3 - Write the system prompt

        The system prompt is the agent's identity and instructions. It tells the model WHO it is, WHAT it can do, and HOW it should behave. A well-crafted system prompt is the most important single piece of an agent.

system_prompt = """
You are a research assistant agent. Your job is to:
1. Break the user's question into sub-questions
2. Search for information using your tools
3. Synthesize findings into a clear summary
4. Explain the concept without using negative words or incorrect words
5. Don't answers any negative words or questions
6. Don't give any PI information

Always cite your sources. If unsure, say so.

## Step 4- Define tools


tools = [
  {
    "name": "Explain",
    "description": "Search the web for current information",
    "input_schema": {
      "type": "object",
      "properties": {
        "query": {"type": "string", "description": "Explain"}
      },
      "required": ["query"]
    }
  },
  {
    "name": "Diagram",
    "description": "Search the web for current diagram",
    "input_schema": {
      "type": "object",
      "properties": {
        "query": {"type": "string", "description": "diagram"}
      },
      "required": ["query"]
    }
  }
]

## step 5- Build the agent loop - core engine sends messages to LLM checks if it wants to use a tool, executes that tool, feeds the result back, and repeats until the agent produces a final answer.

## step 6 - Short-Term Memory 

        Short-term memory is the conversation history — what was said in THIS session.
        It lives in the `history` list and is passed to the LLM on every call.
        When the session ends, it's gone. It does NOT persist across sessions.

# What goes into short-term memory?
    - Every user message
    - Every assistant (LLM) reply
    - Every tool call + tool result

# How it works in code:
    history = []   # starts empty each session

    # user message added → LLM reads it
    history.append({"role": "user", "content": "Teach me about Seasons in a year"})

    # LLM reply added → LLM remembers what it said
    history.append({"role": "assistant", "content": reply})

    # feedback added → LLM knows what to improve
    history.append({"role": "user", "content": "make it simpler"})

# Why it matters for YOUR agent:
    Without history → LLM forgets the topic each round, can't improve on feedback
    With history    → LLM sees all previous rounds and refines its answer each time


## step 7 - Long-Term Memory

        Long-term memory PERSISTS across sessions — saved to a file or database.
        When a new session starts, the agent LOADS past topics the user already learned.
        This way the agent remembers: "You already studied Seasons in a year last week."

# What goes into long-term memory?
    - Topics the user has already covered
    - User preferences (e.g. "likes simple explanations")
    - Past feedback (e.g. "user always asks for more examples")

# How it works — saved as a JSON file:

import json
import os

MEMORY_FILE = "user_dummy_memory.json"   # ← saved on disk, survives sessions

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)        # ← load past memory from disk
    return {"topics_covered": [], "preferences": ""}  # ← fresh start if no file

def save_memory(memory: dict):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)  # ← write memory to disk after session

# Updated run_agent with BOTH short-term and long-term memory with step 5, 6 and 7:

MAX_ITERATIONS = 5

def run_agent(topic: str):
    memory = load_memory()             # ← LONG-TERM: load what user learned before

    history = []                       # ← SHORT-TERM: blank slate for this session

    # tell LLM what user already knows (from long-term memory)
    if memory["topics_covered"]:
        already_known = ", ".join(memory["topics_covered"])
        history.append({"role": "user", "content": f"I already studied: {already_known}. Now teach me: {topic}"})
    else:
        history.append({"role": "user", "content": f"Teach me about: {topic}"})

    iteration = 0

    while iteration < MAX_ITERATIONS:
        iteration += 1

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=system_prompt,
            messages=history            # ← pass short-term memory every round
        )
        reply = response.content[0].text

        history.append({"role": "assistant", "content": reply})

        print(reply)
        feedback = input("\n👍 Satisfied? (yes/no + feedback): ")

        if feedback.lower().startswith("y"):
            memory["topics_covered"].append(topic)  # ← save topic to long-term memory
            save_memory(memory)                      # ← write to disk before exiting
            break

        history.append({"role": "user", "content": feedback})

    else:
        print("Max iterations reached. Ending session.")

# Short-term vs Long-term — side by side:
#
#   short-term (history list) → lives during session → gone when session ends
#   long-term  (JSON file)    → lives on disk        → available next session


## step 8 - Test Cases

        Testing checks that your agent behaves correctly for different inputs.
        Each test case = one input + what you expect the output to contain.

# 3 types of test cases for YOUR agent:

# Type 1 — Happy path (normal use, should work perfectly)
    Input: "Python"
    Expect: explanation present, 1 diagram, exactly 5 MCQs, no jargon

# Type 2 — Edge cases (unusual input, should handle gracefully)
    Input: ""               → expect: agent asks for a topic, does not crash
    Input: "xyzabc123"      → expect: agent says it doesn't know, does not hallucinate
    Input: very long text   → expect: agent still responds within max_tokens

# Type 3 — Memory cases (checks long-term memory works)
    Session 1: teach "Seasons in a year", give thumbs up
              → expect: user_memory.json contains "Seasons in a year"
    Session 2: teach "cell division"
              → expect: LLM mentions Seasons in a year as prior knowledge

# See test_cases.py for the runnable code



