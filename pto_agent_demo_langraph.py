"""
AI.Accelerate FY26 · Session 6 — Live Demo
PTO Assistant Agent in LangGraph (4 acts)

Run everything:      python pto_agent_demo.py
Run a single act:    python pto_agent_demo.py --act 2

Acts (map to live-demo cues in the presenter notes):
  Act 1 — Wire the graph        (Slide 5: state / nodes / edges)
  Act 2 — Tool binding & trace  (Slide 6: tool call → result → answer)
  Act 3 — Context management    (Slide 8: trim / summarize / sliding window)
  Act 4 — Performance & failure (Slide 9: latency, graceful tool failure)

Setup:
  pip install langgraph langchain-anthropic
  export ANTHROPIC_API_KEY=...
"""

import argparse
import time
from typing import Annotated, TypedDict
from xml.parsers.expat import model

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

import os
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
import httpx
from langchain_core.tools import tool
from datetime import date

# Set your key in your shell BEFORE running — do not hardcode it here:
#   export ANTHROPIC_API_KEY="sk-ant-..."     (mac / linux)
#   setx  ANTHROPIC_API_KEY "sk-ant-..."      (windows — restart your terminal after)
assert os.environ.get("ANTHROPIC_API_KEY"), "Set ANTHROPIC_API_KEY in your shell first."

# One shared model, used by every step below
#model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

MODEL = "claude-sonnet-4-6"

# ---------------------------------------------------------------------------
# Shared: state + tools
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    # add_messages appends instead of overwriting — this IS the agent's memory
    messages: Annotated[list[BaseMessage], add_messages]
    iterations: int
    intent: str   # NEW: "clear" or "ambiguous", set by classify_intent


@tool
def check_pto_balance(employee_id: str) -> str:
    """Check how many PTO days an employee has remaining.

    Args:
        employee_id: The employee's ID, e.g. 'E1234'.
    """
    # Simulated lookup — swap for a real HR API later. The wiring is identical.
    return f"Employee {employee_id} has 12 PTO days remaining."


@tool
def check_pto_policy(topic: str) -> str:
    """Look up company PTO policy on a topic (carryover, blackout dates, approval)."""
    policies = {
        "carryover": "Up to 5 unused PTO days carry over to the next fiscal year.",
        "blackout": "PTO blackout applies during the last two weeks of each quarter close.",
        "approval": "PTO requests over 3 consecutive days require manager approval 2 weeks ahead.",
    }
    for key, text in policies.items():
        if key in topic.lower():
            return text
    return "No specific policy found for that topic. General PTO policy: 20 days/year, accrued monthly."

@tool
def days_between(start_date: str, end_date: str) -> str:
    """Calculate the number of days between two dates.

    Use this when the user asks how many days are between two dates —
    for example, planning leave, counting days until a deadline, or
    checking the length of a date range.

    Args:
        start_date: The earlier date in YYYY-MM-DD format, e.g. "2026-07-09".
        end_date:   The later date in YYYY-MM-DD format, e.g. "2026-07-25".
    """
    try:
        start = date.fromisoformat(start_date)
        end   = date.fromisoformat(end_date)
        return f"{(end - start).days} days between {start_date} and {end_date}."
    except ValueError as e:
        return f"Error: could not parse dates ({e}). Use YYYY-MM-DD format."

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city.

    Use this when the user asks about weather, temperature, or forecast
    for a specific location.

    Args:
        city: City name, e.g. "San Diego", "Delhi", "London".
    """
    try:
        response = httpx.get(f"https://wttr.in/{city}?format=3", timeout=10)
        response.raise_for_status()
        return response.text.strip()
    except httpx.HTTPError as e:
        return f"Error: could not reach weather service ({e})."

# ---------------------------------------------------------------------------
# Shared: Nodes + Edges
# ---------------------------------------------------------------------------

TOOLS = [check_pto_balance, check_pto_policy, days_between, get_weather]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

SYSTEM = SystemMessage(content=(
    "You are a helpful HR PTO assistant for ServiceNow employees. "
    "Use tools to get grounded facts before answering. Be concise. "
    "If a tool fails, tell the user plainly and suggest what to do next."
))

def classify_intent(state: AgentState) -> dict:
    """Decide whether the CONVERSATION SO FAR has enough detail to act on --
    not just the latest message in isolation."""
    history = manage_context(state["messages"])
    response = model.invoke([
        SystemMessage(content=(
            "Look at this ENTIRE conversation, not just the last message. "
            "Reply with EXACTLY one word.\n"
            "CLEAR -- the conversation so far contains enough detail to act "
            "on: a balance check, a request-status question, a confirmation "
            "('yes'/'confirm'/'go ahead'), or a leave request where a TYPE "
            "and DATES have BOTH been given at some point -- even if given "
            "across separate messages.\n"
            "AMBIGUOUS -- the leave type or the dates are still missing from "
            "the conversation so far."
        )),
        *history,
    ])
    intent = "ambiguous" if "AMBIGUOUS" in response.content.upper() else "clear"
    print(f"   classify_intent: {intent}")
    return {"iterations": 0, "intent": intent}


def ask_clarification(state: AgentState) -> dict:
    """Ask for ONLY what's still missing -- aware of what's already been said."""
    history = manage_context(state["messages"])
    response = model.invoke([
        SystemMessage(content=(
            "Look at this ENTIRE conversation. The user's PTO request is "
            "still missing a detail (leave type, or start/end dates). Ask "
            "ONE short, specific question for ONLY what's still missing -- "
            "do NOT re-ask for anything already given earlier in the "
            "conversation. Do not guess. Do not call any tools."
        )),
        *history,
    ])
    return {"messages": [response]}


def route_on_intent(state: AgentState) -> str:
    return "clarify" if state.get("intent") == "ambiguous" else "proceed"


def build_agent(model_with_tools, max_iterations: int = 5):
    """Wire the graph: agent → (tools ↔ agent) → END. Returns compiled app."""

    def call_model(state: AgentState) -> AgentState:
        response = model_with_tools.invoke([SYSTEM] + state["messages"])
        return {"messages": [response]}

    def execute_tools(state: AgentState) -> AgentState:
        last = state["messages"][-1]
        results = []
        for tc in last.tool_calls:
            # Reliability insurance (Slide 9): validate + wrap every call
            try:
                fn = TOOLS_BY_NAME[tc["name"]]           # hallucinated tool name → KeyError
                output = fn.invoke(tc["args"])           # bad args → caught below
            except Exception as e:
                output = f"TOOL ERROR ({tc['name']}): {e}. Do not retry; explain to the user."
            results.append(ToolMessage(content=str(output), tool_call_id=tc["id"]))
            print(f"    ↳ tool: {tc['name']}({tc['args']}) → {str(output)[:80]}")
        return {"messages": results}

    def should_continue(state: AgentState) -> str:
        # Loop guard: count AI turns, hard-stop runaway agents (Slide 9)
        ai_turns = sum(isinstance(m, AIMessage) for m in state["messages"])
        if ai_turns >= max_iterations:
            return END
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

# ---------------------------------------------------------------------------
# Build Graph: agent → (tools ↔ agent) → END
# ---------------------------------------------------------------------------

    graph = StateGraph(AgentState)
    graph.add_node("clarify", ask_clarification)
    graph.add_node("agent", call_model)
    graph.add_node("tools", execute_tools)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")   # results flow back to the model
    return graph.compile()


# ---------------------------------------------------------------------------
# Act 1 — Wire the graph (no tools yet): state / nodes / edges
# ---------------------------------------------------------------------------

def act1():
    banner("ACT 1 — Wire up a minimal LangGraph agent")
    model = ChatAnthropic(model=MODEL, max_tokens=300)

    def agent_node(state: AgentState) -> AgentState:
        response = model.invoke([SYSTEM] + state["messages"])
        return {"messages": [response]}

    graph = StateGraph(AgentState)          # the canvas
    graph.add_node("agent", agent_node)     # a node = a Python function
    graph.set_entry_point("agent")          # where the ball enters
    graph.add_edge("agent", END)            # and where it leaves
    app = graph.compile()

    out = app.invoke({"messages": [HumanMessage("What kinds of PTO questions can you help with?")]})
    print("\nAgent:", out["messages"][-1].content)
    print("\n✅ Graph compiled and ran. State in → node → state out.")


# ---------------------------------------------------------------------------
# Act 2 — Tool binding: trace the call/result cycle
# ---------------------------------------------------------------------------

def act2():
    banner("ACT 2 — Bind tools and trace a tool call")
    model = ChatAnthropic(model=MODEL, max_tokens=500).bind_tools(TOOLS)
    app = build_agent(model)

    question = "How many PTO days does employee E1234 have left, and do unused days carry over?"
    print(f"User: {question}\n  tracing tool calls:")
    out = app.invoke({"messages": [HumanMessage(question)]})
    print("\nAgent:", out["messages"][-1].content)
    #print("\n", out["messages"][-2].content) this is just the thought process of the agent maybe?
    print(f"\n✅ {sum(isinstance(m, ToolMessage) for m in out['messages'])} tool result(s) "
          f"flowed through state back into the model.")


# ---------------------------------------------------------------------------
# Act 3 — Context management: trim / summarize / sliding window
# ---------------------------------------------------------------------------

def trim(messages, n=6):
    return messages[-n:]

def sliding_window(messages, n=4):
    if len(messages) <= n + 1:
        return messages
    return [messages[0]] + messages[-n:]   # first turn (task anchor) + recency

def summarize(messages, model):
    if len(messages) <= 6:
        return messages
    older = "\n".join(f"{m.type}: {m.content}" for m in messages[:-4] if m.content)
    summary = model.invoke([HumanMessage(f"Summarize the key facts and decisions:\n{older}")])
    return [SystemMessage(f"Conversation so far (summary): {summary.content}")] + messages[-4:]

def act3():
    banner("ACT 3 — Context management on a growing conversation")
    model = ChatAnthropic(model=MODEL, max_tokens=300)

    # Simulate 12 turns of accumulated history
    history: list[BaseMessage] = []
    for i in range(6):
        history.append(HumanMessage(f"Question {i+1} about PTO scheduling for week {i+1}."))
        history.append(AIMessage(f"Answer {i+1}: guidance for week {i+1} recorded."))
    history.append(HumanMessage("Given everything above, when should I take my next PTO day?"))

    approx = lambda msgs: sum(len(str(m.content)) for m in msgs) // 4
    print(f"Full history:     {len(history):>2} messages ≈ {approx(history):>4} tokens")

    t = trim(history)
    print(f"A · Trim:         {len(t):>2} messages ≈ {approx(t):>4} tokens  (last 6 only)")

    w = sliding_window(history)
    print(f"C · Sliding win.: {len(w):>2} messages ≈ {approx(w):>4} tokens  (first turn + last 4)")

    s = summarize(history, model)
    print(f"B · Summarize:    {len(s):>2} messages ≈ {approx(s):>4} tokens  (summary + last 4)")
    print(f"\n  summary produced: {s[0].content[:120]}...")
    print("\n✅ Three memory footprints. Pick the one your capstone needs.")


# ---------------------------------------------------------------------------
# Act 4 — Performance: latency measurement + graceful tool failure
# ---------------------------------------------------------------------------

def act4():
    banner("ACT 4 — Latency + graceful failure")

    @tool
    def check_pto_balance_flaky(employee_id: str) -> str:
        """Check PTO balance for an employee (HR system is down today)."""
        raise TimeoutError("HR system did not respond within 5s")

    flaky_tools = {check_pto_balance_flaky.name: check_pto_balance_flaky}
    global TOOLS_BY_NAME
    saved = TOOLS_BY_NAME
    TOOLS_BY_NAME = flaky_tools
    try:
        model = ChatAnthropic(model=MODEL, max_tokens=400).bind_tools([check_pto_balance_flaky])
        app = build_agent(model)

        t0 = time.perf_counter()
        out = app.invoke({"messages": [HumanMessage("How many PTO days does E1234 have?")]})
        dt = time.perf_counter() - t0

        print("\nAgent (after tool failure):", out["messages"][-1].content)
        print(f"\n⏱  end-to-end latency: {dt:.1f}s "
              f"({sum(isinstance(m, AIMessage) for m in out['messages'])} model calls compounded)")
        print("✅ Tool raised TimeoutError → agent apologized and suggested next steps. "
              "No stack trace reached the user.")
    finally:
        TOOLS_BY_NAME = saved





def act6():
    banner("ACT 6 — days_between tool: calculate days between two dates")
    model = ChatAnthropic(model=MODEL, max_tokens=400).bind_tools([days_between])
    app = build_agent(model)
    question = "How many days between 2026-07-09 and 2026-07-25?"
    # --- Quick standalone test (uses `model` and `HumanMessage` from Setup) ---
    model_with_tools = model.bind_tools([days_between])

    response = model_with_tools.invoke([
        HumanMessage(content="How many days between 2026-07-09 and 2026-07-25?")
    ])

    # The model returns a tool_call instead of answering directly
    if response.tool_calls:
        for call in response.tool_calls:
            result = days_between.invoke(call["args"])
            print(f"→ {call['name']}({call['args']})")
            print(f"→ result: {result}")
    else:
        print(response.content)

def act5():
    banner("ACT 5 — Add a new tool (weather) and test it")
    model = ChatAnthropic(model=MODEL, max_tokens=400).bind_tools([get_weather])
    app = build_agent(model)
    # --- Quick standalone test (uses `model` and `HumanMessage` from Setup) ---
    model_with_tools = model.bind_tools([get_weather])

    question = "What's the weather in San Diego right now?"
    print(f"User: {question}\n  tracing tool calls:")

    response = model_with_tools.invoke([
        HumanMessage(content=question)
    ])

    if response.tool_calls:
        for call in response.tool_calls:
            result = get_weather.invoke(call["args"])
            print(f"→ {call['name']}({call['args']})")
            print(f"→ result: {result}")
    else:
        print(response.content)

# ---------------------------------------------------------------------------

def banner(title):
    print("\n" + "=" * 74 + f"\n{title}\n" + "=" * 74)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--act", type=int, choices=[1, 2, 3, 4, 5, 6], help="run a single act")
    args = parser.parse_args()
    acts = {1: act1, 2: act2, 3: act3, 4: act4, 5: act5, 6: act6}
    for k in ([args.act] if args.act else [1, 2, 3, 4, 5, 6]):
        acts[k]()
