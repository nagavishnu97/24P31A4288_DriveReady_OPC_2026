# Day 6 – Workflows, Planning and LangGraph

**AI Agents Workshop | Level 3: Multi-agent Systems | Sweet Crumbs Home Bakery**

## Overview

Day 6 introduces controlled AI workflows by separating customer requests into specialized paths. The bakery router classifies a message, selects the appropriate handler, and returns a response. The lesson starts with plain Python routing and rebuilds it using LangGraph.

## Learning objectives

- Differentiate workflows from agents.
- Understand CoT, ReAct and Plan-and-Execute.
- Build a structured-output intent classifier.
- Define shared state, nodes, fixed edges and conditional edges.
- Visualize and stream graph execution.
- Integrate specialized FAQ and order agents.

## 1. Workflows vs Agents

| Workflow | Agent |
|---|---|
| Programmer defines the execution rules | Model chooses actions at runtime |
| Suitable for predictable processes | Suitable for tasks requiring judgment |
| Example: order checking and approval | Example: selecting tools to answer a question |

The bakery combines both approaches: a workflow controls routing, while focused agents choose tools within their assigned paths.

## 2. Planning Techniques

| Technique | Approach | Application |
|---|---|---|
| Chain-of-Thought (CoT) | Intermediate reasoning before an answer | Calculations and logic |
| ReAct | Reason, act, observe, repeat | Tool-based requests |
| Plan-and-Execute | Prepare a plan, execute steps, check results | Complex, multi-part tasks |

## 3. Router in Plain Python

An LLM classifies a customer message into one of three categories: `order`, `faq`, or `other`. Python then selects the handler using conditional statements.

```python
from typing import Literal
from pydantic import BaseModel, Field

class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description="order: purchase or booking; faq: prices, timings or policies; other: unrelated messages"
    )

classifier = llm.with_structured_output(Intent)

def handle(message: str) -> str:
    intent = classifier.invoke(message).intent
    if intent == "order":
        return take_order(message)
    elif intent == "faq":
        return answer_faq(message)
    return "How can I help with your bakery questions?"
```

This introductory snippet assumes an existing `llm` and message-based handlers. The graph implementation below uses state-based handlers instead.

- `BaseModel`: defines and validates the output schema.
- `Literal`: restricts the accepted intent values.
- `Field`: provides classification guidance.
- `with_structured_output()`: configures the LLM to return an `Intent` object.
- `invoke()`: performs classification; `.intent` extracts the label.

## 4. LangGraph State

The shared state carries information between nodes.

```python
from typing_extensions import TypedDict

class BakeryState(TypedDict):
    message: str
    intent: str
    reply: str
```

| Field | Purpose |
|---|---|
| `message` | Original customer request |
| `intent` | Classification result |
| `reply` | Response from the selected handler |

Nodes return partial updates, which LangGraph merges into the existing state. For example, returning `{"intent": "faq"}` preserves the original message.

## 5. Nodes and Edges

A node is a function that processes state. An edge determines the next step. `START` and `END` represent the entry and exit points.

| API | Purpose |
|---|---|
| `StateGraph(BakeryState)` | Create the graph builder |
| `add_node(name, function)` | Register a task |
| `add_edge(source, destination)` | Connect fixed steps |
| `compile()` | Prepare the executable graph |
| `invoke()` | Execute and return the final state |

## 6. Conditional Edges

The routing function reads the classifier's result and selects the destination node.

```python
def route(state: BakeryState) -> str:
    return state["intent"]

builder.add_conditional_edges(
    "classify", route,
    {"order": "order", "faq": "faq", "other": "other"}
)
```

The classifier determines the intent; the routing function reads it. Each possible label must have a corresponding destination.

## Workflow architecture

```mermaid
flowchart TD
    A([START]) --> B[Classify customer message]
    B --> C{Intent}
    C -->|faq| D[FAQ agent]
    C -->|order| E[Order agent]
    C -->|other| F[Default reply]
    D --> G([END])
    E --> G
    F --> G
```

## 7. Visualization and Streaming

Display the compiled graph in Google Colab:

```python
from IPython.display import Image, display

display(Image(graph.get_graph().draw_mermaid_png()))
```

The default PNG rendering method requires internet access.

Observe node updates during execution:

```python
for step in graph.stream(
    {"message": "Do you deliver?"},
    stream_mode="updates"
):
    print(step)
```

Illustrative output:

```text
{'classify': {'intent': 'faq'}}
{'faq': {'reply': 'Delivery policy response'}}
```

`invoke()` returns the final state, whereas `stream()` exposes intermediate updates. Streaming is useful for identifying incorrect classification or routing.

## 8. Agents Inside a Workflow

| Agent | Tools | Responsibility |
|---|---|---|
| FAQ agent | `search_faq`, `get_price`, `is_open` | Answer customer questions |
| Order agent | `get_price`, `log_order` | Collect order details and save orders |

The FAQ agent does not receive the order-saving tool. Focused tool sets and prompts make each path easier to test.

## Implementation: Sweet Crumbs Router

### Prerequisites

Continue from the Day 5 notebook, which supplies the configured `llm`, `create_agent`, tools and FAQ collection. Install LangGraph in Colab:

```python
!pip install -q langgraph
```

For a local terminal, use `python -m pip install langgraph` instead.

### Cell 1 – State and classifier

```python
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

class BakeryState(TypedDict):
    message: str
    intent: str
    reply: str

class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description="order: buying or booking cakes; faq: prices, timings or policies; other: greetings or unrelated requests"
    )

classifier = llm.with_structured_output(Intent)
```

### Cell 2 – Specialized agents

```python
FAQ_PROMPT = """Answer Sweet Crumbs bakery questions using the relevant tools.
Use get_price for prices, is_open for hours and search_faq for policies.
Do not invent information. Refer unresolved questions to the owner.
Keep answers under 50 words."""

ORDER_PROMPT = """Handle Sweet Crumbs cake orders. Use get_price for totals.
Collect name, item, quantity and pickup date before using log_order.
Ask for missing information and confirm the saved details.
Keep answers under 60 words."""

faq_agent = create_agent(
    model=llm, tools=[search_faq, get_price, is_open],
    system_prompt=FAQ_PROMPT
)
order_agent = create_agent(
    model=llm, tools=[get_price, log_order],
    system_prompt=ORDER_PROMPT
)
```

### Cell 3 – Construct and compile the graph

```python
def classify(state: BakeryState) -> dict:
    return {"intent": classifier.invoke(state["message"]).intent}

def ask_agent(agent, message: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": message}]})
    return result["messages"][-1].content

def answer_faq(state: BakeryState) -> dict:
    return {"reply": ask_agent(faq_agent, state["message"])}

def take_order(state: BakeryState) -> dict:
    return {"reply": ask_agent(order_agent, state["message"])}

def other(state: BakeryState) -> dict:
    return {"reply": "Welcome to Sweet Crumbs! Ask me about cakes or orders."}

def route(state: BakeryState) -> str:
    return state["intent"]

builder = StateGraph(BakeryState)
builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("order", take_order)
builder.add_node("other", other)
builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route, {
    "order": "order", "faq": "faq", "other": "other"
})
for node in ("faq", "order", "other"):
    builder.add_edge(node, END)
graph = builder.compile()
```

The helper `ask_agent()` converts the outer state's message into an agent messages list and extracts the final response using `result["messages"][-1].content`.

### Cell 4 – Test and observe execution

```python
tests = [
    "Do you deliver to my area?",
    "Book two eggless plum cakes for 24 Dec",
    "Good morning!",
    "Is the plum cake nut-free?"
]
for msg in tests:
    print("\nCustomer:", msg)
    for step in graph.stream({"message": msg}, stream_mode="updates"):
        print(step)
```

Use a test order log when testing requests that could save orders.

## Execution flow: input to output

1. Initialize the state with the customer message.
2. `classify()` calls the structured LLM and returns the intent update.
3. LangGraph merges the update into the shared state.
4. `route()` returns the intent label.
5. The conditional edge selects the corresponding node.
6. The selected agent may call its tools and generate a response.
7. The handler returns the reply update.
8. LangGraph reaches `END` and returns the final state.

Example initial and final states (illustrative):

```python
# Initial state
{"message": "Do you deliver?"}

# Final state
{"message": "Do you deliver?", "intent": "faq", "reply": "Delivery policy response"}
```

## Practice checklist

- [ ] Draw a business workflow with decision points.
- [ ] Define a custom state using TypedDict.
- [ ] Create a classifier with Literal categories.
- [ ] Build at least three nodes and one conditional edge.
- [ ] Visualize the graph and compare it with the original drawing.
- [ ] Test every branch and save streamed outputs.
- [ ] Test ambiguous requests and Telugu-English mixed messages.
- [ ] Improve classifier guidance when routing is incorrect.

## Current limitations and next steps

- The Day 6 graph has no conversation memory; each message is handled independently.
- The complete build depends on the Day 5 setup and tools.
- Day 7 introduces checkpointing and owner approval; Day 8 extends the system with a supervisor and another agent.
- The examples in this README are adapted from the lesson; live API calls and tests have not been executed here.

## Key takeaway

Use workflows to control the overall process and specialized agents to handle tasks requiring judgment. LangGraph provides shared state, explicit routing and observable execution.

## Source

Day 6 · Workflows, planning and LangGraph — AI Agents Workshop tutorial, Level 3, Sweet Crumbs Home Bakery case study.
