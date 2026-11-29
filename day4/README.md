# Day 4 – Tools, Structured Output and Google Sheets

**AI Agents Workshop · Level 2 · Single Agent · Day 4 (Session 2 of 3)**

This lesson extends the **Sweet Crumbs Home Bakery** assistant. On Day 3, the assistant could answer using facts in its prompt. In this session, it learns to use Python tools to look up prices and opening hours, validate order details, and save confirmed orders to a Google Sheet.

The lesson is designed for **Google Colab** and uses a trainer-led / student-practice format.

## Learning goals

By the end of this session, you should be able to:

- Explain why an agent needs tools for live facts, actions, and exact calculations.
- Describe the function-calling loop: model requests a tool, your code executes it, and the result is returned to the model.
- Create LangChain tools with `@tool`, clear names, type hints, and useful docstrings.
- Build an agent with `create_agent` and inspect its message trace.
- Recognize API rate-limit errors (`429`) and handle failures politely.
- Define and validate structured records with Pydantic.
- Connect Google Colab to Google Sheets using `gspread`.
- Combine validation, calculation, and saving in a `log_order` tool.

## Lesson outline

| Topic | Subject | Main idea |
|---|---|---|
| 1 | Why agents need tools | Tools provide fresh facts, actions, and reliable exact work. |
| 2 | How function calling works | The model requests a tool; your program runs it. |
| 3 | Writing good tools | Use `@tool`, clear `snake_case` names, type hints, and docstrings. |
| 4 | The agent with tools | Use `create_agent`, `.invoke()`, and inspect the trace. |
| 5 | Rate limits and tool errors | Understand `429`, retries, smaller tests, and `try/except`. |
| 6 | Structured output with Pydantic | Define fields, types, and validation rules for clean data. |
| 7 | Saving to Google Sheets | Use `gspread` and `append_row()` to store orders. |
| 8 | Putting it together | Validate, calculate, save, and confirm an order with `log_order`. |

## 1. Why agents need tools

An LLM produces text based on what it learned and what is included in its prompt. It cannot independently know changing business data or perform an external action. A tool is a Python function that the application makes available to the model.

For Sweet Crumbs:

- `get_price` looks up menu prices and calculates totals.
- `is_open` checks the bakery's opening hours.
- `log_order` saves a confirmed order.

**Key point:** the model decides when a tool is needed; the Python function performs the work.

## 2. How function calling works

1. Your application sends the conversation and descriptions of available tools to the model.
2. If a tool is needed, the model returns a tool-call request with arguments.
3. Your Python code executes the requested function.
4. Your application adds the tool result to the messages.
5. The model is called again and writes the response for the user.

The model requests the tool; it does not execute your Python code. Your application remains in control of execution.

## 3. Writing good tools with `@tool`

In LangChain, `@tool` turns a normal Python function into a tool. The model uses the function name, type hints, and docstring to understand when and how to call it.

```python
from langchain.tools import tool

MENU = {
    "plum cake": 500,
    "chocolate cake": 650,
    "cupcake": 80,
}

@tool
def get_price(item: str, qty: int = 1) -> str:
    """Get the total price in rupees for a quantity of one menu item.

    Args:
        item: Menu item, e.g. "plum cake", "chocolate cake" or "cupcake"
        qty: How many the customer wants
    """
    price = MENU.get(item.lower().strip())
    if price is None:
        return f"'{item}' is not on the menu. We have: {', '.join(MENU)}."
    return f"{qty} x {item} = Rs {price * qty}"
```

Good tool-writing practices:

- Choose a specific `snake_case` name that describes the task.
- Add type hints for inputs and outputs.
- Write a docstring that explains what the tool does and when to use it.
- Return a helpful message for unsupported input instead of crashing.

## 4. The agent with tools: `create_agent`

`create_agent` receives a model, a list of tools, and a system prompt. It runs the agent's think → act → observe loop.

```python
from langchain.agents import create_agent

agent = create_agent(
    model=llm,
    tools=[get_price, is_open],
    system_prompt=SYSTEM,
)

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "Are you open on Sunday? And how much for 2 chocolate cakes?",
    }]
})

for message in result["messages"]:
    message.pretty_print()  # Show the complete trace

print(result["messages"][-1].content)  # Final answer
```

`result["messages"]` contains the conversation trace: the user's question, tool calls, tool results, and the final assistant response. `[-1]` selects the last message, and `.content` accesses its content.

Reading the trace helps you debug whether the agent selected the wrong tool, passed incorrect arguments, or received an unexpected tool result. Each model call also uses tokens.

## 5. Rate limits and tool errors

An API may limit the number of requests or tokens allowed in a period. An agent can make multiple model calls for one user question, so it may reach a limit faster than a simple chat request.

- **429 – Too Many Requests:** the request limit has been exceeded.
- `max_retries` can retry temporary failures, but it cannot guarantee that a request will succeed.
- Use a separate API key per student when limits are per account.
- Test with a few small requests and avoid unnecessarily long conversation histories.
- Wrap agent calls in `try/except` and show users a polite fallback message.

```python
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3,
)

try:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    answer = result["messages"][-1].content
except Exception as e:
    print("Agent error:", e)  # Developer-facing detail
    answer = "Sorry, I'm a little busy. Please try again in a minute."
```

The HTML lesson's rate-limit simulator uses **6 requests per 10 seconds as an example**, not as a statement of Groq's actual limit.

## 6. Structured output with Pydantic

Asking a model to “reply in JSON” does not by itself guarantee that the response has the required fields, types, or valid values. Pydantic defines a data model and validates the result. LangChain's `with_structured_output()` can request output in that shape.

```python
from typing import Literal
from pydantic import BaseModel, Field

class Order(BaseModel):
    """A cake order taken from a customer's chat message."""
    name: str = Field(description="Customer's first name")
    item: Literal["plum cake", "chocolate cake", "cupcake"] = Field(
        description="Menu item"
    )
    qty: int = Field(description="How many", ge=1)
    date: str = Field(description="Pickup date as the customer said it")
    eggless: bool = Field(description="True if the customer asked for eggless")

extractor = llm.with_structured_output(Order)
order = extractor.invoke(
    "hi ravi here, need 2 plum cakes for 24th dec, eggless pls"
)

print(order)
print(order.qty * 500)
```

In this example:

- `str`, `int`, and `bool` define field types.
- `Literal[...]` restricts `item` to the listed menu choices.
- `ge=1` requires the quantity to be at least one.
- Invalid or missing values are rejected during validation rather than silently accepted.

## 7. Saving to Google Sheets

The lesson uses `gspread` in Google Colab. Authenticate with Google, create a client, open or create a spreadsheet, and append rows.

```python
from google.colab import auth
auth.authenticate_user()

import gspread
from google.auth import default

creds, _ = default()
gc = gspread.authorize(creds)

sh = gc.create("Sweet Crumbs Orders")  # First run only
# Later, use: sh = gc.open("Sweet Crumbs Orders")
ws = sh.sheet1

ws.append_row(["name", "item", "qty", "date", "eggless", "total"])
ws.append_row(["Ravi", "plum cake", 2, "24 Dec", "yes", 1000])
```

`append_row([...])` adds one row at the bottom of the worksheet. Keep the column order consistent for every order. The sheet persists after the Colab session and can be viewed in the Google Sheets app.

The lesson notes that the later VS Code workflow will use a service-account key file instead of Colab's interactive Google sign-in.

## 8. Putting it together: the `log_order` tool

The `log_order` tool validates a confirmed order, calculates the total, appends a row to the sheet, and returns a confirmation.

```python
@tool
def log_order(
    name: str,
    item: str,
    qty: int,
    date: str,
    eggless: bool,
) -> str:
    """Save a confirmed cake order to the Orders sheet.

    Use only when the customer has given their name, item, quantity and pickup date.
    """
    try:
        order = Order(
            name=name,
            item=item.lower().strip(),
            qty=qty,
            date=date,
            eggless=eggless,
        )
    except Exception as e:
        return f"Could not save the order: {e}. Ask the customer to correct it."

    total = MENU[order.item] * order.qty
    ws.append_row([
        order.name,
        order.item,
        order.qty,
        order.date,
        "yes" if order.eggless else "no",
        total,
    ])
    return (
        f"Saved: {order.qty} x {order.item} for {order.name} "
        f"on {order.date}, Rs {total}."
    )
```

The agent should call this tool only after it has the customer's name, menu item, quantity, and pickup date. If information is missing, it should ask the customer first. The tool validates the values again before writing to the sheet, protecting the stored data from invalid model output.

## Build the Sweet Crumbs agent in Colab

The HTML lesson assembles the project in four cells.

### Cell 1 – Setup

- Install `langchain`, `langchain-groq`, and `gspread`.
- Store the Groq API key in Colab Secrets as `GROQ_API_KEY`.
- Initialize `ChatGroq` with the lesson's model and retry settings.
- Authenticate Google and connect with `gspread`.
- Create the `Sweet Crumbs Orders` spreadsheet and add the header row. Run the create step once; use `gc.open(...)` on later runs.

### Cell 2 – Data, model, and tools

- Define the `MENU` and `HOURS` dictionaries.
- Define the Pydantic `Order` model.
- Create the `get_price`, `is_open`, and `log_order` tools.

### Cell 3 – The agent

- Define the Sweet Crumbs system prompt.
- Create the agent with `create_agent(model=llm, tools=[get_price, is_open, log_order], system_prompt=SYSTEM)`.
- Maintain the message history and return the last message's content from the `chat()` function.

### Cell 4 – Inspect the trace

```python
for message in history:
    message.pretty_print()
```

This displays the question → tool calls → tool results → answers sequence.

## Test cases from the lesson

Try these customer messages and check that invalid orders are not written to the sheet:

1. Ask for a **“donut”**, which is not on the menu. The agent should explain the available items.
2. Request an order without providing a **pickup date**. The agent should ask for the missing detail rather than saving an incomplete order.
3. Try to order **0 cupcakes**. Pydantic should reject a quantity below one.
4. Ask about Sunday hours and the price of two chocolate cakes. The agent should use `is_open` and `get_price`, rather than guessing.

Add these cases to the `tests.csv` created on Day 3, as the lesson suggests.

## Your practice tasks

- Convert the two functions from your own business homework into `@tool` functions with clear docstrings.
- Create a Pydantic model for one business record (for example, an admission enquiry, tailoring order, or booking).
- Test `with_structured_output` using five messy customer messages.
- Create a Google Sheet and a `log_...` tool for your business record.
- Rename one tool to `tool1` and give it the vague docstring “does stuff”. Observe whether the agent still selects it correctly, then restore the clear name and description.
- Use `pretty_print()` to inspect one question and count the tool calls and model calls.
- Prepare 15–20 facts about your business (policies, timings, delivery areas, and FAQs) in a text file for the next lesson on RAG.

## Quick revision

| Concept | Remember |
|---|---|
| Tools | Python functions for fresh facts, actions, and exact work. |
| Function calling | The model requests; your code executes; the result returns as a tool message. |
| Good tool design | Clear name, type hints, and a docstring explaining when to use it. |
| `create_agent` | Combines a model, tools, and system prompt; `.invoke()` runs the agent. |
| Agent trace | `result["messages"]` shows the steps; `result["messages"][-1].content` gives the final message content. |
| Rate limits | `429` means too many requests; use retries, smaller tests, and error handling. |
| Pydantic | Defines fields, types, and validation rules for structured data. |
| Google Sheets | `ws.append_row([...])` adds one record row. |
| `log_order` | Validate → calculate → save → confirm; only save complete orders. |

## Prerequisites and notes

- A Google Colab notebook.
- A Groq API key stored in Colab Secrets as `GROQ_API_KEY`.
- A Google account for Colab authentication and Google Sheets access.
- Python packages used by the lesson: `langchain`, `langchain-groq`, `gspread`, and `pydantic` (Pydantic is used by the structured-output examples and may be installed as a dependency).

The HTML lesson's footer states that its LangChain examples reflect documentation as of **November 2026** and that libraries can change. Run the build in your environment and check current package documentation if an API has changed. The sample menu prices and opening hours are illustrative Sweet Crumbs case-study data, not real business information.
