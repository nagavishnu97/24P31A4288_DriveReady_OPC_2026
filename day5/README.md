# Day 5 – Memory and RAG

**AI Agents Workshop | Level 2: Single Agent | Sweet Crumbs Home Bakery**

## Overview

Day 5 extends the Day 4 bakery assistant with conversation memory and Retrieval-Augmented Generation (RAG). The agent maintains separate customer conversations and searches business policies before answering, without retraining the language model.

## Learning objectives

- Understand conversation memory, customer memory and knowledge.
- Maintain independent conversations using `InMemorySaver` and `thread_id`.
- Understand embeddings, semantic search and vector databases.
- Store and retrieve FAQs using ChromaDB.
- Understand document chunking and overlap.
- Integrate a RAG search tool into the existing LangChain agent.
- Test the completed single-agent system.

## Technology stack

| Technology | Purpose |
| --- | --- |
| Python | Application logic |
| LangChain | Agent creation and tools |
| LangGraph | Checkpointing and conversation state |
| ChromaDB | Vector storage and semantic search |
| Existing Day 4 LLM and tools | Model, prices, opening hours and order logging |
| CSV | Regression test cases |
| Google Colab | Workshop execution environment |

## 1. Three kinds of memory

| Memory | Purpose | Example |
| --- | --- | --- |
| Conversation | Current conversation | Remember a customer's cake quantity |
| Customer | Information across conversations | Remember a recurring preference |
| Knowledge | Business documents and policies | Delivery rules |

Day 5 implements conversation memory and knowledge retrieval. Persistent customer memory is introduced conceptually but is not implemented in this lesson.

## 2. Checkpointer and thread ID

A checkpointer saves agent state, including conversation messages. `InMemorySaver` stores that state in RAM. A `thread_id` identifies which conversation to restore, allowing different customers to chat independently.

The same thread ID continues the same conversation. A different ID selects a separate conversation. In-memory state is lost when the Python process or Colab runtime restarts.

## 3. Why RAG instead of a large prompt?

Putting every business policy in the system prompt increases input tokens and can make relevant information harder to locate. RAG retrieves only a small set of relevant documents for the current question. For a small number of facts, a simple prompt may still be sufficient.

## 4. Embeddings

An embedding represents text as a numerical vector. Texts with similar meanings tend to have similar vectors, even when they use different words. An embedding model produces vectors for semantic search; a language model generates the final response.

## 5. ChromaDB

ChromaDB stores documents and their embeddings in collections. The default embedding function generates vectors automatically, so this lesson does not require a separate embedding API key.

| Method | Purpose |
| --- | --- |
| `get_or_create_collection()` | Open or create a collection |
| `add()` | Insert documents |
| `upsert()` | Insert or update documents |
| `query()` | Retrieve similar documents |
| `count()` | Count stored records |

## 6. Chunking

Chunking divides large documents into smaller passages. Each passage should cover a coherent idea. Overlap preserves some context between neighboring passages.

Example character-based splitter (for longer documents):

```python
def chunk(text: str, size: int = 300, overlap: int = 50) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    pieces, start = [], 0
    while start < len(text):
        pieces.append(text[start:start + size])
        start += size - overlap
    return pieces
```

The default step is 250 characters, with 50 characters of overlap. The validation is an additional safeguard to prevent an invalid step size. Sweet Crumbs uses one FAQ per chunk, so the splitter is not required in its final build.

## 7. RAG workflow

```mermaid
flowchart TD
    A[Customer question] --> B[Agent]
    B --> C[search_faq tool]
    C --> D[ChromaDB query and question embedding]
    D --> E[Top three policy documents]
    E --> F[Agent receives tool results]
    F --> G[LLM generates grounded response]
```

**Retrieval:** find relevant documents. **Augmentation:** supply those documents as tool results in the model context. **Generation:** answer using the retrieved evidence. If the knowledge base does not support an answer, the agent should offer to check with the owner rather than inventing a policy.

## 8. Complete single-agent architecture

| Component | Responsibility |
| --- | --- |
| LLM and system prompt | Reasoning and instructions |
| `get_price` | Menu prices |
| `is_open` | Opening hours |
| `log_order` | Save orders |
| `search_faq` | Policy retrieval |
| `InMemorySaver` | Temporary conversation state |
| `thread_id` | Separate customer conversations |

## Setup and implementation

Start with the working Day 4 notebook, including its configured `llm`, `get_price`, `is_open`, `log_order` and Orders sheet. This is an extension, not a standalone application.

Install ChromaDB in Colab:

```python
!pip install -q chromadb
```

Or in the terminal of your existing VS Code Python environment:

```bash
python -m pip install chromadb
```

### Step 1: Create the knowledge base

The following is a small example of the lesson's FAQ collection. For the full workshop build, load all 12 policies from the HTML (delivery, payment, cancellation, photo cakes, notice, eggless options, allergens, storage, messages, candles, discounts and pickup).

```python
import chromadb

FAQS = {
    "delivery": "We deliver within 5 km. Delivery is Rs 50, free for orders above Rs 1,000.",
    "payment": "UPI and cash are accepted. Orders above Rs 1,000 require a 50% UPI advance.",
    "photo_cake": "Photo cakes and custom designs require 48 hours' notice.",
    "allergens": "Plum cake contains nuts and dried fruit.",
}

client = chromadb.Client()
faq = client.get_or_create_collection(name="sweet_crumbs_faq")
faq.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))
print(faq.count(), "facts stored")
```

### Step 2: Create the retrieval tool

```python
from langchain.tools import tool

@tool
def search_faq(question: str) -> str:
    """Search bakery policies such as delivery, payment, custom cakes and allergens."""
    results = faq.query(query_texts=[question], n_results=3)
    return "\n".join(results["documents"][0])
```

ChromaDB embeds the question and retrieves the three closest documents. The tool returns their text, not their numerical vectors.

### Step 3: Integrate memory and retrieval

```python
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

SYSTEM = """You are the Sweet Crumbs Home Bakery assistant.
Use get_price for prices and is_open for timings. Do not guess.
For policy questions, use search_faq and answer from its results.
If the information is missing, say you will check with the owner.
Before logging an order, collect name, item, quantity and pickup date.
Keep replies friendly, under 60 words, in English or Telugu matching the customer.
"""

agent = create_agent(
    model=llm,
    tools=[get_price, is_open, log_order, search_faq],
    system_prompt=SYSTEM,
    checkpointer=InMemorySaver(),
)

def chat(thread_id: str, text: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": text}]},
            config,
        )
        return result["messages"][-1].content
    except Exception as e:
        print("Agent error:", e)
        return "Sorry, please try again in a minute."
```

### Step 4: Test conversation memory and RAG

```python
print(chat("ravi", "Hi, I'm Ravi. My order is Rs 1300. Do you deliver?"))
print(chat("ravi", "Does plum cake contain nuts?"))
print(chat("sravani", "How much notice is needed for a photo cake?"))
print(chat("ravi", "What is my name and will I pay for delivery?"))
```

Expected behavior: Ravi's name and order amount are remembered in his thread, the delivery policy is retrieved from the collection, and Sravani's conversation remains separate.

## Testing and evaluation

Append the following cases to the existing `tests.csv` (keep its original `question,must_include` header):

```csv
Do you deliver?,5 km
Is the plum cake nut-free?,nuts
How much notice for a photo cake?,48
Can I pay by UPI?,UPI
Do you sell biryani?,check with the owner
```

Run the Day 3 test runner, adapted to call `chat()` with a fresh thread ID for each question. Also manually test a paraphrased policy question, an unsupported question, a follow-up, and isolation between two threads.

**Target pass rate:** at least 80%. Actual pass rate: not recorded; execute the tests and record your result. Keyword checks are a basic evaluation and do not guarantee factual correctness.

## Independent assignment (30%)

- [ ] Prepare 15–20 facts for your own business.
- [ ] Load one fact per chunk into ChromaDB.
- [ ] Create a search tool with a descriptive docstring.
- [ ] Add the tool and checkpointer to the Day 4 agent.
- [ ] Test two different thread IDs.
- [ ] Test unsupported questions and refine the system rules if needed.
- [ ] Run regression tests and record the pass rate (target: 80% or higher).
- [ ] Draw the workflow for one customer request.

## Limitations

- Conversation and FAQ data are stored in memory in this implementation.
- Similarity search can return irrelevant documents; RAG does not guarantee factual accuracy.
- The README includes a reduced FAQ example and assumes the Day 4 components already exist.
- Code is presented as a learning implementation; successful execution has not been verified.

## Conclusion

Day 5 combines a language model, system instructions, tools, conversation memory and a searchable knowledge base into a single agent. Memory retains conversation context, while RAG retrieves external business knowledge. Day 6 moves toward LangGraph workflows and multi-agent systems.

## Source

AI Agents Workshop, Day 5: *Memory and RAG — an agent that remembers and looks things up* (provided HTML tutorial).
