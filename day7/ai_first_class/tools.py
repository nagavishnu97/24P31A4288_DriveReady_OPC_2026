import csv
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3
)

MENU = {
    "plum cake": 500,
    "chocolate cake": 650,
    "cupcake": 80
}


def save_order(
    order: dict,
    path: str = "data/orders.csv"
) -> None:

    os.makedirs("data", exist_ok=True)

    is_new = not os.path.exists(path)

    with open(path, "a", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name", "item", "qty",
                "date", "eggless", "total"
            ]
        )

        if is_new:
            writer.writeheader()

        writer.writerow(order)