# Lesson 2.14 — Asynchronous programming
# 1. What is asynchronous programming?
# Asynchronous programming allows a program to perform other work while waiting for operations such as network requests.

# Synchronous example

import time


def call_model(name):

    time.sleep(2)

    return f"{name} completed"


start = time.perf_counter()

print(call_model("Model A"))
print(call_model("Model B"))
print(call_model("Model C"))

print(time.perf_counter() - start)


# Asynchronous example
import asyncio
import time


async def call_model(name):

    await asyncio.sleep(2)

    return f"{name} completed"


async def main():

    start = time.perf_counter()

    results = await asyncio.gather(
        call_model("Model A"),
        call_model("Model B"),
        call_model("Model C")
    )

    print(results)

    print(time.perf_counter() - start)


asyncio.run(main())

# Controlling concurrency
import asyncio


semaphore = asyncio.Semaphore(3)


async def process_document(document):

    async with semaphore:

        await asyncio.sleep(1)

        return f"Processed {document}"


async def main():

    documents = [
        f"DOC-{index}"
        for index in range(10)
    ]

    results = await asyncio.gather(
        *[
            process_document(document)
            for document in documents
        ]
    )

    print(results)


asyncio.run(main())