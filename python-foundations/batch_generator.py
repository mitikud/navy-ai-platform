# This is particularly useful when sending documents to an embedding model in batches.
def batch_generator(data, batch_size):

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    batch = []

    for item in data:
        batch.append(item)

        if len(batch) == batch_size:
            yield batch
            batch = []

    if batch:
        yield batch


for batch in batch_generator(range(1, 11), 3):
    print(batch)