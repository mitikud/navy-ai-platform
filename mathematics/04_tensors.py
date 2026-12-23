tensor = [
    [
        [0.2, 0.8, 0.1],
        [0.4, 0.2, 0.3],
        [0.9, 0.1, 0.5],
        [0.1, 0.3, 0.2]
    ],
    [
        [0.8, 0.1, 0.7],
        [0.2, 0.4, 0.1],
        [0.6, 0.3, 0.9],
        [0.1, 0.9, 0.5]
    ]
]

batch_size = len(tensor)

sequence_length = len(tensor[0])

embedding_dimension = len(tensor[0][0])

print("Batch size:", batch_size)

print("Sequence length:", sequence_length)

print("Embedding dimension:", embedding_dimension)

print(
    "Shape:",
    (
        batch_size,
        sequence_length,
        embedding_dimension
    )
)