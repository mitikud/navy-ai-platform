# 6. Filtering data

transactions = [
    {"id": 1, "amount": 500},
    {"id": 2, "amount": 15000},
    {"id": 3, "amount": 300},
    {"id": 4, "amount": 25000}
]

large_transactions = [
    transaction
    for transaction in transactions
    if transaction["amount"] > 10000
]

print(large_transactions)