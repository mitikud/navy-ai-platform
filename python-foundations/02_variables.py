# Member information
member_id = 1001
member_name = "Michael"
account_balance = 5500.75
account_active = True

# AI model information
model_name = "banking-intent-classifier"
model_version = "1.0.0"
model_accuracy = 0.95
model_approved = False

print(member_id)
print(member_name)
print(account_balance)
print(account_active)

print(model_name)
print(model_version)
print(model_accuracy)
print(model_approved)

# Checking variable types
print(type(member_id))
print(type(member_name))
print(type(account_balance))
print(type(account_active))

# Type conversion
transaction_amount = "2500"
amount = float(transaction_amount)
print(amount)
print(type(amount))

# 5. Strings
message = "  I want to apply for a loan  "
print(message.lower())
print(message.upper())
print(message.strip())
print(message.replace("loan", "credit card"))
print(message.split())
print(len(message))

# AI data preprocessing example
raw_message = "   HOW DO I APPLY FOR A LOAN?   "
clean_message = raw_message.strip().lower()
print(clean_message)

# 6. String formatting
model_name = "Banking Assistant"
accuracy = 0.9567

print(f"Model: {model_name}")
print(f"Accuracy: {accuracy:.3%}")

# 7. Financial precision
print(0.1 + 0.2)
# Output => 0.30000000000000004

from decimal import Decimal

balance = Decimal("1000.10")
deposit = Decimal("200.20")

new_balance = balance + deposit

print(new_balance)
# Output => 1200.30