# Lesson 2.9 — Exception handling
# AI applications interact with external models, databases, networks and cloud services. Any of these dependencies can fail.
# 1. Basic exception handling

try:
    # Executes potentially failing code
    amount = float("invalid")

except ValueError as error:
    # Handles a specific exception
    print(f"Invalid amount: {error}")
else:
    # Runs when no exception occurs
    print(f"Amount: {amount}")
finally:
    # Runs regardless of success or failure
    print("Processing completed")
# raise: Raises an exception


# 2. Custom exceptions

class AIValidationError(Exception):
    pass


class ModelUnavailableError(Exception):
    pass


# Use the exception:
def validate_prompt(prompt: str):

    if not prompt.strip():
        raise AIValidationError(
            "Prompt cannot be empty"
        )

    if len(prompt) > 5000:
        raise AIValidationError(
            "Prompt exceeds application limit"
        )


try:
    validate_prompt("")

except AIValidationError as error:
    print(error)

    # The character limit is an application constraint, not the same as an LLM token limit.

# 3. Enterprise AI error handling
# Failure	Recommended handling
# Invalid user input	Validation error
# Model timeout	Bounded retry or fallback
# Rate limit	Backoff and retry
# Invalid API key	Fail securely and alert
# Model unavailable	Approved fallback or graceful failure
# Invalid model output	Reject or revalidate
# No relevant documents	Abstain from unsupported answers
# Unauthorized access	Deny access and audit
# We will implement retries, circuit breakers and fallback strategies when building the production AI service.