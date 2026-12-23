

# Step 1: Create a decorator
def my_decorator(func):

    def wrapper():

        print("Before function execution")

        func()

        print("After function execution")

    return wrapper

# Step 2: Apply the decorator

# method one
def greet():
    print("Hello World from decorator method one!")


greet = my_decorator(greet)

greet()

# method two
@my_decorator
def greet():
    print("Hello World from decorator method two!")

greet() 


# Decorators with function arguments
def argument_decorator(func):

    def wrapper(*args, **kwargs):

        print("Before function execution")

        result = func(*args, **kwargs)

        print("After function execution")

        return result

    return wrapper

@argument_decorator
def add(a, b):
    return a + b

print(add(10, 20))

# Preserving function metadata with @wraps
from functools import wraps


def my_decorator(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        return func(*args, **kwargs)

    return wrapper


@my_decorator
def multiply(a, b):
    """Multiply two numbers."""
    return a * b


print(multiply.__name__)
print(multiply.__doc__)

# Part 3 — Practical decorators
# 10. Logging decorator
# Logging is essential for production applications.

import logging
from functools import wraps

logging.basicConfig(level=logging.INFO)


def log_execution(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        logging.info("Starting %s", func.__name__)

        result = func(*args, **kwargs)

        logging.info("Completed %s", func.__name__)

        return result

    return wrapper


@log_execution
def process_payment(amount):

    print(f"Processing payment: ${amount}")

    return "SUCCESS"


process_payment(500)

# 11. Performance monitoring decorator
# This decorator measures how long a function takes to execute.

import time
from functools import wraps


def measure_time(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        start = time.perf_counter()

        try:
            return func(*args, **kwargs)

        finally:
            end = time.perf_counter()

            duration = end - start

            print(
                f"{func.__name__} took "
                f"{duration:.4f} seconds"
            )

    return wrapper


@measure_time
def generate_embedding():

    time.sleep(2)

    return "Embedding generated"


print(generate_embedding())

# 12. Authentication decorator

from functools import wraps


def require_authentication(func):

    @wraps(func)
    def wrapper(user, *args, **kwargs):

        if not user.get("authenticated"):
            raise PermissionError("Access denied")

        return func(user, *args, **kwargs)

    return wrapper


@require_authentication
def get_account(user):

    return f"Welcome {user['name']}"


user = {
    "name": "John",
    "authenticated": True
}

print(get_account(user))

# 13. Exception handling decorator
import logging
from functools import wraps


def handle_exception(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        try:
            return func(*args, **kwargs)

        except Exception:

            logging.exception(
                "Function %s failed",
                func.__name__
            )

            raise

    return wrapper


@handle_exception
def divide(a, b):

    return a / b


divide(10, 0)


# Part 4 — Advanced decorators
# 14. Decorators that accept parameters
# Sometimes we want to configure the behavior of a decorator.

from functools import wraps


def repeat(times):

    def decorator(func):

        @wraps(func)
        def wrapper(*args, **kwargs):

            for _ in range(times):
                func(*args, **kwargs)

        return wrapper

    return decorator


@repeat(times=3)
def greet():
    print("Hello")


greet()