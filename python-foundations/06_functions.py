# Lesson 2.6 — Functions and lambda expressions
# 1. What is a function?
# A function is a reusable block of code that performs a particular task.

# 2. Default parameters

def generate_prompt(question, role="Banking Assistant"):
    return f"""
    You are a {role}.

    Answer the following question:

    {question}
    """


prompt = generate_prompt("How do I apply for a loan?")

print(prompt)

# 3. Keyword arguments
# Keyword arguments improve readability when functions accept multiple configuration values.

def configure_model(name, temperature, max_tokens):
    print(name)
    print(temperature)
    print(max_tokens)


configure_model(
    name="banking-assistant",
    temperature=0.2,
    max_tokens=500
)


# 4. Variable arguments

# *args
# Accepts a variable number of positional arguments.

def calculate_total(*amounts):
    return sum(amounts)


print(calculate_total(100, 200, 300))

# **kwargs
# Accepts a variable number of keyword arguments.

def register_model(**metadata):
    for key, value in metadata.items():
        print(f"{key}: {value}")


register_model(
    name="banking-assistant",
    version="1.0",
    owner="AI Engineering",
    status="Development"
)