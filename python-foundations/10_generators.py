# List processing
# All values materialized
# Higher memory usage for large collections.

# Generator processing
# Values produced on demand
# Potentially much lower memory usage.

# 2. Generator example

def generate_numbers():

    for number in range(5):
        yield number


generator = generate_numbers()

for number in generator:
    print(number)


import sys

# List comprehension
numbers_list = [x for x in range(1_000_000)]

# Generator expression
numbers_gen = (x for x in range(1_000_000))

print(sys.getsizeof(numbers_list))
print(sys.getsizeof(numbers_gen))

# 7. Infinite generators
# A generator can produce an unlimited sequence without storing every value.
def infinite_counter():
    number = 1

    while True:
        yield number
        number += 1


counter = infinite_counter()

print(next(counter))
print(next(counter))
print(next(counter))

# Although the function contains an infinite loop, each next() call only produces one value.