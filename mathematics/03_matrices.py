members = [
    [35, 85000, 15000],
    [42, 95000, 25000],
    [28, 60000, 5000]
]

rows = len(members)

columns = len(members[0])

print(f"Matrix shape: {rows} x {columns}")

# First member
print(members[0])

# Second member's income
print(members[1][1])

# Third member's balance
print(members[2][2])