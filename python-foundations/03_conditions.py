confidence = 0.87

if confidence >= 0.90:
    print("High confidence")

elif confidence >= 0.70:
    print("Human review required")

else:
    print("Insufficient confidence")