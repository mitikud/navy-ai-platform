# Create a document reader
def read_documents(file_path):

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:
            yield line

# Create a cleaning generator
def clean_documents(documents):

    for document in documents:

        cleaned = document.strip().lower()

        if cleaned:
            yield cleaned

# Create a chunking generator
def chunk_documents(documents, chunk_size=4):

    for document in documents:

        words = document.split()

        for i in range(0, len(words), chunk_size):

            chunk = words[i:i + chunk_size]

            yield " ".join(chunk)

# Connect the pipeline
def main():

    documents = read_documents("data/documents.txt")

    cleaned = clean_documents(documents)

    chunks = chunk_documents(cleaned)

    for chunk in chunks:
        print(chunk)


if __name__ == "__main__":
    main()