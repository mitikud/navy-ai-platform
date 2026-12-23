import hashlib

def clean_text(text: str) -> str:

    if not isinstance(text, str):

        raise TypeError(
            "Text must be a string"
        )

    return " ".join(text.split())

def generate_content_hash(text: str) -> str:

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()