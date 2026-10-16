def _tokenize_text(text, tokenizer, max_length):
    """Tokenize reports with fixed-length padding and truncation."""
    tokenized = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )
    return tokenized["input_ids"], tokenized["attention_mask"]
