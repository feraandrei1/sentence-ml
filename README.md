# SentenceML

Text data extraction using pattern learning. Extract structured data from unstructured text without complex NLP pipelines.

## Installation

```bash
pip install -e .
```

Or for development:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
from sentenceml import SentenceML

sml = SentenceML()

# Define a pattern: what comes before and after the data you want
sml.add_pattern(
    name="order_number",
    prefixes=["order #", "order number"],
    suffixes=["has been", "was", "."]
)

# Extract from text
result = sml.extract("Your order #12345 has been shipped.")
print(result)  # {'order_number': '12345'}
```

## Core Concepts

### Patterns

Patterns define how to find data in text using prefix/suffix context:

```python
sml.add_pattern(
    name="price",
    prefixes=["total:", "price:", "cost:"],
    suffixes=["USD", "EUR", "."],
    regex=r"\d+\.\d{2}"  # Optional: validate format
)

result = sml.extract("Total: 99.50 USD")
print(result)  # {'price': '99.50'}
```

### Training from Examples

Learn patterns automatically from labeled data:

```python
sml = SentenceML()

training_data = [
    ("Invoice #INV-001 for client", {"invoice": "INV-001"}),
    ("Invoice #INV-002 for client", {"invoice": "INV-002"}),
]
sml.train(training_data)

result = sml.extract("Invoice #INV-999 for client")
print(result)  # {'invoice': 'INV-999'}
```

### Entity Extraction

Extract common entities (email, phone, URL, money, dates) using built-in regex:

```python
sml = SentenceML()

entities = sml.extract_entities("Contact john@example.com or call +1-555-123-4567")
print(entities)
# {'EMAIL': ['john@example.com'], 'PHONE': ['+1-555-123-4567']}
```

## API Reference

### `SentenceML(case_sensitive=False, use_ner=False, confidence_threshold=0.5)`

- `case_sensitive`: Enable case-sensitive matching
- `use_ner`: Enable spaCy NER (requires `pip install spacy`)
- `confidence_threshold`: Minimum confidence for extractions (0.0-1.0)

### Methods

| Method | Description |
|--------|-------------|
| `add_pattern(name, prefixes, suffixes, regex=None)` | Add extraction pattern |
| `remove_pattern(name)` | Remove a pattern |
| `list_patterns()` | List registered patterns |
| `train(data)` | Train from labeled examples |
| `extract(text)` | Extract data from text |
| `extract_detailed(text)` | Extract with confidence scores |
| `extract_entities(text)` | Extract built-in entities |
| `extract_batch(texts)` | Process multiple texts |
| `save_model(path)` | Save model to file |
| `load_model(path)` | Load model from file |

### Built-in Entity Types

- `EMAIL` - Email addresses
- `PHONE` - Phone numbers
- `URL` - Web URLs
- `DATE` - Dates in various formats
- `MONEY` - Currency amounts
- `NUMBER` - Numeric values

## Examples

Run the interactive demo:

```bash
python main.py
```

Or check the examples directory:

```bash
python examples/basic_extraction.py
python examples/train_from_file.py
python examples/custom_patterns.py
```

## Use Cases

- Order processing: Extract order IDs, prices, tracking numbers
- Invoice parsing: Extract invoice numbers, amounts, dates
- Support tickets: Extract ticket IDs, priorities, customer info
- Email processing: Extract contact details, references

## Testing

```bash
pytest tests/
```

## License

MIT
