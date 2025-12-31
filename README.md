# SentenceML

Text data extraction using pattern learning. Extract structured data from unstructured text without complex NLP pipelines.

## Installation

```bash
# Clone the repository
git clone https://github.com/feraandrei1/sentence-ml.git
cd sentence-ml

# Install dependencies
pip install -e .
```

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
