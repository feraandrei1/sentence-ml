# Contributing to SentenceML

Thank you for your interest in contributing!

## How to Contribute

### Reporting Issues

1. Check existing issues first
2. Create a new issue with:
   - Clear description
   - Steps to reproduce
   - Example input/output
   - Environment details

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make changes
4. Add tests
5. Commit: `git commit -m "Add: description"`
6. Push: `git push origin feature/your-feature`
7. Create Pull Request

## Development Setup

```bash
git clone https://github.com/feraandrei1/sentence-ml.git
cd sentence-ml
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e ".[dev]"
pytest tests/
```

## Coding Standards

- Follow PEP 8
- Use type hints
- Write docstrings
- Add unit tests for new features

## Questions?

Open an issue with the "question" label.
