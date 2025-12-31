"""
SentenceML - Basic Extraction Example

Run from project root: python examples/basic_extraction.py
"""

import sys
from pathlib import Path

# Add src directory to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sentenceml import SentenceML


def main():
    print("=" * 50)
    print("SentenceML - Basic Extraction Example")
    print("=" * 50)

    # Initialize SentenceML
    sml = SentenceML()

    # Define extraction patterns
    sml.add_pattern(
        name="order_number",
        prefixes=["order #", "order number", "order no.", "comanda #", "comanda:"],
        suffixes=["has been", "was", "is", ".", ",", " -"]
    )

    sml.add_pattern(
        name="price",
        prefixes=["costs", "price:", "total:", "suma:", "cost:", "$"],
        suffixes=["USD", "EUR", "RON", "$", "lei", ".", ","]
    )

    sml.add_pattern(
        name="tracking_number",
        prefixes=["tracking #", "tracking:", "track:"],
        suffixes=[".", ",", " ", "\n"]
    )

    print("\nPatterns registered:", sml.list_patterns())

    # Test sentences
    test_sentences = [
        "Your order #12345 has been shipped.",
        "Order number 67890 is ready for pickup.",
        "Total: 99.99 USD - Thank you for your purchase!",
        "Comanda #ABC123 a fost procesata. Suma: 150 RON",
        "Tracking # TRK789456123. Estimated delivery: 3 days.",
        "Your order #55555 costs $29.99 USD. Tracking: SHIP001"
    ]

    print("\n" + "-" * 50)
    print("Extraction Results:")
    print("-" * 50)

    for sentence in test_sentences:
        print(f"\nInput: \"{sentence}\"")
        results = sml.extract(sentence)
        if results:
            for key, value in results.items():
                print(f"  {key}: {value}")
        else:
            print("  (no matches)")


if __name__ == "__main__":
    main()
