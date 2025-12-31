"""
SentenceML - Training from File Example

Run from project root: python examples/train_from_file.py
"""

import sys
import os
from pathlib import Path

# Add src directory to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sentenceml import SentenceML


def main():
    print("=" * 50)
    print("SentenceML - Training from Examples")
    print("=" * 50)

    # Initialize SentenceML
    sml = SentenceML()

    # Training data - list of (sentence, labels) tuples
    training_data = [
        # Order numbers
        ("Order #12345 has been shipped", {"order_number": "12345"}),
        ("Your order number 67890 is ready", {"order_number": "67890"}),
        ("Order #ABC123 confirmed", {"order_number": "ABC123"}),
        ("Comanda #RO999 a fost plasata", {"order_number": "RO999"}),

        # Prices
        ("Total price: 150.00 USD", {"price": "150.00"}),
        ("The cost is $29.99 for shipping", {"price": "29.99"}),
        ("Suma totala: 99 RON", {"price": "99"}),
        ("Price: 45.50 EUR", {"price": "45.50"}),

        # Emails
        ("Contact us at support@company.com", {"email": "support@company.com"}),
        ("Send to: john.doe@example.org", {"email": "john.doe@example.org"}),

        # Dates
        ("Delivery date: 2024-01-15", {"date": "2024-01-15"}),
        ("Shipped on 15/01/2024", {"date": "15/01/2024"}),
    ]

    print("\nTraining on", len(training_data), "examples...")
    sml.train(training_data)
    print("Training complete!")

    # Test extraction on new sentences
    test_sentences = [
        "Order #99999 confirmed. Total: $45.00 USD",
        "Your comanda #XYZ789 has shipped",
        "Price: 199.99 EUR - Contact: help@store.com",
        "Delivery scheduled for 2024-02-20"
    ]

    print("\n" + "-" * 50)
    print("Testing on new sentences:")
    print("-" * 50)

    for sentence in test_sentences:
        print(f"\nInput: \"{sentence}\"")
        results = sml.extract_detailed(sentence)
        if results:
            for key, data in results.items():
                print(f"  {key}: {data['value']} (confidence: {data['confidence']:.0%})")
        else:
            print("  (no matches)")

    # Save and load model
    print("\n" + "-" * 50)
    print("Saving model...")

    model_path = "trained_model.json"
    sml.save_model(model_path)
    print(f"Model saved to: {model_path}")

    # Load into new instance
    sml2 = SentenceML()
    sml2.load_model(model_path)
    print("Model loaded successfully!")

    # Clean up
    if os.path.exists(model_path):
        os.remove(model_path)


if __name__ == "__main__":
    main()
