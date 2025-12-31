#!/usr/bin/env python3
"""
SentenceML - Interactive Text Extraction Demo

Run: python main.py
"""

import sys
from pathlib import Path

# Add src directory to path for development
sys.path.insert(0, str(Path(__file__).parent / "src"))

from sentenceml import SentenceML


def main():
    print("=" * 50)
    print("  SentenceML - Interactive Demo")
    print("=" * 50)
    print()

    # Initialize with predefined patterns
    sml = SentenceML()

    # Add useful patterns with regex constraints for precise extraction
    sml.add_pattern('order_number',
                   ['order #', 'order number ', 'order:', 'ref:', 'order number:', 'order no.', 'order no:'],
                   [' has', ' was', ' is', ' placed', ' confirmed', ' shipped', '.', ',', ' -', ' for'],
                   regex=r'\d+')  # Only extract digits

    sml.add_pattern('price',
                   ['total: ', 'totals ', 'price: ', 'cost: ', 'amount: ', 'amount of ', 'for '],
                   [' USD', ' EUR', ' GBP', ' RON', ' including', ' plus', ' total', ' each', '.', '\n'],
                   regex=r'[$€£¥]?\s*\d+(?:[.,]\d{1,2})?(?:\s*(?:USD|EUR|GBP|RON|lei))?')  # Currency + number + optional currency code

    sml.add_pattern('email',
                   ['email: ', 'contact: ', 'mail: ', 'e-mail: ', 'email ', 'contact ', 'by ', 'from '],
                   [' with', ' for', ' has', ' and', ' ', ',', '\n'],
                   regex=r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}')  # Email regex

    sml.add_pattern('tracking',
                   ['tracking: ', 'track #', 'tracking #', 'tracking number:', 'shipment: '],
                   [' ', '.', ',', '\n'],
                   regex=r'[A-Z0-9]{8,}')  # Tracking numbers are typically alphanumeric

    sml.add_pattern('date',
                   ['date: ', 'on ', 'dated ', 'placed on '],
                   [' has', ' was', ' is', ' at', ' will', ' and', '\n'],
                   regex=r'(?:\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2},? \d{4}|\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4})')  # Various date formats

    print("Loaded patterns:", sml.list_patterns())
    print()
    print("Type sentences and I will extract important data.")
    print("Examples:")
    print('  - "Order #12345 has been shipped"')
    print('  - "Total: 99.99 EUR"')
    print('  - "Contact support@company.com for help"')
    print()
    print("Special commands:")
    print("  /entities - Extract entities (email, phone, etc)")
    print("  /add      - Add new pattern")
    print("  /list     - List patterns")
    print("  /train    - Train from examples")
    print("  /quit     - Exit")
    print()
    print("-" * 50)

    while True:
        try:
            text = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not text:
            continue

        if text == '/quit' or text == '/exit':
            print("Goodbye!")
            break

        elif text == '/list':
            print(f"Active patterns: {sml.list_patterns()}")

        elif text == '/entities':
            text = input("Text for entity extraction: ").strip()
            if text:
                entities = sml.extract_entities(text)
                print("\nEntities found:")
                for etype, values in entities.items():
                    if values:
                        print(f"  {etype}: {values}")

        elif text == '/add':
            name = input("  Pattern name: ").strip()
            prefixes = input("  Prefixes (comma separated): ").strip().split(',')
            suffixes = input("  Suffixes (comma separated): ").strip().split(',')
            prefixes = [p.strip() for p in prefixes if p.strip()]
            suffixes = [s.strip() for s in suffixes if s.strip()]
            if name and prefixes and suffixes:
                sml.add_pattern(name, prefixes, suffixes)
                print(f"  Pattern '{name}' added!")
            else:
                print("  Incomplete data!")

        elif text == '/train':
            print("  Enter examples (format: text|||label:value)")
            print("  Empty line to finish")
            examples = []
            while True:
                line = input("  ").strip()
                if not line:
                    break
                if '|||' in line:
                    t, labels_str = line.split('|||', 1)
                    labels = {}
                    for lbl in labels_str.split(','):
                        if ':' in lbl:
                            k, v = lbl.split(':', 1)
                            labels[k.strip()] = v.strip()
                    if labels:
                        examples.append((t.strip(), labels))
            if examples:
                sml.train(examples)
                print(f"  Trained with {len(examples)} examples!")

        else:
            # Normal extraction with patterns
            result = sml.extract(text)

            # Also extract entities (email, phone, etc.) using regex
            entities = sml.extract_entities(text)

            # Merge results - add entities that weren't found by patterns
            if 'EMAIL' in entities and entities['EMAIL'] and 'email' not in result:
                result['email'] = entities['EMAIL'][0]
            if 'PHONE' in entities and entities['PHONE'] and 'phone' not in result:
                result['phone'] = entities['PHONE'][0]
            if 'URL' in entities and entities['URL'] and 'url' not in result:
                result['url'] = entities['URL'][0]
            # Use MONEY entity if pattern didn't capture currency symbol
            if 'MONEY' in entities and entities['MONEY']:
                money = entities['MONEY'][0]
                if 'price' not in result:
                    result['price'] = money
                elif result['price'] and not any(c in result['price'] for c in '$€£¥'):
                    # Pattern found number but no currency, use MONEY entity instead
                    result['price'] = money

            if result:
                print("\nExtracted data:")
                for key, value in result.items():
                    print(f"  {key}: {value}")
            else:
                print("\n(No data found to extract)")


if __name__ == "__main__":
    main()
