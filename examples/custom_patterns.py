"""
SentenceML - Custom Patterns for Different Use Cases

Run from project root: python examples/custom_patterns.py
"""

import sys
from pathlib import Path

# Add src directory to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sentenceml import SentenceML


def ecommerce_example():
    """E-commerce order processing."""
    print("\n" + "=" * 50)
    print("E-commerce Order Processing")
    print("=" * 50)

    sml = SentenceML()

    # E-commerce patterns
    sml.add_pattern("order_id", ["order #", "order:", "ref:"], ["has", "was", ".", ","])
    sml.add_pattern("product", ["product:", "item:", "ordered"], [".", ",", "-", "qty"])
    sml.add_pattern("quantity", ["qty:", "quantity:", "x"], [".", ",", " "])
    sml.add_pattern("total", ["total:", "amount:", "sum:"], ["USD", "EUR", ".", "$"])
    sml.add_pattern("shipping", ["shipping:", "delivery:"], [".", ",", "-"])

    emails = [
        "Order #ORD-2024-001 - Product: iPhone 15 Pro - Qty: 1 - Total: $999.00 USD",
        "Your order: REF-55555 has shipped. Shipping: Express 2-day delivery.",
    ]

    for email in emails:
        print(f"\nInput: {email}")
        results = sml.extract(email)
        for k, v in results.items():
            print(f"  {k}: {v}")


def support_ticket_example():
    """Customer support ticket processing."""
    print("\n" + "=" * 50)
    print("Support Ticket Processing")
    print("=" * 50)

    sml = SentenceML()

    # Support patterns
    sml.add_pattern("ticket_id", ["ticket #", "ticket:", "case #", "case:"], [".", "-", ",", " "])
    sml.add_pattern("priority", ["priority:", "urgency:", "level:"], [".", ",", "-", " "])
    sml.add_pattern("category", ["category:", "type:", "dept:"], [".", ",", "-"])
    sml.add_pattern("customer_id", ["customer #", "user #", "account:"], [".", ",", "-", " "])

    tickets = [
        "Ticket #TKT-98765 - Priority: HIGH - Category: Billing - Customer # C12345",
        "Case: SUP-001 - Urgency: Medium - Type: Technical Support",
    ]

    for ticket in tickets:
        print(f"\nInput: {ticket}")
        results = sml.extract(ticket)
        for k, v in results.items():
            print(f"  {k}: {v}")


def invoice_example():
    """Invoice data extraction."""
    print("\n" + "=" * 50)
    print("Invoice Processing")
    print("=" * 50)

    sml = SentenceML()

    # Invoice patterns
    sml.add_pattern("invoice_no", ["invoice #", "inv:", "factura:"], [".", ",", "dated", "-"])
    sml.add_pattern("amount", ["total:", "amount:", "suma:"], ["USD", "EUR", "RON", ".", ","])
    sml.add_pattern("due_date", ["due:", "due date:", "scadenta:"], [".", ",", "-"])
    sml.add_pattern("vendor", ["from:", "vendor:", "supplier:"], [".", ",", "-", "\n"])

    invoices = [
        "Invoice #INV-2024-001 - From: Acme Corp - Total: 1500.00 EUR - Due: 2024-02-15",
        "Factura: FAC-999 - Suma: 2500 RON - Scadenta: 01/03/2024",
    ]

    for invoice in invoices:
        print(f"\nInput: {invoice}")
        results = sml.extract(invoice)
        for k, v in results.items():
            print(f"  {k}: {v}")


def entity_extraction_example():
    """Built-in entity extraction."""
    print("\n" + "=" * 50)
    print("Named Entity Extraction")
    print("=" * 50)

    sml = SentenceML()

    texts = [
        "Contact John at john.smith@company.com or call +1-555-123-4567",
        "Visit https://example.com for more info. Price: $99.99",
        "Meeting scheduled for 2024-01-15. Total attendees: 25",
    ]

    for text in texts:
        print(f"\nInput: {text}")
        entities = sml.extract_entities(text)
        for entity_type, values in entities.items():
            print(f"  {entity_type}: {values}")


def main():
    ecommerce_example()
    support_ticket_example()
    invoice_example()
    entity_extraction_example()


if __name__ == "__main__":
    main()
