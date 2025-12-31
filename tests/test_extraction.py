"""
Unit tests for SentenceML extraction functionality.
"""

import pytest
import sys
from pathlib import Path

# Add src directory to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sentenceml import SentenceML


class TestPatternExtraction:
    """Test pattern-based extraction."""

    def setup_method(self):
        """Set up test fixtures."""
        self.sml = SentenceML()
        self.sml.add_pattern(
            'order_number',
            ['order #', 'order number '],
            [' has', ' was', ' is', '.', ',']
        )
        self.sml.add_pattern(
            'price',
            ['total: ', 'price: '],
            [' USD', ' EUR', '.']
        )

    def test_extract_order_number(self):
        """Test order number extraction."""
        result = self.sml.extract("Order #12345 has been shipped.")
        assert result.get('order_number') == '12345'

    def test_extract_price(self):
        """Test price extraction."""
        result = self.sml.extract("Total: 99.99 USD")
        assert result.get('price') == '99.99'

    def test_extract_multiple_entities(self):
        """Test extracting multiple entities from one text."""
        result = self.sml.extract("Order #55555 has been confirmed. Price: 150.00 EUR")
        assert result.get('order_number') == '55555'
        assert result.get('price') == '150.00'

    def test_extract_no_match(self):
        """Test extraction with no matching patterns."""
        result = self.sml.extract("Hello world, no patterns here.")
        assert len(result) == 0

    def test_case_insensitive(self):
        """Test case-insensitive matching."""
        result = self.sml.extract("ORDER #99999 HAS BEEN PROCESSED.")
        assert result.get('order_number') == '99999'


class TestTraining:
    """Test training functionality."""

    def test_train_and_extract(self):
        """Test training from examples."""
        sml = SentenceML()
        training_data = [
            ('Invoice #INV-001 for client', {'invoice': 'INV-001'}),
            ('Invoice #INV-002 for client', {'invoice': 'INV-002'}),
        ]
        sml.train(training_data)

        result = sml.extract('Invoice #INV-999 for client')
        assert result.get('invoice') == 'INV-999'


class TestEntityExtraction:
    """Test built-in entity extraction."""

    def setup_method(self):
        """Set up test fixtures."""
        self.sml = SentenceML()

    def test_extract_email(self):
        """Test email extraction."""
        entities = self.sml.extract_entities("Contact: john@example.com")
        assert 'john@example.com' in entities.get('EMAIL', [])

    def test_extract_phone(self):
        """Test phone extraction."""
        entities = self.sml.extract_entities("Call +40-722-123-456")
        phones = entities.get('PHONE', [])
        assert any('+40' in p for p in phones)

    def test_extract_url(self):
        """Test URL extraction."""
        entities = self.sml.extract_entities("Visit https://example.com")
        assert any('example.com' in u for u in entities.get('URL', []))

    def test_extract_money(self):
        """Test money extraction."""
        entities = self.sml.extract_entities("Price: $99.99")
        assert '$99.99' in entities.get('MONEY', [])


class TestBatchProcessing:
    """Test batch processing."""

    def test_batch_extract(self):
        """Test batch extraction."""
        sml = SentenceML()
        sml.add_pattern('order', ['order #'], [' ', '.'])

        texts = ['Order #111', 'Order #222', 'Order #333']
        results = sml.extract_batch(texts)

        assert len(results) == 3
        assert results[0].get('order') == '111'
        assert results[1].get('order') == '222'
        assert results[2].get('order') == '333'


class TestModelPersistence:
    """Test model save/load."""

    def test_save_and_load(self, tmp_path):
        """Test saving and loading model."""
        sml = SentenceML()
        sml.add_pattern('test', ['prefix:'], ['.'])

        model_path = str(tmp_path / "model.json")
        sml.save_model(model_path)

        sml2 = SentenceML()
        sml2.load_model(model_path)

        assert 'test' in sml2.list_patterns()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
