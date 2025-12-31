"""
SentenceML - Main extraction class
"""

import re
import json
import pickle
from typing import Dict, List, Optional, Tuple, Any, Union
from collections import defaultdict


class Pattern:
    """Represents an extraction pattern."""

    def __init__(
        self,
        name: str,
        prefixes: List[str],
        suffixes: List[str],
        regex: Optional[str] = None,
        required: bool = False,
        transform: Optional[str] = None
    ):
        self.name = name
        self.prefixes = [p.lower() for p in prefixes]
        self.suffixes = [s.lower() for s in suffixes]
        self.regex = re.compile(regex) if regex else None
        self.required = required
        self.transform = transform

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "prefixes": self.prefixes,
            "suffixes": self.suffixes,
            "regex": self.regex.pattern if self.regex else None,
            "required": self.required,
            "transform": self.transform
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Pattern":
        return cls(
            name=data["name"],
            prefixes=data["prefixes"],
            suffixes=data["suffixes"],
            regex=data.get("regex"),
            required=data.get("required", False),
            transform=data.get("transform")
        )


class SentenceML:
    """
    Intelligent text data extraction using pattern learning.

    Learns extraction patterns from examples and applies them to new text.
    """

    # Built-in regex patterns for common entities
    BUILTIN_PATTERNS = {
        "EMAIL": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        # Phone: requires at least 7 digits total and must have separators or country code
        "PHONE": r"(?:\+\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}",
        "URL": r"https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+[/\w\.-]*",
        "DATE": r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4}",
        "MONEY": r"[$€£¥]\s*\d+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{2})?\s*(?:USD|EUR|RON|GBP|lei)",
        "NUMBER": r"\b\d+(?:\.\d+)?\b"
    }

    def __init__(
        self,
        case_sensitive: bool = False,
        use_ner: bool = False,
        confidence_threshold: float = 0.5,
        language: str = "en"
    ):
        """
        Initialize SentenceML.

        Args:
            case_sensitive: Enable case-sensitive matching
            use_ner: Enable Named Entity Recognition
            confidence_threshold: Minimum confidence for extractions
            language: Language for NER (en, ro, etc.)
        """
        self.case_sensitive = case_sensitive
        self.use_ner = use_ner
        self.confidence_threshold = confidence_threshold
        self.language = language

        self._patterns: Dict[str, Pattern] = {}
        self._learned_patterns: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self._training_data: List[Tuple[str, Dict[str, str]]] = []

        self._nlp = None
        if use_ner:
            self._init_ner()

    def _init_ner(self) -> None:
        """Initialize NER model."""
        try:
            import spacy
            model_name = f"{self.language}_core_web_sm"
            try:
                self._nlp = spacy.load(model_name)
            except OSError:
                print(f"Downloading spaCy model: {model_name}")
                spacy.cli.download(model_name)
                self._nlp = spacy.load(model_name)
        except ImportError:
            print("Warning: spaCy not installed. NER disabled.")
            self.use_ner = False

    def add_pattern(
        self,
        name: str,
        prefixes: List[str],
        suffixes: List[str],
        regex: Optional[str] = None,
        required: bool = False,
        transform: Optional[str] = None
    ) -> None:
        """
        Add an extraction pattern.

        Args:
            name: Pattern name (entity type)
            prefixes: List of text patterns before target
            suffixes: List of text patterns after target
            regex: Optional regex to validate extracted value
            required: Is this field required?
            transform: Transform to apply (uppercase, lowercase, strip)
        """
        pattern = Pattern(
            name=name,
            prefixes=prefixes,
            suffixes=suffixes,
            regex=regex,
            required=required,
            transform=transform
        )
        self._patterns[name] = pattern

    def remove_pattern(self, name: str) -> bool:
        """
        Remove a pattern.

        Args:
            name: Pattern name to remove

        Returns:
            True if pattern was removed
        """
        if name in self._patterns:
            del self._patterns[name]
            return True
        return False

    def list_patterns(self) -> List[str]:
        """List all registered patterns."""
        return list(self._patterns.keys())

    def train(
        self,
        data: Optional[List[Tuple[str, Dict[str, str]]]] = None
    ) -> None:
        """
        Train from labeled examples.

        Args:
            data: List of (text, labels) tuples
        """
        if data:
            self._training_data.extend(data)

        for text, labels in self._training_data:
            text_lower = text.lower() if not self.case_sensitive else text

            for entity_name, entity_value in labels.items():
                value_lower = entity_value.lower() if not self.case_sensitive else entity_value

                # Find value position
                pos = text_lower.find(value_lower)
                if pos == -1:
                    continue

                # Extract context (prefix and suffix)
                prefix_start = max(0, pos - 30)
                prefix = text_lower[prefix_start:pos].strip()

                suffix_end = min(len(text_lower), pos + len(value_lower) + 30)
                suffix = text_lower[pos + len(value_lower):suffix_end].strip()

                # Store learned pattern
                self._learned_patterns[entity_name].append((prefix, suffix))

    def load_training_data(self, path: str) -> None:
        """
        Load training data from file.

        Args:
            path: Path to training file (txt, json, or csv)
        """
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    self._training_data.append((item["text"], item["labels"]))

        elif path.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if "|||" in line:
                        text, labels_str = line.split("|||", 1)
                        labels = {}
                        for label in labels_str.split(","):
                            if ":" in label:
                                key, value = label.split(":", 1)
                                labels[key.strip()] = value.strip()
                        self._training_data.append((text.strip(), labels))

        elif path.endswith(".csv"):
            import csv
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    text = row.pop("text", "")
                    labels = {k: v for k, v in row.items() if v}
                    if text:
                        self._training_data.append((text, labels))

    def _extract_with_pattern(
        self,
        text: str,
        pattern: Pattern
    ) -> Optional[Tuple[str, float]]:
        """
        Extract value using a pattern.

        Args:
            text: Input text
            pattern: Extraction pattern

        Returns:
            Tuple of (value, confidence) or None
        """
        text_search = text.lower() if not self.case_sensitive else text

        for prefix in pattern.prefixes:
            prefix_pos = text_search.find(prefix)
            if prefix_pos == -1:
                continue

            # Start position after prefix
            start = prefix_pos + len(prefix)

            # Skip leading whitespace
            while start < len(text) and text[start] in ' \t':
                start += 1

            # Find the closest suffix (but not within a word/number)
            best_end = None
            best_suffix_len = 0

            for suffix in pattern.suffixes:
                # Search for suffix starting after at least one character
                search_start = start + 1
                while search_start < len(text):
                    suffix_pos = text_search.find(suffix, search_start)
                    if suffix_pos == -1:
                        break

                    # For single char suffixes like ".", make sure we're not in the middle of a number
                    if len(suffix) == 1 and suffix == '.':
                        # Check if this looks like a decimal point (digit before and after)
                        if (suffix_pos > 0 and suffix_pos < len(text) - 1 and
                            text[suffix_pos - 1].isdigit() and text[suffix_pos + 1].isdigit()):
                            search_start = suffix_pos + 1
                            continue

                    if best_end is None or suffix_pos < best_end:
                        best_end = suffix_pos
                        best_suffix_len = len(suffix)
                    break

            # If no suffix found, try to extract until whitespace or end
            if best_end is None:
                # Extract token (alphanumeric sequence)
                end = start
                while end < len(text) and (text[end].isalnum() or text[end] in '.-_'):
                    end += 1
                best_end = end

            # Extract value
            value = text[start:best_end].strip()

            # Validate with regex if provided
            if pattern.regex:
                match = pattern.regex.search(value)
                if match:
                    value = match.group()
                else:
                    continue

            # Apply transform
            if pattern.transform:
                if pattern.transform == "uppercase":
                    value = value.upper()
                elif pattern.transform == "lowercase":
                    value = value.lower()
                elif pattern.transform == "strip":
                    value = value.strip()

            if value:
                # Calculate confidence based on pattern match quality
                confidence = 0.8 + (0.2 if best_suffix_len > 0 else 0)
                return value, confidence

        return None

    def _extract_with_learned(
        self,
        text: str,
        entity_name: str
    ) -> Optional[Tuple[str, float]]:
        """
        Extract using learned patterns.

        Args:
            text: Input text
            entity_name: Entity to extract

        Returns:
            Tuple of (value, confidence) or None
        """
        if entity_name not in self._learned_patterns:
            return None

        text_lower = text.lower() if not self.case_sensitive else text

        for prefix, suffix in self._learned_patterns[entity_name]:
            # Use a meaningful part of the prefix (last part, up to 20 chars)
            prefix_search = prefix[-20:].strip() if len(prefix) > 20 else prefix.strip()
            if not prefix_search:
                continue

            prefix_pos = text_lower.find(prefix_search)
            if prefix_pos == -1:
                continue

            start = prefix_pos + len(prefix_search)

            # Skip whitespace after prefix
            while start < len(text) and text[start] in ' \t':
                start += 1

            # Extract the token (word/value) at this position
            end = start
            while end < len(text) and (text[end].isalnum() or text[end] in '-_./'):
                end += 1

            value = text[start:end].strip()

            if value:
                # Check if suffix pattern exists in remaining text (fuzzy match)
                remaining = text_lower[end:end+30]
                suffix_start = suffix[:10].strip() if suffix else ""

                # Remove digits from suffix for fuzzy matching (e.g., "for 500" -> "for ")
                suffix_pattern = ''.join(c for c in suffix_start if not c.isdigit()).strip()

                confidence = 0.6
                if suffix_pattern and suffix_pattern in remaining:
                    confidence = 0.75

                return value, confidence

        return None

    def extract(
        self,
        text: str,
        patterns: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Extract data from text.

        Args:
            text: Input text
            patterns: Specific patterns to use (None = all)

        Returns:
            Dictionary of extracted values
        """
        results = {}
        pattern_names = patterns or list(self._patterns.keys())

        # Extract using defined patterns
        for name in pattern_names:
            if name in self._patterns:
                result = self._extract_with_pattern(text, self._patterns[name])
                if result:
                    value, confidence = result
                    if confidence >= self.confidence_threshold:
                        results[name] = {
                            "value": value,
                            "confidence": confidence,
                            "method": "pattern"
                        }

        # Extract using learned patterns
        for entity_name in self._learned_patterns:
            if entity_name not in results:
                result = self._extract_with_learned(text, entity_name)
                if result:
                    value, confidence = result
                    if confidence >= self.confidence_threshold:
                        results[entity_name] = {
                            "value": value,
                            "confidence": confidence,
                            "method": "learned"
                        }

        # Simplify output
        return {k: v["value"] for k, v in results.items()}

    def extract_detailed(
        self,
        text: str,
        patterns: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Extract with detailed results including confidence.

        Args:
            text: Input text
            patterns: Specific patterns to use

        Returns:
            Detailed extraction results
        """
        results = {}
        pattern_names = patterns or list(self._patterns.keys())

        for name in pattern_names:
            if name in self._patterns:
                result = self._extract_with_pattern(text, self._patterns[name])
                if result:
                    value, confidence = result
                    results[name] = {
                        "value": value,
                        "confidence": confidence,
                        "method": "pattern"
                    }

        for entity_name in self._learned_patterns:
            if entity_name not in results:
                result = self._extract_with_learned(text, entity_name)
                if result:
                    value, confidence = result
                    results[entity_name] = {
                        "value": value,
                        "confidence": confidence,
                        "method": "learned"
                    }

        return results

    def extract_entities(
        self,
        text: str
    ) -> Dict[str, List[str]]:
        """
        Extract named entities using NER or regex.

        Args:
            text: Input text

        Returns:
            Dictionary of entity types to values
        """
        results = defaultdict(list)

        # Use regex for built-in patterns
        for entity_type, pattern in self.BUILTIN_PATTERNS.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                results[entity_type].extend(matches)

        # Use NER if available
        if self._nlp:
            doc = self._nlp(text)
            for ent in doc.ents:
                results[ent.label_].append(ent.text)

        return dict(results)

    def extract_batch(
        self,
        texts: List[str],
        patterns: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Process multiple texts.

        Args:
            texts: List of input texts
            patterns: Patterns to use

        Returns:
            List of extraction results
        """
        return [self.extract(text, patterns) for text in texts]

    def save_model(self, path: str) -> None:
        """
        Save trained model to file.

        Args:
            path: Output file path
        """
        data = {
            "patterns": {k: v.to_dict() for k, v in self._patterns.items()},
            "learned_patterns": dict(self._learned_patterns),
            "config": {
                "case_sensitive": self.case_sensitive,
                "confidence_threshold": self.confidence_threshold,
                "language": self.language
            }
        }

        if path.endswith(".json"):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        else:
            with open(path, "wb") as f:
                pickle.dump(data, f)

    def load_model(self, path: str) -> None:
        """
        Load trained model from file.

        Args:
            path: Model file path
        """
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            with open(path, "rb") as f:
                data = pickle.load(f)

        self._patterns = {
            k: Pattern.from_dict(v) for k, v in data["patterns"].items()
        }
        self._learned_patterns = defaultdict(list, data["learned_patterns"])

        config = data.get("config", {})
        self.case_sensitive = config.get("case_sensitive", False)
        self.confidence_threshold = config.get("confidence_threshold", 0.5)
        self.language = config.get("language", "en")
