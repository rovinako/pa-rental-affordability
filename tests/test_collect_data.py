"""Check Census's HTTP-200 HTML errors without using real API keys."""
import unittest
from unittest.mock import Mock, patch

from src.collect_data import fetch_json, normalize_key


class CollectorTests(unittest.TestCase):
    def test_wrapping_quotes(self):
        self.assertEqual(normalize_key('  "abc123"  '), "abc123")

    def test_reject_url_or_malformed_paste_without_exposing_it(self):
        for value in ("https://example.com/?key=secret", "key=secret", "sec ret", ""):
            with self.assertRaises(RuntimeError) as raised:
                normalize_key(value)
            if value:
                self.assertNotIn(value, str(raised.exception))

    @patch("src.collect_data.requests.get")
    def test_key_error_redirects_are_specific_and_safe(self, get):
        for page, expected in [("invalid_key.html", "rejected"), ("missing_key.html", "did not receive")]:
            get.return_value = Mock(status_code=200, url=f"https://api.census.gov/data/{page}?key=secret")
            with self.assertRaisesRegex(RuntimeError, expected) as raised:
                fetch_json("https://api.census.gov/data/2024/acs/acs5")
            self.assertNotIn("secret", str(raised.exception))

    @patch("src.collect_data.requests.get")
    def test_unrelated_html_does_not_blame_key(self, get):
        response = Mock(status_code=200, url="https://api.census.gov/data/2024/acs/acs5?key=secret")
        response.json.side_effect = ValueError("secret")
        get.return_value = response
        with self.assertRaisesRegex(RuntimeError, "unexpected non-JSON") as raised:
            fetch_json("https://api.census.gov/data/2024/acs/acs5")
        self.assertNotIn("secret", str(raised.exception))

    @patch("src.collect_data.requests.get")
    def test_valid_response(self, get):
        response = Mock(status_code=200, url="https://api.census.gov/data/2024/acs/acs5")
        response.json.return_value = [["NAME", "state"], ["Pennsylvania", "42"]]
        get.return_value = response
        self.assertEqual(fetch_json(response.url), response.json.return_value)
