import json
import re
import tempfile
import unittest
from pathlib import Path

from indicread.dashboard import render_dashboard_html
from indicread.dataset import build_record


class TestDashboardEmbeddedJson(unittest.TestCase):
    def test_script_breakout_text_is_escaped(self):
        payload = "</script><script>alert(1)</script><!--"
        record = build_record(
            record_id="hi-xss-0",
            language="hi",
            text=f"परीक्षण {payload}",
            difficulty_tier=1,
            raw_source_level="level_1",
            label_basis="pratham_reading_level",
            domain="children_fiction",
            source_name="test",
            source_doc_id="xss-doc",
            source_title=payload,
            source_url="https://example.org/xss-doc",
            author="test",
            license_name="CC BY 4.0",
            attribution="test",
            split="test",
        )

        with tempfile.TemporaryDirectory() as tmp:
            out = render_dashboard_html({}, [record], Path(tmp) / "dashboard.html")
            page = out.read_text(encoding="utf-8")

        # Only the dashboard's own closing tag may appear literally.
        self.assertEqual(page.count("</script>"), 1)
        self.assertNotIn(payload, page)

        match = re.search(r"const DATA = (\{.*?\});\nconst langSel", page, re.DOTALL)
        self.assertIsNotNone(match)
        data = json.loads(match.group(1))
        self.assertEqual(data["samples"][0]["title"], payload)
        self.assertIn(payload, data["samples"][0]["text"])


if __name__ == "__main__":
    unittest.main()
