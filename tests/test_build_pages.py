import tempfile
import unittest
from pathlib import Path

from scripts.build_pages import build_site


class BuildPagesTest(unittest.TestCase):
    def test_build_site_renders_latest_report_and_escapes_html(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "downloaded"
            reports_dir = input_dir / "reports"
            reports_dir.mkdir(parents=True)
            (reports_dir / "report_20260729.md").write_text(
                "# 旧报告\n\n旧内容",
                encoding="utf-8",
            )
            (reports_dir / "report_20260730.md").write_text(
                "# 最新报告\n\n| 股票 | 结论 |\n| --- | --- |\n| 600519 | 观察 |\n\n<script>alert(1)</script>",
                encoding="utf-8",
            )
            (input_dir / "logs").mkdir()
            (input_dir / "logs" / "debug.md").write_text("# 不应公开", encoding="utf-8")

            output_dir = root / "site"
            pages = build_site(input_dir, output_dir)

            self.assertEqual(len(pages), 2)
            index = (output_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("最新报告", index)
            self.assertIn("<table>", index)
            self.assertNotIn("<script>alert(1)</script>", index)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", index)
            self.assertNotIn("不应公开", index)
            self.assertTrue((output_dir / ".nojekyll").exists())

    def test_build_site_fails_without_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "downloaded"
            input_dir.mkdir()

            with self.assertRaisesRegex(RuntimeError, "没有.*Markdown 报告"):
                build_site(input_dir, root / "site")


if __name__ == "__main__":
    unittest.main()
