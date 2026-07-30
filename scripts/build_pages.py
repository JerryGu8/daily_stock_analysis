#!/usr/bin/env python3
"""Build a safe, mobile-friendly GitHub Pages site from Markdown reports."""

from __future__ import annotations

import argparse
import html
import re
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import markdown2


DATE_PATTERN = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")
SAFE_NAME_PATTERN = re.compile(r"[^a-zA-Z0-9._-]+")

PAGE_STYLE = """
:root {
  color-scheme: light;
  --bg: #f4f7fb;
  --surface: #ffffff;
  --text: #172033;
  --muted: #667085;
  --line: #e5eaf2;
  --brand: #1769e0;
  --brand-soft: #eaf2ff;
  --warning: #8a5a00;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
    "Microsoft YaHei", Arial, sans-serif;
  line-height: 1.7;
}
.shell { width: min(100% - 28px, 980px); margin: 0 auto; }
.hero { padding: 38px 0 22px; }
.eyebrow {
  display: inline-block;
  margin-bottom: 8px;
  padding: 4px 10px;
  border-radius: 999px;
  background: var(--brand-soft);
  color: var(--brand);
  font-size: 13px;
  font-weight: 700;
}
h1 { margin: 0; font-size: clamp(28px, 6vw, 44px); line-height: 1.2; }
.subtitle { margin: 10px 0 0; color: var(--muted); }
.layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 260px;
  gap: 22px;
  align-items: start;
  padding-bottom: 42px;
}
.card {
  overflow: hidden;
  border: 1px solid var(--line);
  border-radius: 18px;
  background: var(--surface);
  box-shadow: 0 12px 35px rgba(25, 42, 70, 0.07);
}
.report { padding: clamp(20px, 4vw, 42px); }
.report h1, .report h2, .report h3 {
  margin-top: 1.5em;
  line-height: 1.35;
}
.report h1:first-child, .report h2:first-child { margin-top: 0; }
.report a { color: var(--brand); overflow-wrap: anywhere; }
.report img { max-width: 100%; height: auto; border-radius: 10px; }
.report pre {
  overflow-x: auto;
  padding: 14px;
  border-radius: 10px;
  background: #111827;
  color: #f8fafc;
}
.report code {
  padding: 0.12em 0.35em;
  border-radius: 5px;
  background: #f1f4f8;
  font-family: Consolas, "SFMono-Regular", monospace;
}
.report pre code { padding: 0; background: transparent; }
.report blockquote {
  margin-left: 0;
  padding: 2px 0 2px 16px;
  border-left: 4px solid #a9c8f8;
  color: #44536a;
}
.report table {
  display: block;
  width: 100%;
  overflow-x: auto;
  border-collapse: collapse;
}
.report th, .report td {
  padding: 9px 11px;
  border: 1px solid var(--line);
  text-align: left;
  white-space: nowrap;
}
.report th { background: #f7f9fc; }
.side { padding: 18px; }
.side h2 { margin: 0 0 12px; font-size: 17px; }
.report-list { margin: 0; padding: 0; list-style: none; }
.report-list li + li { margin-top: 8px; }
.report-list a {
  display: block;
  padding: 10px 12px;
  border-radius: 10px;
  color: var(--text);
  text-decoration: none;
}
.report-list a:hover, .report-list a[aria-current="page"] {
  background: var(--brand-soft);
  color: var(--brand);
}
.notice {
  margin-top: 16px;
  padding: 12px;
  border-radius: 10px;
  background: #fff8e6;
  color: var(--warning);
  font-size: 13px;
}
.footer { padding: 0 0 34px; color: var(--muted); font-size: 13px; text-align: center; }
@media (max-width: 760px) {
  .hero { padding-top: 26px; }
  .layout { grid-template-columns: 1fr; }
  .side { order: -1; }
  .report th, .report td { white-space: normal; min-width: 105px; }
}
"""


def report_date(path: Path) -> tuple[int, int, int]:
    match = DATE_PATTERN.search(path.stem)
    if not match:
        return (0, 0, 0)
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def report_title(path: Path, markdown_text: str) -> str:
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    date = report_date(path)
    if date != (0, 0, 0):
        return f"{date[0]:04d}-{date[1]:02d}-{date[2]:02d} 分析报告"
    return path.stem.replace("_", " ").strip() or "分析报告"


def output_name(path: Path, used_names: set[str]) -> str:
    base = SAFE_NAME_PATTERN.sub("-", path.stem).strip("-._").lower() or "report"
    candidate = f"{base}.html"
    suffix = 2
    while candidate in used_names:
        candidate = f"{base}-{suffix}.html"
        suffix += 1
    used_names.add(candidate)
    return candidate


def render_markdown(markdown_text: str) -> str:
    return markdown2.markdown(
        markdown_text,
        extras=[
            "break-on-newline",
            "fenced-code-blocks",
            "strike",
            "tables",
            "task_list",
        ],
        safe_mode="escape",
    )


def page_template(
    *,
    title: str,
    body: str,
    reports: list[dict[str, str]],
    current_href: str,
    generated_at: str,
) -> str:
    nav_item_parts: list[str] = []
    for item in reports:
        current_attr = ' aria-current="page"' if item["href"] == current_href else ""
        nav_item_parts.append(
            f'<li><a href="{html.escape(item["href"], quote=True)}"{current_attr}>'
            f'{html.escape(item["title"])}</a></li>'
        )
    nav_items = "\n".join(nav_item_parts)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="robots" content="noindex,nofollow">
  <meta http-equiv="Content-Security-Policy"
        content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data: https:; script-src 'none'; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
  <title>{html.escape(title)}｜每日股票分析</title>
  <style>{PAGE_STYLE}</style>
</head>
<body>
  <header class="hero shell">
    <span class="eyebrow">自动更新 · 公开只读</span>
    <h1>每日股票分析</h1>
    <p class="subtitle">最近更新：{html.escape(generated_at)}</p>
  </header>
  <main class="layout shell">
    <article class="card report">{body}</article>
    <aside class="card side">
      <h2>本次报告</h2>
      <ul class="report-list">{nav_items}</ul>
      <div class="notice">内容仅供研究与交流，不构成投资建议。请独立判断并注意市场风险。</div>
    </aside>
  </main>
  <footer class="footer shell">由 GitHub Actions 自动生成 · 页面不包含 API 密钥或群机器人地址</footer>
</body>
</html>
"""


def build_site(input_dir: Path, output_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"报告目录不存在：{input_dir}")

    report_files = [
        path
        for path in input_dir.rglob("*.md")
        if "logs" not in {part.lower() for part in path.parts}
    ]
    report_files.sort(
        key=lambda path: (
            report_date(path),
            path.name.lower().startswith("report_"),
            path.name.lower(),
        ),
        reverse=True,
    )
    if not report_files:
        raise RuntimeError(f"没有在 {input_dir} 中找到 Markdown 报告")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    used_names: set[str] = set()
    rendered_reports: list[dict[str, str]] = []
    for path in report_files:
        markdown_text = path.read_text(encoding="utf-8")
        filename = output_name(path, used_names)
        rendered_reports.append(
            {
                "title": report_title(path, markdown_text),
                "href": filename,
                "body": render_markdown(markdown_text),
            }
        )

    generated_at = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    for item in rendered_reports:
        page = page_template(
            title=item["title"],
            body=item["body"],
            reports=rendered_reports,
            current_href=item["href"],
            generated_at=generated_at,
        )
        (output_dir / item["href"]).write_text(page, encoding="utf-8")

    latest = rendered_reports[0]
    index_page = page_template(
        title=latest["title"],
        body=latest["body"],
        reports=rendered_reports,
        current_href=latest["href"],
        generated_at=generated_at,
    )
    (output_dir / "index.html").write_text(index_page, encoding="utf-8")
    (output_dir / ".nojekyll").write_text("", encoding="utf-8")
    return [output_dir / item["href"] for item in rendered_reports]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="包含 Markdown 报告的目录")
    parser.add_argument("--output", type=Path, required=True, help="静态网站输出目录")
    args = parser.parse_args()

    pages = build_site(args.input, args.output)
    print(f"已生成 {len(pages)} 份网页报告：{args.output / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
