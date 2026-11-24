"""Run one local MinerU conversion in the parser's Python environment."""

import json
from pathlib import Path
import sys

from mineru import ParseResult, parse


def convert(source: Path):
    def render(document):
        # Only index Markdown text and captions. The original file retains its images.
        return ParseResult(middle_json=document).markdown(image_renderer=lambda block: "")

    if source.suffix == ".pdf":
        result = parse(source, tier="flash", ocr_mode="txt", page_range="all")
        return [
            (page.page_idx + 1, render(result.middle_json.model_copy(update={"pages": [page]})))
            for page in result.pages
        ]

    result = parse(source, tier="flash")
    return [(None, render(result.middle_json))]


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(convert(source), ensure_ascii=False), encoding="utf-8")
