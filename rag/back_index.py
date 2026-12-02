"""Identify back-of-book navigation using section, layout and line evidence."""

from dataclasses import dataclass
import re
import unicodedata


def folded(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


TITLE = re.compile(
    r"(?:(?:附录[\da-z一二三四五六七八九]+|appendix[a-z\d]+)[.、:：\-–—]?)?"
    r"(?:(?:主题|术语|关键词|关键字|主题词|名词|字母|字顺|总|综合|关键词汇)?索引|"
    r"(?:subject|alphabetical|general|keyword|term)?index|indexof(?:subjects|terms))"
    r"(?:\((?:续|continued)\)|续)?"
)
PROTECTED_TITLE = re.compile(
    r"(?:(?:附录[\da-z一二三四五六七八九]+|appendix[a-z\d]+)[.、:：\-–—]?)?"
    r"(?:术语(?:表|与定义|和定义)|缩(?:写|略语)(?:表|及说明)?|名词解释|故障(?:代码(?:表)?|排除|诊断)|"
    r"参数(?:定义|说明|列表|表)|glossary(?:ofterms)?|definitions|abbreviations|acronyms|"
    r"troubleshooting|faultcodes|errorcodes|parameter(?:s|definitions))"
)
DIVIDER = re.compile(r"(?:[A-Z]|[CSZ]H|0[-–]9|符号|数字|Symbols|Numbers)", re.I)
# A printed locator follows a term and a separator. A number embedded in a
# product name or in a normal sentence is insufficient.
REFERENCE = re.compile(
    r"(?P<term>.{1,90}?)(?:[,，]|\s*[.．·…]{2,})\s*"
    r"(?P<pages>\d{1,4}(?:\s*(?:[,，;；、]|[-–—])\s*\d{1,4})*)\s*$"
)
EXPLANATION = re.compile(
    r"[。！？!?=]|\.\s*$|(?:是指|指的是|定义为|表示的是|表示为|默认为|默认值|取值范围|的含义|指代|解决方法|"
    r"故障原因|请参[阅见考]|见第\s*\d+\s*页)|"
    r"\b(?:means|stands for|refers to|is defined as|is used to|equals|default value|see pages?)\b|"
    r"^\s*[A-Z][A-Z0-9.-]{1,9}\s*[:：—]\s*(?:[\u4e00-\u9fff]|[a-z]+\s+[a-z]+)",
    re.I,
)


def protected_heading(text):
    if TITLE.fullmatch(folded(text)):
        return False
    return bool(
        PROTECTED_TITLE.fullmatch(folded(text))
        or re.match(
            r"^(?:附录\s*[A-Za-z\d一二三四五六七八九]+|Appendix\s+\w+\b)", text, re.I
        )
    )


def bookmark_sections(outline, page_count):
    """A more specific index or substantive appendix overrides its parent section."""
    index_pages, protected_pages = set(), set()
    for i, (level, title, page) in enumerate(outline):
        if TITLE.fullmatch(folded(title)):
            include, exclude = index_pages, protected_pages
        elif protected_heading(title):
            include, exclude = protected_pages, index_pages
        else:
            continue
        end = next(
            (p for next_level, _, p in outline[i + 1 :] if next_level <= level),
            page_count + 1,
        )
        pages = range(page, max(page + 1, end))
        include.update(pages)
        exclude.difference_update(pages)
    return index_pages, protected_pages


@dataclass
class Line:
    rect: object
    text: str
    normalized: str
    reason: str = ""
    targets: tuple = ()
    candidate: bool = False

    def evidence(self):
        return dict(
            text=self.text,
            bbox_pdf_points=list(self.rect),
            rule=self.reason,
            target_pdf_pages=list(self.targets),
        )


def term_reference(text):
    if EXPLANATION.search(text):
        return None
    return REFERENCE.fullmatch(unicodedata.normalize("NFKC", text).strip())


class BackIndexPage:
    def __init__(
        self,
        page_number,
        total_pages,
        source_lines,
        gotos,
        structured_units,
        *,
        bookmarked,
        previous,
        protected_bookmark=False,
    ):
        self.confirmed = self.carries = self.suspected = False
        self.signals = []
        self.lines = []
        self.tagged_terms = set()
        # Only a matching bookmark/section can nominate a page outside the back half.
        if not (bookmarked or previous or 2 * page_number >= total_pages):
            return
        units = [(kind, t.strip()) for kind, t in structured_units if t.strip()]
        self.tagged_terms = {
            folded(t) for kind, t in units if kind == "index" and term_reference(t)
        }
        if not source_lines and (
            protected_bookmark or any(protected_heading(t) for _, t in units)
        ):
            self.tagged_terms.clear()
        titled = any(TITLE.fullmatch(folded(t)) for _, t in units)
        if not (
            bookmarked
            or previous
            or titled
            or self.tagged_terms
            or sum(bool(term_reference(t)) for _, t, _ in source_lines) >= 4
        ):
            return
        lines = [Line(r, s.strip(), folded(s)) for r, s, _ in source_lines if s.strip()]
        self.lines = lines
        physical_title = any(TITLE.fullmatch(row.normalized) for row in lines)
        if (
            protected_bookmark
            and not titled
            and not physical_title
            and not (previous and any(protected_heading(row.text) for row in lines))
        ):
            return
        refs = linked_refs = dividers = 0
        # Before a titled section starts on a mixed page, body references are ordinary prose.
        in_section = not physical_title
        protected = False
        for row in lines:
            if TITLE.fullmatch(row.normalized):
                in_section, protected = True, False
            if protected_heading(row.text):
                in_section, protected = False, True
            if not in_section or protected:
                continue
            row.candidate = True
            reference = term_reference(row.text)
            if reference:
                refs += 1
                # Link centres distinguish a page number from annotations on adjacent rows.
                hits = [
                    link
                    for link in gotos
                    if row.rect.contains((link["from"].tl + link["from"].br) * 0.5)
                ]
                row.targets = tuple(
                    sorted(
                        {link["page"] + 1 for link in hits if link.get("page", -1) >= 0}
                    )
                )
                linked_refs += bool(row.targets)
                row.reason = (
                    "linked_term_and_pages" if row.targets else "term_and_printed_pages"
                )
            elif TITLE.fullmatch(row.normalized):
                row.reason = "index_title"
            elif DIVIDER.fullmatch(unicodedata.normalize("NFKC", row.text)):
                row.reason = "index_divider"
                dividers += 1
        count = max(refs, len(self.tagged_terms))
        anchored = bookmarked or titled or physical_title or previous
        dense = refs >= 3 and refs * 2 >= sum(r.candidate for r in lines)
        ordered_groups = [
            r.normalized
            for r in lines
            if r.reason == "index_divider" and re.fullmatch("[a-z]", r.normalized)
        ]
        alphabetical_list = (
            len(set(ordered_groups)) >= 2
            and ordered_groups == sorted(ordered_groups)
            and refs >= 6
            and dense
        )
        self.confirmed = bool(
            anchored
            and (
                (count >= 2 and (linked_refs or dividers or self.tagged_terms or dense))
                or (count == 1 and linked_refs and (bookmarked or titled or previous))
            )
            or count >= 4
            and dividers >= 2
            and (linked_refs >= 2 or self.tagged_terms or alphabetical_list)
        )
        self.suspected = bool(
            anchored
            or self.tagged_terms
            or (refs >= 4 and (dividers >= 2 or linked_refs >= 2 or dense))
        )
        self.carries = self.confirmed and not protected
        self.signals = [
            s
            for s, yes in (
                ("index_bookmark", bookmarked),
                ("index_heading", titled or physical_title),
                ("preceding_index_page", previous),
                ("in_back_half", 2 * page_number >= total_pages),
                ("mineru_index_list", bool(self.tagged_terms)),
            )
            if yes
        ]
        self.counts = dict(
            term_rows=count, linked_rows=linked_refs, alphabet_or_symbol_groups=dividers
        )
        if not self.confirmed:
            return
        # Unnumbered parent terms need an immediately indented reference in the same column.
        # Never infer navigation from merely being a short label on an index page.
        for i, row in enumerate(lines[:-1]):
            if (
                not row.candidate
                or row.reason
                or EXPLANATION.search(row.text)
                or len(row.text) > 64
            ):
                continue
            following = lines[i + 1]
            dx, dy = following.rect.x0 - row.rect.x0, following.rect.y0 - row.rect.y0
            if (
                following.reason in {"linked_term_and_pages", "term_and_printed_pages"}
                and 2 <= dx <= 36
                and 0 < dy <= 2.7 * row.rect.height
            ):
                row.reason = "parent_of_indented_reference"
            elif (
                i
                and lines[i - 1].normalized in {"符号", "symbols"}
                and following.reason == "index_divider"
                and re.search(r"[:,，：]\s*[,，]$", row.text)
                and abs(dx) < 4
                and 0 < dy <= 4 * row.rect.height
            ):
                row.reason = "punctuation_entry_between_symbol_groups"
        # A detached one-letter variable in ordinary prose is not an alphabet heading.
        for i, row in enumerate(lines):
            if row.reason != "index_divider":
                continue
            following = lines[i + 1 : i + 4]
            if not any(
                r.reason
                in {
                    "linked_term_and_pages",
                    "term_and_printed_pages",
                    "parent_of_indented_reference",
                    "punctuation_entry_between_symbol_groups",
                }
                and abs(r.rect.x0 - row.rect.x0) <= 36
                and 0 < r.rect.y0 - row.rect.y0 < 6 * row.rect.height
                for r in following
            ):
                row.reason = ""

    def decision(self, text, rect, kind):
        """Only discard a complete unit whose *entire* text aligns to confirmed rows."""
        if not self.suspected:
            return None
        token = folded(text)
        if not token:
            return None
        selected = [
            r
            for r in self.lines
            if rect is not None and rect.contains((r.rect.tl + r.rect.br) * 0.5)
        ]
        # Nested MinerU lists may only have a parent bbox. Require an unambiguous
        # contiguous alignment, so neighbouring columns/entries cannot authorize deletion.
        aligned = []
        if "".join(row.normalized for row in selected) == token:
            aligned = selected
        elif selected:
            matches = []
            for i, row in enumerate(selected):
                if not token.startswith(row.normalized):
                    continue
                joined = ""
                for k in range(i, len(selected)):
                    joined += selected[k].normalized
                    if joined == token:
                        matches.append(selected[i : k + 1])
                        break
                    if not token.startswith(joined):
                        break
            if len(matches) == 1:
                aligned = matches[0]
        if self.confirmed and aligned and all(r.reason for r in aligned):
            return "index_removed", self.signals, [r.evidence() for r in aligned]
        if (
            self.confirmed
            and not self.lines
            and kind == "index"
            and token in self.tagged_terms
        ):
            return "index_removed", self.signals + ["typed_term_and_printed_pages"], []
        if (
            self.confirmed
            and not self.lines
            and self.tagged_terms
            and TITLE.fullmatch(token)
        ):
            return (
                "index_removed",
                self.signals + ["heading_and_typed_index_entries"],
                [],
            )
        # Keep explicit definitions and unrelated material silently. Surface a mixed
        # or unverified candidate for review with its complete original text.
        if (
            (aligned and any(r.reason for r in aligned))
            or (
                not aligned
                and (
                    term_reference(text)
                    or token in self.tagged_terms
                    or TITLE.fullmatch(token)
                    or self.confirmed
                    and len(text) <= 64
                    and not EXPLANATION.search(text)
                )
            )
            or (
                self.confirmed
                and aligned
                and any(r.candidate for r in aligned)
                and len(text) <= 64
                and not EXPLANATION.search(text)
            )
        ):
            return (
                "index_review",
                self.signals + ["mixed_or_insufficient_line_evidence"],
                [r.evidence() for r in aligned],
            )
        return None
