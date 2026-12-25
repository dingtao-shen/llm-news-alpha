"""财报新闻稿 HTML（EX-99 类附件）→ 标题、叙述正文、被去掉的表格字符数。只用该附件自身的内容。

步骤：
  1. 剥掉 EDGAR 的 <DOCUMENT>…<TEXT> 外壳，按块级元素还原成行，记住每行是否加粗（申报软件把样式写在行内，没有 <h1> 可用）。
  2. 叶子表格按单元格分类：以数字为主的是财务表格，去掉并累计字符数；用来排版的（项目符号、联系人、脚注）按行保留。
  3. 标题：在第一个叙述段落之前找第一行像新闻标题的文字；被换行拆开的标题接回去。
     标题之前的内容（附件编号、联系人、日期）丢掉：下游只取前 512 token，不让它们占名额。
  4. 从"前瞻性声明""关于本公司"这类小标题起，切到下一个小标题为止；没有小标题的前瞻性声明按段落内容识别。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import lxml.html
from lxml import etree

BLOCK = {"p", "div", "tr", "li", "ul", "ol", "dl", "dt", "dd", "table", "center", "hr", "h1", "h2", "h3", "h4", "h5", "h6", "body", "section", "article", "header",
         "footer", "blockquote", "pre", "form", "caption"}
SKIP = {"script", "style", "title", "head", "noscript", "template"}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
PARAGRAPH = 200                     # 叙述段落的最短字符数
MAX_CUT, MAX_ABOUT = 8_000, 3_000   # 一节前瞻性声明 / 公司简介最多切这么多字符，防止后面没有小标题时把正文一起切掉
NUMERIC_SHARE, MIN_NUMERIC = 0.3, 3
MAX_TITLE = 450                     # 标题的最长字符数
MAX_ROW = 300                       # 报表行的最长字符数

_C1 = {i: bytes([i]).decode("cp1252", "ignore") or " " for i in range(0x80, 0xA0)}       # &#146; 之类：编号其实是 cp1252
_WS = re.compile(r"[\s\u00a0\u200b\ufeff\u2000-\u200a\u202f\u3000]+")
_BULLET = re.compile(r"^[•·●▪■◦‣∙*\uf0b7\uf0a7§–—-]\s*")


@dataclass
class Line:
    text: str
    bold: bool = False              # 整行加粗或在 <h*> 里
    lead: str = ""                  # 行首的加粗部分（"About X. 正文……" 这类行内小标题）


@dataclass
class Parsed:
    title: str
    body: str
    table_chars: int                # 去掉的财务表格的字符数
    boilerplate_chars: int          # 切掉的前瞻性声明与公司简介的字符数
    tables: int
    tables_dropped: int
    capped: bool = False            # 有一节样板文字切到了 MAX_CUT 仍没遇到小标题
    garbled: bool = False           # 文字层是乱码，标题和正文都留空


# ---------------------------------------------------------------- HTML → 行
def unwrap(raw: bytes) -> str:
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        s = raw.decode("cp1252", errors="replace")
    a = re.search(r"<TEXT>", s, re.I)
    if a:
        b = s.rfind("</TEXT>")
        s = s[a.end(): b if b > a.end() else None]
    return re.sub(r"^\s*<\?xml[^>]*>", "", s)              # 已经解码；留着编码声明 lxml 会拒绝解析（iXBRL 工具生成的附件）


# 有的整页图片型附件，隐藏文字存的是字形编号而不是字符：编号 = 字符码 − 29，空格是 \x03（实例：Ford 2018–2019 年的新闻稿）
_GLYPH = {i: i + 29 for i in range(3, 98)} | {9: 32, 10: 32, 13: 32, 32: 32} | {ord(a): b for a, b in zip("¶³´²±x", "’“”–-•")}


def clean(s: str) -> str:
    if s.count("\x03") >= 2:                                   # 必须在合并空白之前还原：数字 9 的编号 \x1c 会被当成空白
        s = s.translate(_GLYPH)
    return _WS.sub(" ", s.translate(_C1)).strip()


def _bold(el, inherited: bool) -> bool:
    if el.tag in HEADING_TAGS or el.tag in ("b", "strong"):
        return True
    m = re.search(r"font-weight\s*:\s*(\w+)", el.get("style") or "", re.I)
    if not m:
        return inherited
    w = m[1].lower()
    return int(w) >= 600 if w.isdigit() else w in ("bold", "bolder")


_NUM_WORDS = re.compile(r"\b(million|billion|thousand|mm|bn|bps|basis points|to|and|or|approximately|about|between|up|down|nm|n/m|na|n/a|x|k|m|b|pts?|cents?|per share)\b", re.I)


def cell_kind(text: str) -> str:
    """num（数字、横杠、N/M）、text（文字）或 mark（$、%、括号、项目符号，不参与计数）。"""
    if re.fullmatch(r"(n/?m|n/?a|nmf|\*|[-–—]+)\.?", text, re.I):
        return "num"
    rest = _NUM_WORDS.sub("", text)
    if re.search(r"[A-Za-z]{2}", rest):
        return "text"
    return "num" if re.search(r"\d", text) else ("text" if re.search(r"[A-Za-z]{2}", text) else "mark")


_NUMBER = r"[$(]*[-–—]?[$(]*(\d[\d,.]*|[-–—]+)[)%*x]*"


def is_number_row(text: str) -> bool:
    """没有用 <table> 排版的财务报表行：以三个数字结尾，或至少三个数字且占一半以上的词。
    "$12.80 - $13.00" 这样的区间不算三个数字（经营指引常以区间结尾）；整页一行的长文字不在此列。"""
    if len(text) > MAX_ROW:
        return False
    words = [w for w in text.split() if re.search(r"\w|[-–—]", w)]
    num = sum(re.fullmatch(_NUMBER, w) is not None for w in words)
    tail = [w for w in words[-3:] if re.fullmatch(_NUMBER, w) and re.search(r"\d", w)]
    return len(tail) == 3 or (num >= 3 and num >= 0.5 * len(words))


def is_data_table(cells: list[str]) -> bool:
    kinds = [cell_kind(c) for c in cells]
    num, text = kinds.count("num"), kinds.count("text")
    if num < MIN_NUMERIC or num < NUMERIC_SHARE * (num + text):
        return False
    prose = sum(len(c) for c in cells if len(c) >= 80 and len(c.split()) >= 10)
    return prose <= 0.5 * sum(map(len, cells))


class _Reader:
    def __init__(self) -> None:
        self.lines: list[Line] = []
        self.runs: list[tuple[str, bool]] = []
        self.table_chars = self.tables = self.dropped = 0

    def flush(self) -> None:
        text = clean("".join(t for t, _ in self.runs))
        if text:
            seen = [(t, b) for t, b in self.runs if clean(t)]
            n = next((i for i, (_, b) in enumerate(seen) if not b), len(seen))
            self.lines.append(Line(text, n == len(seen), clean("".join(t for t, _ in seen[:n]))))
        self.runs = []

    def walk(self, el, bold: bool = False) -> None:
        if not isinstance(el.tag, str) or el.tag in SKIP or re.search(r"display\s*:\s*none", el.get("style") or "", re.I):
            return
        if el.tag == "sup" or re.search(r"vertical-align\s*:\s*super", el.get("style") or "", re.I):
            s = "".join(el.itertext())
            if re.fullmatch(r"[\d\s,*†‡()]+|\(?[a-z]\)", clean(s)):       # 脚注标记；序数词的 st / nd / th 不受影响
                self.runs.append((" " if s[-1].isspace() or s[0].isspace() else "", bold))
                return
        bold = _bold(el, bold)
        if el.tag == "br":
            self.flush(); return
        if el.tag == "table" and el.find(".//table") is None:
            self.flush(); self.table(el, bold); return
        block = el.tag in BLOCK
        if block:
            self.flush()
        elif el.tag in ("td", "th"):
            self.runs.append((" ", bold))
        if el.text:
            self.runs.append((el.text, bold))
        for c in el:
            self.walk(c, bold)
            if c.tail:
                self.runs.append((c.tail, bold))
        if block:
            self.flush()

    def table(self, el, bold: bool) -> None:
        cells = [t for td in el.iter("td", "th") if (t := clean(" ".join(td.itertext())))]
        if not cells:
            return
        self.tables += 1
        if is_data_table(cells):
            self.dropped += 1
            prose = [] if any(is_paragraph(x) for x in self.lines) else [c for c in cells if len(c) >= 80 and len(c.split()) >= 10 and not is_number_row(c)]
            if not any(is_results_release(c, c) for c in prose):     # 没有业绩标题的不留：目录、报表脚注
                prose = []
            self.table_chars += sum(map(len, cells)) - sum(map(len, prose))
            self.lines += [Line(c) for c in prose]             # 首页把标题、要点和关键数字排在同一张表里（U.S. Bancorp）：文字留下
            return
        for tr in el.iter("tr"):
            sub = _Reader()                                    # 一行里只有一个带段落的单元格时保留其分段，否则把各单元格并成一行
            tds = [td for td in tr.iter("td", "th") if clean(" ".join(td.itertext()))]
            for td in tds:
                sub.walk(td, bold); sub.flush()
            if len(tds) == 1 or len(sub.lines) <= 1:
                self.lines += sub.lines
            elif sub.lines:
                if not re.search(r"\w", sub.lines[0].text):    # 项目符号单元格
                    first = sub.lines[1]
                    sub.lines[:2] = [Line(f"{sub.lines[0].text} {first.text}", first.bold, first.lead)]
                if len(sub.lines) == len(tds) or len(sub.lines) == 1:
                    self.lines.append(Line(" ".join(x.text for x in sub.lines), all(x.bold for x in sub.lines), sub.lines[0].lead))
                else:
                    self.lines += sub.lines


def read_lines(raw: bytes) -> _Reader:
    r = _Reader()
    s = unwrap(raw)
    if s.strip():
        try:
            root = lxml.html.document_fromstring(s, parser=lxml.html.HTMLParser(huge_tree=True, remove_comments=True, remove_pis=True))
        except etree.ParserError:                              # 只有注释或空白
            return r
        r.walk(root); r.flush()
    r.table_chars += sum(len(x.text) for x in r.lines if is_number_row(x.text))
    r.lines = [x for x in r.lines if re.search(r"[A-Za-z]{2}", x.text) and not _PAGE.fullmatch(x.text) and not is_number_row(x.text)]
    return r


# ---------------------------------------------------------------- 标题
_PAGE = re.compile(r"(page\s+)?[-–—\s]*\d*\s*(of\s+\d+)?[-–—\s]*(more|table of contents)?[-–—\s]*", re.I)
_MONTH = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.?"
_LABEL = re.compile(rf"""(
    (ex(hibit)?[-\s]*(no\.?\s*)?99[\w.()-]*(\s+press\s+release)?) | (for\s+)?immediate(\s+release)? | for\s+(immediate\s+)?release\b.{{0,60}} | (news|press|earnings|media)(\s+release)? |
    (corporate\s+)?news(\s+from.*|\s*room)? | document | exhibit | financial\s+news | contacts?:?.* | .{{0,40}}\bcontacts?\s*(information)?:?.{{0,40}} |
    ((mon|tues|wednes|thurs|fri|satur|sun)day,?\s*)?{_MONTH}\s+\d{{1,2}},?\s+\d{{4}}.{{0,30}} | \(?(nyse|nasdaq)\b.{{0,30}} | .*@.* | (https?://|www\.)\S+ |
    .*\(?\b\d{{3}}\)?[-.\s/]+\d{{3}}[-.\s]+\d{{4}}\b.* | .*\b(investor|media|public|corporate)\s+(relations|affairs|communications|inquiries)\b.{{0,40}} | (un)?audited\.? | \W*
    )""", re.I | re.X)
_VERB = re.compile(r"\b(reports?|reported|announces?|announced|delivers?|posts?|achieves?|provides?|updates?|releases|results?|earnings|declares?|raises?|reaffirms?)\b", re.I)
_TOPIC = re.compile(r"\b(quarter(ly)?|[1-4]q|q[1-4]|fiscal|full[- ]year|year[- ]end|sales|revenues?|income|profit|eps|traffic|outlook|guidance|preliminary|supplement(al)?|statistics|"
                    r"financial|results|earnings|operating|production|shareholders|stockholders|loss(es)?)\b", re.I)
_OPEN_END = re.compile(r"(\b(the|of|for|and|a|an|in|to|its|with|on|by|from|as|at|or|per|vs\.?|versus|first|second|third|fourth|fiscal|full|quarter|year|reports?|announces?|delivers?|posts|provides)|[,&;:–—-])$", re.I)
_CONTINUES = re.compile(r"^([a-z&–—]|(?i:of|for|and|in|to|with|on|results|reports?|announces?|delivers?|posts)\b)")
_PREDICATE = re.compile(r"^(reports?|announces?|delivers?|posts?|achieves?|provides?|releases?|declares?|results?|first|second|third|fourth|q[1-4]|quarter)\b", re.I)
_RUNNING_HEAD = re.compile(r"\bearnings\s+(press\s+)?release\b|\bpage\s+\d+|\bsupplement(al)?\b|\bstatements?\s+of\b", re.I)      # 页眉、附录名：有更像标题的就不用它
_DATELINE = re.compile(rf"^.{{0,90}}?\b{_MONTH}\s+\d{{1,2}},?\s+\d{{4}}\b.{{0,40}}?(--?|–|—|/|:|\))", re.I)


_ANNOUNCES = re.compile(r"\b(reports?|reported|announces?|announced|delivers?|posts?|achieves?|releases)\b", re.I)


_RESULT = re.compile(r"\b(results?|earnings|profits?|income|loss(es)?|sales|revenues?|eps|ffo|quarter|q[1-4]|[1-4]q)\b", re.I)
_REPORTED = re.compile(r"\btoday\s+(reported|announced|released|posted)\b.{0,160}?\b(results|earnings|net\s+(income|loss))\b", re.I | re.S)


def is_results_headline(title: str) -> bool:
    """业绩标题："Announces Quarterly Dividend" 之类的不算。"""
    return is_headline(title) and _RESULT.search(title) is not None


def is_results_release(title: str, body: str) -> bool:
    """这份附件本身就是业绩稿：标题是业绩标题，或导语写着 today reported … results。"""
    return is_results_headline(title) or _REPORTED.search(body[:600]) is not None


def is_headline(title: str) -> bool:
    """像新闻稿标题："X Reports / Announces … Results"。财务附录和幻灯片的标题不算。"""
    title = re.sub(r"^page\s+\d+(\s+of\s+\d+)?\s+", "", title, flags=re.I)
    if re.match(r"\(?\d{1,2}[).]", title):                     # 脚注
        return False
    return _ANNOUNCES.search(title) is not None and _TOPIC.search(title) is not None and _RUNNING_HEAD.search(title) is None


def is_label(x: Line) -> bool:
    """附件编号、日期、联系人之类的短行。整页一行的长文字里也会有网址和 @，不算。"""
    return len(x.text) < PARAGRAPH and _LABEL.fullmatch(x.text) is not None


def is_long_title(x: Line) -> bool:
    """超过 PARAGRAPH 的标题：整行加粗或全大写，像业绩标题，没有电头（TJX、Chubb、Monsanto）。"""
    return PARAGRAPH <= len(x.text) <= MAX_TITLE and (x.bold or x.text.isupper()) and is_headline(x.text) and _DATELINE.match(x.text) is None


def is_paragraph(x: Line) -> bool:
    if is_long_title(x):
        return False
    return len(x.text) >= PARAGRAPH or (len(x.text) >= 100 and _DATELINE.match(x.text) is not None and not x.bold)


def find_title(lines: list[Line]) -> tuple[str, int]:
    """(标题, 正文起始行)。找不到标题时返回 ("", 第一行非标签内容的行号)。"""
    end = next((i for i, x in enumerate(lines) if is_paragraph(x)), len(lines))
    end = min(end, 60)
    cand = [i for i in range(end) if not is_label(lines[i]) and len(lines[i].text.split()) >= 2 and not _BULLET.match(lines[i].text)
            and not re.search(r"(?<![QqHh])[\d)]\s+(N/M|\$?\s*\(?[\d.,]+\)?%?)$|[-–—]\s+[\d,.()]+$", lines[i].text)]          # 以两个数字结尾的是报表行（"FOR Q2 2026" 不是）

    def joined(i: int) -> tuple[int, int]:                     # 被换行拆开的标题：与前后行接起来的范围
        a = b = i
        while a > 0 and a - 1 in cand and (_PREDICATE.match(lines[a].text) or _OPEN_END.search(lines[a - 1].text)) and i - a < 3:
            a -= 1
        while b + 1 < end and b + 1 in cand and b - i < 4 and (_OPEN_END.search(lines[b].text) or _CONTINUES.match(lines[b + 1].text)) and lines[b].bold == lines[b + 1].bold:
            b += 1
        return a, b

    span = {i: joined(i) for i in cand}
    full = {i: clean(" ".join(x.text for x in lines[a:b + 1])) for i, (a, b) in span.items()}
    both = [i for i in cand if _VERB.search(full[i]) and _TOPIC.search(full[i])]
    either = [i for i in cand if (_VERB.search(full[i]) or _TOPIC.search(full[i])) and len(full[i].split()) >= 4]
    ranked = [i for i in both if not _RUNNING_HEAD.search(full[i])] or [i for i in either if not _RUNNING_HEAD.search(full[i])] or both or either
    pick = ranked[0] if ranked else next((i for i in cand if lines[i].bold and len(lines[i].text.split()) >= 4), None)
    if pick is None:
        return "", next((i for i, x in enumerate(lines) if not is_label(x)), len(lines))
    return full[pick], span[pick][1] + 1


# ---------------------------------------------------------------- 样板文字
_FLS_HEAD = re.compile(r"forward[-\s]*looking|safe[-\s]harbor|cautionary\s+(statement|note|language|information|factors)|^risk\s+factors", re.I)
_ABOUT_HEAD = re.compile(r"^[Aa]bout\s+([Tt]he\s+[Cc]ompany|[Uu]s|[A-Z0-9“\"].*|the\s+[A-Z].*)$|^(company|corporate)\s+(profile|overview|description)$|^[A-Z].{0,40}\bprofile$")
_FLS_TEXT = re.compile(r"forward[-\s]*looking", re.I)
_FLS_SUPPORT = re.compile(r"litigation\s+reform\s+act|section\s+27A|actual\s+results|uncertaint|differ\s+materially|undertakes?\s+no|no\s+obligation|within\s+the\s+meaning|not\s+(a\s+)?guarantee", re.I)


def is_heading(x: Line) -> bool:
    t = x.text
    if len(t) > 120 or len(t.split()) > 16 or _BULLET.match(t) or re.search(r"[.;,]$", t) and not re.search(r"\b(inc|corp|co|ltd)\.$", t, re.I):
        return False
    letters = re.sub(r"[^A-Za-z]", "", t)
    return x.bold or (len(letters) >= 4 and letters.isupper())


def _about(t: str) -> bool:
    t = _BULLET.sub("", t).strip(" :.–—-")
    if t.isupper():
        t = "About " + t[6:] if t.startswith("ABOUT ") else t.capitalize()
    return len(t.split()) <= 12 and _ABOUT_HEAD.match(t) is not None and not re.match(r"about \d", t, re.I)


def starts_boilerplate(x: Line) -> bool:
    """独立的小标题，或行首加粗的行内小标题。"""
    short = len(x.text) <= 120 and (not re.search(r"[a-z]\.$", x.text) or re.search(r"\b(inc|corp|co|ltd|llc|plc)\.$", x.text, re.I) is not None)
    if x.bold and len(x.text) <= 250 and _FLS_HEAD.search(x.text) and not re.search(r"[a-z]\.$", x.text):
        return True
    if short and (_about(x.text) or (_FLS_HEAD.search(x.text) and (is_heading(x) or len(x.text.split()) <= 10))):
        return True
    return bool(x.lead) and x.lead != x.text and len(x.lead) <= 120 and (_about(x.lead) or _FLS_HEAD.search(x.lead) is not None)


def is_fls_paragraph(x: Line) -> bool:
    return len(x.text) >= 100 and _FLS_TEXT.search(x.text) is not None and _FLS_SUPPORT.search(x.text) is not None


def drop_boilerplate(lines: list[Line]) -> tuple[list[Line], int, bool]:
    """逐节切除：小标题起，到下一个不属于样板的小标题、或超过本节上限为止。返回 (保留的行, 切掉的字符数, 是否有一节碰到上限)。"""
    out, cut, capped, i = [], 0, False, 0
    while i < len(lines):
        x = lines[i]
        headed = starts_boilerplate(x)
        if not headed and not is_fls_paragraph(x):
            out.append(x); i += 1
            continue
        n, limit = len(x.text), MAX_CUT if _FLS_TEXT.search(x.text) or _FLS_HEAD.search(x.text) else MAX_ABOUT
        cut += len(x.text); i += 1
        listing = x.text.endswith(":")                         # 无小标题的声明后面跟着风险清单
        while i < len(lines) and (headed or listing or is_fls_paragraph(lines[i])) and not starts_boilerplate(lines[i]):
            y = lines[i]
            if is_heading(y):
                break
            risk = limit == MAX_CUT and (_BULLET.match(y.text) or y.text.endswith(";") or _FLS_SUPPORT.search(y.text))
            if n + len(y.text) > limit and not risk:
                capped = True; break
            n += len(y.text); cut += len(y.text); i += 1
    return out, cut, capped


_INLINE_VERB = re.compile(r"\b(reports?|announces?|delivers?|posts?|achieves?|provides?)\b", re.I)
_INLINE_END = re.compile(rf"\s*[•·▪;«■●]|\s[–—-]{{1,2}}\s|\.\s|\s\(?{_MONTH}\s+\d{{1,2}},?\s+\d{{4}}", re.I)
_PLACE = re.compile(r"(\s\(?(?!(?i:results?|quarter|year|earnings|guidance|outlook|update|call|growth|share|revenues?|sales)\b)[A-Z][\w.]+){1,2},(\s[A-Z][\w.]{0,12},?)?$")
_COMPANY_START = re.compile(r".*(\d|[|:•·▪]|\.com|\brelease)\s+(?=[A-Z“])", re.I | re.S)


def inline_title(x: Line) -> tuple[str, str]:
    """整页图片加隐藏文字的附件，一页只有一行，标题在行内。返回 (标题, 该行剩下的文字)；认不出时标题为空。"""
    text = re.sub(r"^((news|press)(\s+release)?\s+|for\s+immediate\s+release\s+|exhibit\s+99[\d.]*\s+|(\d{1,2}\s+)?(https?://|www\.)\S+\s+)+", "", x.text, flags=re.I)
    head, bullet, tail = text[:250].partition("•")
    if bullet and 20 <= len(head) <= 220 and _TOPIC.search(head) and not _INLINE_VERB.search(head[120:]):      # 标题之后就是要点
        return head.strip(), "•" + text[len(head) + 1:]
    for m in _INLINE_VERB.finditer(text[:700]):
        a = c.end() if (c := _COMPANY_START.match(text[:m.start()])) else 0           # 公司名从前面最后一个日期、电话或标签之后开始
        name = text[a:m.start()].strip()
        if not 2 <= len(name) <= 80 or not name[0].isupper() or re.search(r"[.!?]\s|\b(today|has|that|we|which)\b|^(the\s+)?(corporation|company|firm)$", name, re.I):
            continue
        e = _INLINE_END.search(text, m.end() + 15)
        end = e.start() if e and e.start() - a <= MAX_TITLE else text.rfind(" ", 0, a + 180)
        title = _PLACE.sub("", text[a:end]).strip(" ,–—-")
        if end > m.end() and _TOPIC.search(title) and (_RESULT.search(title) or m[0][0].isupper()):
            return title, text[a + len(title):].lstrip(" ;•·▪–—-.,") if text.startswith(title, a) else text[end:].strip()
    return "", x.text


_COMMON = re.compile(r"\b(the|of|and|to|in|for|a|is|on|by|with|as)\b", re.I)


def is_garbled(text: str) -> bool:
    """文字层是字形编码而不是字符（个别整页图片型附件）：正常英文里虚词约占四成词，乱码里几乎没有。"""
    words = text.split()
    return len(words) >= 200 and len(_COMMON.findall(text)) < 0.02 * len(words)


def embedded_release(lines: list[Line]) -> tuple[str, int]:
    """新闻稿前面还有封面、目录或免责声明（房地产信托的补充材料）：找到电头，再从它前面几行里找标题。找不到时返回 ("", 0)。"""
    for j, x in enumerate(lines[:250]):
        if len(x.text) >= 100 and _DATELINE.match(x.text) and _REPORTED.search(x.text[:600]):
            near = max(0, j - 15)
            after = next((i + 1 for i in range(j - 1, near - 1, -1) if is_paragraph(lines[i])), near)          # 免责声明之后的标题；没有再看整个范围
            for a in (after, near):
                title, start = find_title(lines[a:j + 1])
                if is_results_headline(title):
                    return title, a + start
    return "", 0


def parse(raw: bytes) -> Parsed:
    r = read_lines(raw)
    if is_garbled(" ".join(x.text for x in r.lines)):
        return Parsed("", "", r.table_chars, 0, r.tables, r.dropped, garbled=True)
    title, start = find_title(r.lines)
    if not is_headline(title) and (inner := embedded_release(r.lines))[0]:
        title, start = inner
    rest = r.lines[start:]
    if not title and rest and is_paragraph(rest[0]):
        title, left = inline_title(rest[0])
        rest = ([Line(left)] if left else []) + rest[1:]
    first = next((i for i, x in enumerate(rest) if is_paragraph(x)), len(rest))
    rest = [x for i, x in enumerate(rest) if i > first or not is_label(x)]
    kept, cut, capped = drop_boilerplate(rest)
    return Parsed(title, "\n".join(x.text for x in kept), r.table_chars, cut, r.tables, r.dropped, capped)
