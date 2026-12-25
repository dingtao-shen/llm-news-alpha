"""新闻稿解析：标题、数字表格剔除、样板文字切除、空正文。用例多取自真实申报里出过问题的写法。"""
import pytest

from filings.parse_exhibit import Line, cell_kind, clean, find_title, is_data_table, is_garbled, is_headline, is_number_row, is_results_release, parse, starts_boilerplate, unwrap

LEAD = ("CUPERTINO, Calif., January 30, 2020 -- Example Inc. (NYSE: EXM) today reported financial results for its fourth quarter ended December 31, 2019. "
        "Revenue grew on strong demand in every region, and the company raised its dividend for the tenth year in a row.")
FLS = ("This press release contains forward-looking statements within the meaning of the Private Securities Litigation Reform Act of 1995. Actual results may "
       "differ materially because of risks and uncertainties described in our filings.")


def b(s):
    return f'<div style="text-align:center"><font style="font-weight:bold">{s}</font></div>'


def p(s):
    return f"<p>{s}</p>"


def doc(*parts):
    return f"<DOCUMENT>\n<TYPE>EX-99.1\n<SEQUENCE>2\n<FILENAME>ex991.htm\n<DESCRIPTION>EXHIBIT 99.1\n<TEXT>\n<html><head><title>Exhibit</title></head><body>{''.join(parts)}</body></html>\n</TEXT>\n</DOCUMENT>".encode()


def table(*rows):
    return "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


INCOME = table(("", "2019", "2018"), ("Net sales", "$", "1,234", "$", "1,100"), ("Cost of sales", "(700)", "(650)"), ("Net income", "$", "210", "$", "180"))


def test_title_body_and_table_split():
    r = parse(doc(b("Exhibit 99.1"), b("FOR IMMEDIATE RELEASE"), p("Investor Contact: Jane Doe (212) 555-0100"), b("Example Inc. Reports Fourth Quarter Results"), p(LEAD), INCOME, p("Outlook is unchanged.")))
    assert r.title == "Example Inc. Reports Fourth Quarter Results"
    assert r.body == f"{LEAD}\nOutlook is unchanged."                                  # 附件编号、联系人、表格都不在正文里
    assert r.tables == r.tables_dropped == 1 and r.table_chars == len("20192018Net sales$1,234$1,100Cost of sales(700)(650)Net income$210$180")
    assert "ex991.htm" not in r.body and "Exhibit" not in r.body                       # SGML 外壳没有混进来


@pytest.mark.parametrize("head, want", [
    ([b("MICRO, INC., REPORTS RESULTS FOR THE"), b("THIRD QUARTER OF FISCAL 2017")], "MICRO, INC., REPORTS RESULTS FOR THE THIRD QUARTER OF FISCAL 2017"),
    ([b("Example Financial Reports"), b("Fourth Quarter 2021 Results")], "Example Financial Reports Fourth Quarter 2021 Results"),
    ([b("EXAMPLE CORP."), b("REPORTS FIRST QUARTER EARNINGS")], "EXAMPLE CORP. REPORTS FIRST QUARTER EARNINGS"),
    ([b("Example Reports First Quarter Results"), b("Revenue Up 5%")], "Example Reports First Quarter Results"),                       # 副标题留在正文
    ([b("EARNINGS RELEASE FOR THE QUARTER ENDED MARCH 31, 2019"), b("EXAMPLE REPORTS ITS FIRST QUARTERLY RESULTS")], "EXAMPLE REPORTS ITS FIRST QUARTERLY RESULTS"),
    ([p("1Q17 Earnings Release Page 1 of 4"), p("John Smith"), b("Example Announces Results for First Quarter")], "Example Announces Results for First Quarter"),
    ([b("Strength in Example Cloud Highlights Q3 Results")], "Strength in Example Cloud Highlights Q3 Results"),
])
def test_titles(head, want):
    assert parse(doc(b("Exhibit 99.1"), *head, p(LEAD))).title == want


def test_missing_title_stays_empty_and_keeps_the_body():
    r = parse(doc(b("Exhibit 99.1"), b("EXAMPLE HATHAWAY INC."), b("NEWS RELEASE"), b("FOR IMMEDIATE RELEASE August 7, 2021"), p(LEAD)))
    assert r.title == "" and r.body.endswith(LEAD) and "NEWS RELEASE" not in r.body


def test_table_rows_never_become_the_title():
    lines = [Line("Earnings before provision for taxes on income 3,122 15.3 2,560 12.7 22.0"), Line("Net earnings/(loss) $ 3,255 $ (68)")]
    assert find_title(lines)[0] == ""


def test_layout_tables_are_kept():
    bullets = table(("•", "Revenue of $5.2 billion, up 4% from the prior year on higher volumes"), ("•", "Diluted EPS of $1.12, up 9%"))
    notes = table(("(1)", "Adjusted to exclude restructuring charges of $12 million, see the reconciliation at the end of this release for details"),
                  ("(2)", "Excludes the effect of 3 acquisitions closed during 2019 and 2 divestitures closed during 2018, as described in Note 4"),
                  ("(3)", "Free cash flow is cash from operations less 2019 capital expenditures of $310 million, a measure used by management"))
    r = parse(doc(b("Example Reports Results"), p(LEAD), bullets, notes))
    assert r.tables_dropped == 0 and "• Revenue of $5.2 billion, up 4% from the prior year on higher volumes\n• Diluted EPS of $1.12, up 9%" in r.body and "(2) Excludes" in r.body


def test_whole_release_inside_an_outer_table():
    r = parse(doc("<table><tr><td>", b("Example Reports Results"), p(LEAD), INCOME, p("Closing words."), "</td></tr></table>"))
    assert r.title == "Example Reports Results" and r.body == f"{LEAD}\nClosing words." and r.tables_dropped == 1


@pytest.mark.parametrize("text, kind", [("1,234", "num"), ("(5.2)%", "num"), ("—", "num"), ("N/M", "num"), ("$6.1 billion to $6.5 billion", "num"), ("$", "mark"), ("•", "mark"), ("%", "mark"),
                                        ("Net sales", "text"), ("Q1 2019 Actual", "text")])
def test_cell_kind(text, kind):
    assert cell_kind(text) == kind


def test_small_or_wordy_tables_are_not_financial():
    assert not is_data_table(["Contact", "Jane Doe", "(212) 555-0100"]) and is_data_table(["Sales", "1", "2", "3"])


def test_number_rows_without_a_table():
    assert is_number_row("Income from investment funds $ 36 $ 46 $ 39") and is_number_row("Provision for taxes on income 459 2.2 (796) (3.9)")
    assert not is_number_row("Raised 2021 adjusted EBIT margin guidance to ~18.5% and non-GAAP EPS to $12.80 - $13.00")      # 指引区间必须留下
    assert not is_number_row("Revenue was $5.2 billion in 2019")


@pytest.mark.parametrize("heading", ["Forward-Looking Statements", "SAFE HARBOR STATEMENT", "Cautionary Note Regarding Forward-Looking Statements"])
def test_forward_looking_section_ends_at_the_next_heading(heading):
    risks = table(("•", "changes in demand;"), ("•", "changes in regulation; and"))
    r = parse(doc(b("Example Reports Results"), p(LEAD), b(heading), p(FLS), risks, b("Non-GAAP Financial Measures"), p("We use adjusted EPS.")))
    assert r.body == f"{LEAD}\nNon-GAAP Financial Measures\nWe use adjusted EPS." and r.boilerplate_chars > len(FLS)


def test_company_profile_is_cut():
    for h in ("About Example Inc.", "ABOUT EXAMPLE:", "About the Company"):
        r = parse(doc(b("Example Reports Results"), p(LEAD), b(h), p("Example is a leading maker of things."), b("Conference Call"), p("Dial in at 9 a.m.")))
        assert r.body == f"{LEAD}\nConference Call\nDial in at 9 a.m.", h
    inline = p("<b>About Example.</b> Example is a leading maker of things.")
    assert parse(doc(b("Example Reports Results"), p(LEAD), inline)).body == LEAD
    assert not starts_boilerplate(Line("About 60% of revenue came from Europe", bold=False)) and not starts_boilerplate(Line("About half of our stores are open"))


def test_forward_looking_paragraph_without_heading():
    r = parse(doc(b("Example Reports Results"), p(LEAD), p(FLS), p("The conference call starts at 9 a.m.")))
    assert r.body == f"{LEAD}\nThe conference call starts at 9 a.m." and r.boilerplate_chars == len(FLS)
    keep = "Example does not provide GAAP measures on a forward-looking basis because it is unable to predict certain items without unreasonable effort."
    assert keep in parse(doc(b("Example Reports Results"), p(LEAD), p(keep))).body


def test_a_cut_section_has_an_upper_limit():
    story = [p(f"Paragraph {i}. " + "Sales rose in the segment on better pricing and mix. " * 10) for i in range(40)]
    r = parse(doc(b("Example Reports Results"), p("Forward-Looking Statements"), p(FLS), *story))
    assert r.capped and "Paragraph 39." in r.body and r.boilerplate_chars < 9_000      # 声明后面没有小标题时，正文不能整篇丢掉


def test_empty_and_unusable_input():
    for raw in (b"", b"   ", b"<html><body></body></html>", b"<!-- nothing -->", doc()):
        r = parse(raw)
        assert (r.title, r.body) == ("", "")
    r = parse(doc(p("HOLYHUV 7KLUG 4XDUWHU 1HW ,QFRPH LQ 1RUWK $PHULFD " * 40)))          # 字形编码又没有编码过的空格，无法还原
    assert r.garbled and r.body == "" and not is_garbled(LEAD * 20)


def test_xml_encoding_declaration():
    body = f"<html><body>{b('Example Reports Third Quarter Results')}{p(LEAD)}</body></html>"
    raw = f"<DOCUMENT>\n<TYPE>EX-99.1\n<TEXT>\n<?xml version='1.0' encoding='UTF-8'?>\n\n<!-- iXBRL document -->\n{body}\n</TEXT>\n</DOCUMENT>".encode()
    assert parse(raw).title == "Example Reports Third Quarter Results" and parse(raw).body == LEAD
    assert parse(raw.split(b"<TEXT>\n")[1]).body == LEAD                      # 没有 EDGAR 外壳时声明在文件开头


def test_characters_and_footnote_marks():
    assert clean("Example&#146;s".replace("&#146;", "\x92") + "\u00a0\u200b  growth") == "Example’s growth"
    r = parse(doc(b("Example Reports <sup>1</sup>Results for the 2<sup>nd</sup> Quarter"), p(LEAD), p('Core sales<sup>(2)</sup> grew. EPS<font style="vertical-align:super">1 </font>of $1.')))
    assert r.title == "Example Reports Results for the 2nd Quarter" and r.body.endswith("Core sales grew. EPS of $1.")
    assert "hidden" not in parse(doc(b("Example Reports Results"), p(LEAD), '<div style="display:none">hidden</div>')).body
    assert unwrap("<TEXT>caf\xe9</TEXT>".encode("cp1252")) == "café"


def test_glyph_codes_are_decoded():
    encode = lambda s: "".join(chr(ord(c) - 29) for c in s)
    text = "Ford Delivers Third Quarter Results; Revenue of $37.9 billion in 2019"
    assert clean(encode(text)) == text and clean("plain text with 9 words") == "plain text with 9 words"
    assert clean(encode("Ford’s".replace("’", "")) + "\x03¶V\x03") == "Fords ’s"


def test_title_before_the_first_bullet_of_a_page_long_line():
    page = "NEWS www.twitter.com/ford www.medium.com/@ford Ford’s Q4, Full-Year Results in Europe Sharply Improve • Full-year revenue was $156 billion " + LEAD
    r = parse(doc(p(page)))
    assert r.title == "Ford’s Q4, Full-Year Results in Europe Sharply Improve" and r.body.startswith("• Full-year revenue")


def test_title_inside_a_page_long_line():
    page = "News Release Example Delivers Second Quarter $1.1B Net Income; North America Building Momentum " + LEAD
    r = parse(doc(p(page)))
    assert r.title == "Example Delivers Second Quarter $1.1B Net Income" and r.body.startswith("North America Building Momentum")


LONG_TITLE = ("The TJX Companies, Inc. Reports Q2 FY20 Results; Net Sales of $9.8 Billion and Comp Store Sales Growth of 2%; Diluted EPS of $.62 at the High End of the "
              "Company's Plan; Raises Full Year EPS Guidance and Expects to Buy Back Up to $2.0 Billion of Stock This Year")


def test_a_bold_title_longer_than_a_paragraph():
    assert len(LONG_TITLE) > 200
    r = parse(doc(b(LONG_TITLE), p(LEAD)))
    assert r.title == LONG_TITLE and r.body == LEAD
    assert parse(doc(p(LONG_TITLE), p(LEAD))).title != LONG_TITLE                      # 没加粗的长句是正文


def test_a_title_ending_in_a_year_is_not_a_table_row():
    assert parse(doc(b("EXAMPLE REPORTS RESULTS FOR Q2 2026"), p(LEAD))).title == "EXAMPLE REPORTS RESULTS FOR Q2 2026"


def test_footnotes_and_contents_are_not_headlines():
    assert not is_headline("(1) Example reports quarterly results on a comparable basis") and is_headline("Page 1 of 21 Example Reports Quarterly Results")
    assert is_results_release("", LEAD) and is_results_release("Example Reports Fourth Quarter Results", "") and not is_results_release("Example Declares Quarterly Dividend", "A dividend.")


def test_text_kept_from_a_first_page_table_that_holds_the_headline():
    cell = "Example Bancorp Reports Fourth Quarter 2019 Net Income of $1.5 Billion and Record Full Year Earnings of $6.9 Billion"
    r = parse(doc(table((cell, ""), ("Net revenue", "$", "5,900", "5,800"), ("Net income", "$", "1,500", "1,480"), ("Diluted EPS", "$", ".90", ".88"),
                        ("Average loans", "$", "290,000", "285,000"), ("Average deposits", "$", "355,000", "340,000"), ("Net charge-offs", "$", "385", "343"), ("Book value", "$", "29.90", "29.00")), p(LEAD)))
    assert cell in f"{r.title}\n{r.body}" and "5,900" not in r.body


def test_release_after_a_cover_and_contents():
    cover = [b("Fourth Quarter 2019"), b("Supplemental Information"), p("Table of Contents"), p("Portfolio Overview")]
    r = parse(doc(*cover, p("Portfolio data are unaudited and are described in the section on definitions at the end of this document, which readers should review together with our filings. " * 2),
                  b("Example Trust Reports Fourth Quarter 2019 Results"), p(LEAD)))
    assert r.title == "Example Trust Reports Fourth Quarter 2019 Results" and r.body.startswith("CUPERTINO")
