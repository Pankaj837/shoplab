"""Markdown helpers: tables for the result files (so numbers are never typed by hand), and a safety helper for
text from users or models that is shown on a page."""
import html
import re


def fmt(v, digits=3):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.{digits}f}"
    if isinstance(v, (list, tuple)):
        return ", ".join(fmt(x, digits) for x in v)
    return str(v).replace("|", "/")


def table(rows, columns=None, digits=3, rename=None):
    rows = list(rows)
    if not rows:
        return "(no rows)\n"
    columns = columns or list(rows[0].keys())
    head = [(rename or {}).get(c, c) for c in columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c), digits) for c in columns) + " |")
    return "\n".join(lines) + "\n"


_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")                              # http\://  is read as  http://
_MD_REF = re.compile(r"(?m)^[ \t]{0,3}\[[^\]\n]+\]:[ \t]*\S+[ \t]*$")     # [1]: http://...  (reference-style target)
_MD_LINK = re.compile(r"!?\[([^\[\]\n]*)\]\([^()\n]*\)")                   # [text](target) and ![alt](target)
_AUTOLINK = re.compile(r"<[A-Za-z][A-Za-z0-9+.\-]{1,31}:[^<>\s]*>")        # <scheme:anything>
_URL = re.compile(r"(?i)(?:\b(?:https?|ftp|data|javascript|file|mailto):|(?<![\w:])//|\bwww\.)[^\s)>\]\"']+")
_IMAGE = re.compile(r"!+\[")


def strip_links(text: str) -> str:
    r"""Pages render markdown, so a link or image smuggled into the text could make the browser call an outside site
    (leaking data) or trick a staff member into clicking. This shop's answers never need links, so all are removed.

    The text is first decoded the way a markdown reader would (&#104; and \: are ordinary characters to it). At the
    end the three things every link or image needs, "![", "](" and "]:", are broken apart, so that a trick which
    slips past the patterns above still cannot become one."""
    for _ in range(5):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    text = _ESCAPE.sub(r"\1", text)
    text = _MD_REF.sub("", text)
    found = 1
    while found:                                     # links can be nested inside each other
        text, found = _MD_LINK.subn(r"\1", text)
    text = _AUTOLINK.sub("[link removed]", text)
    text = _URL.sub("[link removed]", text)
    text = _IMAGE.sub("[", text)
    return text.replace("](", "] (").replace("]:", "] :")
