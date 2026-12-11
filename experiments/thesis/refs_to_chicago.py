"""Convert the manuscript's APA reference list to the Chicago author-date style
used by Transactions in GIS (as printed in the journal's own articles):
    Ito, K., Y. Kang, Y. Zhang, F. Zhang, and F. Biljecki. 2024. "Title."
    Transactions in GIS 28, no. 3: 101-120.
DOIs are dropped from the list (the journal's typeset articles omit them); the
DOI of every entry stays in REF_VERIFICATION.md.
"""
import io
import re
from pathlib import Path

MD = Path(__file__).resolve().parent / "MANUSCRIPT_v0.md"



MANUAL = [
    ("Abbott", 'Abbott, S. 2026. “A Guide to Accounting for Reporting Delays in State, Tribal, Local, and Territorial Public Health Surveillance Data.” EpiNowcast. Accessed December 9, 2026. https://www.epinowcast.org/GuideToSTLTReportingDelays/paper/.'),
    ("Brantingham", 'Brantingham, P. J. 2026. “Formation Process of the Criminological Record.” *Justice Quarterly*, 1–29.'),
    ("Hilbe", 'Hilbe, J. M. 2011. *Negative Binomial Regression*. 2nd ed. Cambridge: Cambridge University Press.'),
    ("Hipp", 'Hipp, J. R. 2022. “Temporal Scale.” In *The Spatial Scale of Crime*, 173–206. London: Routledge.'),
    ("Los Angeles", 'Los Angeles County Sheriff’s Department. 2026. “Sheriff Part I and II Crimes, Year to Date.” Data set. ArcGIS REST service. Extract of November 7, 2026; 106,291 records. https://services.arcgis.com/RmCCgQtiZLDCtblq/arcgis/rest/services/PART_I_AND_II_CRIMES-YTD/FeatureServer/0.'),
    ("New York City Police", 'New York City Police Department. 2026. “NYPD Complaint Data Historic.” Data set. NYC Open Data. Extract of December 6, 2026; 3,569,389 records. https://data.cityofnewyork.us/d/qgea-i56i.'),
    ("Openshaw", 'Openshaw, S. 1984. *The Modifiable Areal Unit Problem*. CATMOG 38. Norwich: Geo Books.'),
    ("Rao", 'Rao, J. N. K. and I. Molina. 2015. *Small Area Estimation*. 2nd ed. Hoboken, NJ: Wiley.'),
]

def split_authors(s):
    s = s.strip()
    s = s.replace("& ", "")
    toks = [t.strip() for t in s.split(",") if t.strip()]
    if len(toks) % 2:
        raise ValueError("odd author tokens: %r" % s)
    pairs = [(toks[i], toks[i + 1]) for i in range(0, len(toks), 2)]
    if len(pairs) > 10:
        pairs = pairs[:7]
        tail = ", et al"
    else:
        tail = ""
    first = "%s, %s" % pairs[0]
    rest = ["%s %s" % (ini, sur) for sur, ini in pairs[1:]]
    if rest and tail:
        out = ", ".join([first] + rest) + tail
    elif rest:
        body = ", ".join([first] + rest[:-1])
        out = body + ", and " + rest[-1]
    else:
        out = first
    return out


def convert_entry(e):
    e = " ".join(e.split())
    # web / data entries are handled by hand below
    m = re.match(r"^(.*?)\s\((\d{4})\)\.\s+(.*)$", e)
    if not m:
        return None
    authors, year, rest = m.groups()
    # title runs to the first full stop that is followed by a space and an
    # asterisk (journal) or by a book marker
    mt = re.match(r"^(.*?)\.\s+(.*)$", rest)
    if not mt:
        return None
    title, tail = mt.groups()
    title = title.rstrip(".")
    quoted = '“%s.”' % title
    # journal article: *Journal*, vol(issue), pages. doi
    mj = re.match(r"^\*(.+?)\*,\s*([0-9]+)(?:\(([^)]*)\))?(?:,\s*([^.]*))?\.\s*(https://doi\.org/\S+)?$", tail)
    if mj:
        journal, vol, issue, pages, doi = mj.groups()
        au = split_authors(authors).rstrip(".")
        s = "%s. %s. %s *%s* %s" % (au, year, quoted, journal, vol)
        if issue:
            s += ", no. %s" % issue
        if pages:
            s += ": %s" % pages.strip().rstrip(".")
        return s + "."
    # online only: *Journal*. doi
    mo = re.match(r"^\*(.+?)\*\.\s*(https://doi\.org/\S+)?$", tail)
    if mo:
        journal, doi = mo.groups()
        return "%s. %s. %s *%s*." % (split_authors(authors).rstrip("."), year, quoted, journal)
    return None


def main():
    text = io.open(MD, encoding="utf-8", newline=None).read()
    head, sep, refs = text.partition("## References")
    blocks = [b for b in re.split(r"\n\s*\n", refs) if b.strip()]
    out, manual = [], []
    for b in blocks:
        r = convert_entry(b)
        if r is None:
            manual.append(" ".join(b.split()))
        else:
            out.append(r)
    print("converted", len(out), "manual", len(manual))
    for m in manual:
        print("  MANUAL:", m[:120])
    for surname, text in MANUAL:
        pos = len(out)
        for k, line in enumerate(out):
            if line.lower() > text.lower():
                pos = k
                break
        out.insert(pos, text)
    new_refs = "\n\n".join(out)
    io.open(MD.with_suffix(".chicago.md"), "w", encoding="utf-8", newline="\n").write(
        head + sep + "\n\n" + new_refs + "\n")
    io.open(MD, "w", encoding="utf-8", newline="\n").write(
        head + sep + "\n\n" + new_refs + "\n")


if __name__ == "__main__":
    main()
