"""Turn the body of a pandoc-made .docx into IEEE two-column layout.

Text runs in two columns. Tables with four or more columns, and figures wider than one column,
span both columns: each is put in its own continuous one-column section, as IEEE does with
wide floats. Everything before the Abstract (title page, contents) stays full width.
"""
import copy, os, sys, zipfile
from lxml import etree
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
q = lambda t: "{%s}%s" % (W, t)
COL_EMU = int(3.4 * 914400)
f = sys.argv[1]; tmp = f + ".tmp"
zi = zipfile.ZipFile(f); doc = etree.fromstring(zi.read("word/document.xml"))
body = doc.find(q("body")); kids = list(body); final = kids[-1]
assert final.tag == q("sectPr"); kids = kids[:-1]

def style(p):
    s = p.find(q("pPr") + "/" + q("pStyle")); return s.get(q("val")) if s is not None else ""
def text(p): return "".join(p.itertext()).strip()
def is_wide(el):
    if el.tag == q("tbl"):
        return len(el.findall(q("tblGrid") + "/" + q("gridCol"))) >= 4
    ext = el.find(".//{%s}extent" % WP)
    return ext is not None and int(ext.get("cx")) > COL_EMU

start = next(i for i, k in enumerate(kids) if k.tag == q("p") and style(k) == "Heading1" and text(k) == "Abstract")
mode = [1] * start + [2] * (len(kids) - start)
for i in range(start, len(kids)):
    k = kids[i]
    if not is_wide(k):
        continue
    mode[i] = 1
    if k.tag == q("tbl"):                       # caption above, optional italic note below
        j = i - 1
        if j >= start and kids[j].tag == q("p") and style(kids[j]) == "TableCaption":
            mode[j] = 1; j -= 1
        while j >= start and kids[j].tag == q("p") and (style(kids[j]).startswith("Heading")):
            mode[j] = 1; j -= 1
    else:                                       # figure: caption below
        if i + 1 < len(kids) and style(kids[i + 1]) == "FigureCaption":
            mode[i + 1] = 1

def sect(cols, first=False):
    s = etree.Element(q("sectPr"))
    for e in final:                              # schema order: refs, footnotePr, type, pgSz, pgMar, cols
        if e.tag in (q("headerReference"), q("footerReference"), q("footnotePr"), q("endnotePr")):
            s.append(copy.deepcopy(e))
    if not first:
        etree.SubElement(s, q("type")).set(q("val"), "continuous")
    sz = etree.SubElement(s, q("pgSz")); sz.set(q("w"), "12240"); sz.set(q("h"), "15840")
    mar = etree.SubElement(s, q("pgMar"))
    for a, v in (("top", "1080"), ("right", "1008"), ("bottom", "1440"), ("left", "1008"), ("header", "720"), ("footer", "720"), ("gutter", "0")):
        mar.set(q(a), v)
    c = etree.SubElement(s, q("cols")); c.set(q("num"), str(cols)); c.set(q("space"), "360")
    return s

for k in list(body): body.remove(k)
n_sections, first = 0, True
for i, k in enumerate(kids):
    body.append(k)
    if i + 1 < len(kids) and mode[i + 1] != mode[i]:
        s = sect(mode[i], first); first = False; n_sections += 1
        if k.tag == q("p") and k.find(q("pPr") + "/" + q("sectPr")) is None:
            ppr = k.find(q("pPr"))
            if ppr is None:
                ppr = etree.Element(q("pPr")); k.insert(0, ppr)
            rpr = ppr.find(q("rPr"))
            if rpr is not None: rpr.addprevious(s)
            else: ppr.append(s)
        else:                                   # a table cannot carry a section break
            p = etree.SubElement(body, q("p")); ppr = etree.SubElement(p, q("pPr"))
            sp = etree.SubElement(ppr, q("spacing"))
            for a, v in (("before", "0"), ("after", "0"), ("line", "20"), ("lineRule", "exact")): sp.set(q(a), v)
            ppr.append(s)
body.append(sect(mode[-1], first))
print("sections", n_sections + 1, "wide blocks", sum(1 for i in range(start, len(kids)) if mode[i] == 1 and (kids[i].tag == q("tbl") or kids[i].find(".//{%s}extent" % WP) is not None)))
zo = zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED)
for it in zi.infolist():
    zo.writestr(it.filename, etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True) if it.filename == "word/document.xml" else zi.read(it.filename))
zo.close(); os.replace(tmp, f)
