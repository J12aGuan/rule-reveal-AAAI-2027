"""Convert the text in a one-page vector figure to outlines, leaving every other mark untouched.

usage: outline_fonts.py <in.pdf> <out.pdf>

Why: the AAAI author kit forbids Type 3 fonts and says that CID / Identity-H fonts "must be
converted to outlines or removed from the document (even if they are in a graphics file
embedded in the document)". Matplotlib embeds its TrueType fonts as CID fonts with Identity-H
encoding, so its figures are passed through this script.

How:
  1. the text-drawing blocks (BT ... ET) are removed from the page's content stream and the
     font resources are dropped, so the lines, markers, dashes and shading stay exactly as
     the plotting library wrote them;
  2. the same page is exported as SVG with every glyph drawn as a path, and only the glyph
     definitions and their placements are kept;
  3. that text-only drawing is placed on top of the page from step 1.
The result is checked: no font may remain, the page size must be unchanged, and the input and
output are rendered at 300 dpi and compared.
"""
import re
import sys

import pymupdf

NL = chr(10)
src, dst = sys.argv[1], sys.argv[2]
doc = pymupdf.open(src)
assert len(doc) == 1, 'expected a one-page figure'
page = doc[0]
before = page.get_pixmap(dpi=300, alpha=False)
n_fonts_before = len(page.get_fonts(full=True))

# ---- 2. text as glyph outlines (taken before the text is removed) ------------
svg = page.get_svg_image(text_as_path=True)
head = svg[:svg.index('>') + 1]
glyph_defs = re.findall(r'<path id="font_[^>]*/>', svg)
uses = re.findall(r'<use [^>]*/>', svg)
assert uses and glyph_defs, 'no text found in the figure'
assert len(re.findall(r'<use\b', svg)) == len(uses)
text_svg = head + NL + '<defs>' + NL + NL.join(glyph_defs) + NL + '</defs>' + NL + NL.join(uses) + NL + '</svg>'
text_pdf = pymupdf.open('pdf', pymupdf.open(stream=text_svg.encode('utf-8'), filetype='svg').convert_to_pdf())
assert not text_pdf[0].get_fonts(full=True)

# ---- 1. remove the text blocks and the fonts from the original page ----------
page.clean_contents()
xrefs = page.get_contents()
assert len(xrefs) == 1
stream = doc.xref_stream(xrefs[0])
n_bt = len(re.findall(rb'(?<![A-Za-z0-9])BT(?![A-Za-z0-9])', stream))
stripped, n_removed = re.subn(rb'(?<![A-Za-z0-9])BT(?![A-Za-z0-9]).*?(?<![A-Za-z0-9])ET(?![A-Za-z0-9])', b' ', stream, flags=re.S)
assert n_removed == n_bt and n_bt > 0
doc.update_stream(xrefs[0], stripped)
doc.xref_set_key(page.xref, 'Resources/Font', 'null')

# ---- 3. overlay the outlined text ---------------------------------------------
page.show_pdf_page(page.rect, text_pdf, 0)
doc.set_metadata({})
doc.save(dst, garbage=4, deflate=True, clean=True)

# ---- checks ---------------------------------------------------------------------
chk = pymupdf.open(dst)
fonts = [f for p in chk for f in p.get_fonts(full=True)]
after = chk[0].get_pixmap(dpi=300, alpha=False)
assert (before.width, before.height) == (after.width, after.height)
assert tuple(round(v, 3) for v in chk[0].rect) == tuple(round(v, 3) for v in pymupdf.open(src)[0].rect)
sa, sb = before.samples, after.samples
n = len(sa)
big = sum(1 for i in range(n) if abs(sa[i] - sb[i]) > 48)
mean = sum(abs(sa[i] - sb[i]) for i in range(n)) / n
print('%s: text blocks %d, glyph placements %d, fonts %d -> %d, page %s unchanged, '
      'samples differing by more than 48 of 255: %.4f%%, mean difference %.3f of 255'
      % (src.replace(chr(92), '/').split('/')[-1], n_bt, len(uses), n_fonts_before, len(fonts),
         tuple(round(v, 2) for v in chk[0].rect), 100.0 * big / n, mean))
assert not fonts, 'a font is still embedded'
