#!/usr/bin/env python3
"""Page-by-page text comparison of the compiled GROUND_V4.pdf against the original PDF.

Usage: python3 verify_pages.py [compiled.pdf] [original.pdf] [n_diffs_per_page]

Both PDFs are read with PyMuPDF. Text is normalised before comparison:
  * fi/fl/ff ligature code points -> letters; curly quotes -> straight quotes;
  * glyph aliases that differ only between pdfTeX and XeTeX ToUnicode maps
    (large union/vee operators, cases braces, \\mapsto) are unified;
  * a hyphen at a line end is removed (word broken differently), all remaining
    hyphens and all whitespace are removed (lenient mode), so that only the
    sequence of characters on the page is compared, not line/column breaks.
A page counts as identical when the lenient-normalised strings are equal.
"""
import sys, re, difflib
import fitz  # PyMuPDF

ALIAS = [('ﬁ', 'fi'), ('ﬂ', 'fl'), ('ﬀ', 'ff'), ('ﬃ', 'ffi'), ('ﬄ', 'ffl'),
         ('’', "'"), ('“', '"'), ('”', '"'), ('­', ''),
         ('(︄', '('), (')︄', ')'), ('(︁', '('), (')︁', ')'),
         ('⋃︂', '∪'), ('⋁︂', '∨'),
         ('↦→', '→'), ('7→', '→'),
         ('⎧', ''), ('⎪', ''), ('⎨', ''), ('⎩', ''),
         ('', ''), ('', ''), ('', ''), ('', ''), ('−', '-')]

def norm(t, lenient=True):
    for a, b in ALIAS:
        t = t.replace(a, b)
    t = re.sub(r'-\n', '', t)
    if lenient:
        t = t.replace('-', '')
        t = re.sub(r'\s+', '', t)
    else:
        t = re.sub(r'\s+', ' ', t)
    return t.strip()

def main():
    new = sys.argv[1] if len(sys.argv) > 1 else 'GROUND_V4.pdf'
    ref = sys.argv[2] if len(sys.argv) > 2 else '../GROUND_V4.pdf'
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    dn, dr = fitz.open(new), fitz.open(ref)
    print(f'pages: compiled {len(dn)}, original {len(dr)}')
    same = same_strict = 0; ratios = []
    for i in range(max(len(dn), len(dr))):
        tr = dr[i].get_text() if i < len(dr) else ''
        tn = dn[i].get_text() if i < len(dn) else ''
        a, b = norm(tr), norm(tn)
        if norm(tr, False) == norm(tn, False):
            same_strict += 1
        if a == b:
            same += 1; ratios.append(1.0); continue
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        ratios.append(sm.ratio())
        ops = [o for o in sm.get_opcodes() if o[0] != 'equal']
        print(f'--- page {i+1}: similarity {sm.ratio():.4f}, {len(ops)} differing spans')
        for tag, i1, i2, j1, j2 in ops[:k]:
            print(f'   {tag}: original[{a[max(0,i1-25):i2+25]!r}] compiled[{b[max(0,j1-25):j2+25]!r}]')
    n = max(len(dn), len(dr))
    print(f'identical pages (line-break/hyphenation-insensitive): {same}/{n}; '
          f'identical pages (whitespace-insensitive only): {same_strict}/{n}; '
          f'mean page similarity {sum(ratios)/n:.4f}')

if __name__ == '__main__':
    main()
