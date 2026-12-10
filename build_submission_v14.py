#!/usr/bin/env python3
"""Write the submission package of the v14 manuscript (Knowledge-Based Systems).

Takes <paper>/main_<lang>.tex (already compiled with bibtex, so that
main_<lang>.bbl exists), inlines generated/numbers_<lang>.tex, every
\\inputrows{generated/...} table body and the .bbl bibliography, and writes
<paper>/submission_<lang>/ with the single .tex file, the figures it uses, the
bibliography style, the highlights, the graphical abstract and the cover
letter (if compiled).

    python build_submission_v14.py --paper ../../reports/v14 --lang en
"""
import argparse
import os
import re
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paper', required=True)
    ap.add_argument('--lang', choices=('en', 'pt'), default='en')
    a = ap.parse_args()
    src = os.path.join(a.paper, f'main_{a.lang}.tex')
    bbl = os.path.join(a.paper, f'main_{a.lang}.bbl')
    out = os.path.join(a.paper, f'submission_{a.lang}')
    os.makedirs(out, exist_ok=True)
    tex = open(src, encoding='utf-8').read()

    def read(rel):
        with open(os.path.join(a.paper, rel), encoding='utf-8') as f:
            return f.read().rstrip('\n')

    tex = re.sub(r'\\makeatletter\n\\newcommand\{\\inputrows\}\[1\]\{\\@@input #1 \}\n\\makeatother\n', '', tex)
    tex = re.sub(r'\\inputrows\{(generated/[^}]+)\}', lambda m: read(m.group(1)), tex)
    # inline only the generated number macros that the manuscript uses
    used = set(re.findall(r'\\([A-Za-z]+)', tex))
    keep = [ln for ln in read(f'generated/numbers_{a.lang}.tex').split('\n')
            if not ln.startswith('\\newcommand{\\')
            or re.match(r'\\newcommand\{\\([A-Za-z]+)\}', ln).group(1) in used]
    print(f'number macros inlined: {sum(ln.startswith(chr(92) + "newcommand") for ln in keep)}')
    tex = tex.replace(f'\\input{{generated/numbers_{a.lang}.tex}}', '\n'.join(keep))
    if not os.path.exists(bbl):
        raise SystemExit(f'{bbl} not found: compile main_{a.lang}.tex with bibtex first')
    tex = tex.replace('\\bibliography{refs}', open(bbl, encoding='utf-8').read().rstrip('\n'))
    for bad in ('\\input{', '\\inputrows{', '\\bibliography{'):
        if bad in tex:
            raise SystemExit(f'unresolved {bad} in the submission file')
    with open(os.path.join(out, f'manuscript_{a.lang}.tex'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(tex)
    figs = sorted(set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', tex)))
    extra = ['elsarticle-num-names.bst', f'highlights_{a.lang}.txt', f'graphical_abstract_{a.lang}.png',
             f'graphical_abstract_{a.lang}.pdf', 'cover_letter.pdf']
    copied = 0
    for f in figs + extra:
        p = os.path.join(a.paper, f)
        if os.path.exists(p):
            shutil.copy(p, out)
            copied += 1
        else:
            print('not found, skipped:', f)
    print(f'wrote {out}: manuscript_{a.lang}.tex, {len(figs)} figures, {copied} files copied')


if __name__ == '__main__':
    main()
