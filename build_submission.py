#!/usr/bin/env python3
"""Write the single-file submission version of a v13 manuscript.

The Springer Nature template asks for one .tex file without \\input. This
script takes <paper>/main_<lang>.tex (already compiled once, so that
main_<lang>.bbl exists), inlines generated/numbers_<lang>.tex, every
\\inputrows{generated/...} table body and the .bbl bibliography, and writes
<paper>/submission_<lang>/ with the .tex, the figures it uses and the class
and style files.

    python build_submission.py --paper ../../reports/v13 --lang en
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

    tex = tex.replace(f'\\input{{generated/numbers_{a.lang}.tex}}', read(f'generated/numbers_{a.lang}.tex'))
    tex = re.sub(r'\\makeatletter\n\\newcommand\{\\inputrows\}\[1\]\{\\@@input #1 \}\n\\makeatother\n', '', tex)
    tex = re.sub(r'\\inputrows\{(generated/[^}]+)\}', lambda m: read(m.group(1)), tex)
    if not os.path.exists(bbl):
        raise SystemExit(f'{bbl} not found: compile main_{a.lang}.tex with bibtex first')
    tex = tex.replace('\\bibliography{refs}', open(bbl, encoding='utf-8').read().rstrip('\n'))
    for bad in ('\\input{', '\\inputrows{', '\\bibliography{'):
        if bad in tex:
            raise SystemExit(f'unresolved {bad} in the submission file')
    with open(os.path.join(out, f'manuscript_{a.lang}.tex'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(tex)
    figs = sorted(set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', tex)))
    for fig in figs:
        shutil.copy(os.path.join(a.paper, fig), out)
    for f in ('sn-jnl.cls', 'sn-mathphys-num.bst'):
        shutil.copy(os.path.join(a.paper, 'sn', f), out)
    print(f'wrote {out}: manuscript_{a.lang}.tex and {len(figs)} figures')


if __name__ == '__main__':
    main()
