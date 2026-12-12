#!/usr/bin/env python3
"""Write the submission package of the v14 manuscript (Knowledge-Based Systems).

Takes <paper>/main_<lang>.tex (already compiled with bibtex, so that
main_<lang>.bbl exists), inlines generated/numbers_<lang>.tex, every
\\inputrows{generated/...} table body and the .bbl bibliography, and writes
<paper>/submission_<lang>/ with the single .tex file, the figures it uses, the
bibliography style, the highlights, the graphical abstract and the cover
letter (if compiled).

    python build_submission_v14.py --paper ../../reports/v14 --lang en [--compile]
"""
import argparse
import os
import re
import shutil
import subprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paper', required=True)
    ap.add_argument('--lang', choices=('en', 'pt'), default='en')
    ap.add_argument('--compile', action='store_true',
                    help='compile the submission file with pdflatex and keep only the upload files')
    a = ap.parse_args()
    src = os.path.join(a.paper, f'main_{a.lang}.tex')
    bbl = os.path.join(a.paper, f'main_{a.lang}.bbl')
    out = os.path.join(a.paper, f'submission_{a.lang}')
    # the folder is fully generated: clear it so that only the upload files remain
    if os.path.isdir(out):
        for f in os.listdir(out):
            p = os.path.join(out, f)
            if os.path.isfile(p):
                os.remove(p)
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
    # remove the full-line comments (development notes and the %Type lines of
    # the .bbl); a line that holds only a comment produces no output in TeX
    if re.search(r'\\begin\{(verbatim|lstlisting|minted)\}', tex):
        raise SystemExit('verbatim environment found: comment removal not applied')
    n_com = sum(1 for ln in tex.split('\n') if re.match(r'\s*%', ln))
    tex = '\n'.join(ln for ln in tex.split('\n') if not re.match(r'\s*%', ln))
    tex = re.sub(r'\n{3,}', '\n\n', tex)
    if re.search(r'(?<!\\)%', tex):
        raise SystemExit('trailing comment left in the submission file')
    print(f'comment lines removed: {n_com}')
    with open(os.path.join(out, f'manuscript_{a.lang}.tex'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(tex)
    figs = sorted(set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', tex)))
    # Editorial Manager rejects two files with the same name and different
    # extensions: only the vector PDF of the graphical abstract is copied (PDF
    # is among the Elsevier graphical-abstract file types; PNG is not), and the
    # compiled manuscript is renamed to manuscript_<lang>_compiled.pdf.
    extra = ['elsarticle-num-names.bst', f'highlights_{a.lang}.txt', f'graphical_abstract_{a.lang}.pdf',
             'cover_letter.pdf']
    copied = 0
    for f in figs + extra:
        p = os.path.join(a.paper, f)
        if os.path.exists(p):
            shutil.copy(p, out)
            copied += 1
        else:
            print('not found, skipped:', f)
    print(f'wrote {out}: manuscript_{a.lang}.tex, {len(figs)} figures, {copied} files copied')
    if a.compile:
        stem = f'manuscript_{a.lang}'
        for _ in range(2):
            r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', f'{stem}.tex'],
                               cwd=out, capture_output=True, text=True, errors='replace')
            if r.returncode:
                raise SystemExit(f'pdflatex failed; see {out}/{stem}.log')
        log = open(os.path.join(out, f'{stem}.log'), encoding='latin-1').read()
        print('undefined references:', log.count('undefined'), '| overfull boxes:', log.count('Overfull'))
        os.replace(os.path.join(out, f'{stem}.pdf'), os.path.join(out, f'{stem}_compiled.pdf'))
        for ext in ('aux', 'log', 'out', 'spl'):
            p = os.path.join(out, f'{stem}.{ext}')
            if os.path.exists(p):
                os.remove(p)
        print(f'compiled: {stem}_compiled.pdf')
        # source archive for the Elsevier submission service: flat, no subfolders
        import zipfile
        src_files = [f'{stem}.tex', 'elsarticle-num-names.bst'] + [os.path.basename(f) for f in figs]
        with zipfile.ZipFile(os.path.join(out, f'{stem}_latex.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
            for f in src_files:
                z.write(os.path.join(out, f), arcname=f)
        print(f'archive: {stem}_latex.zip ({len(src_files)} files)')


if __name__ == '__main__':
    main()
