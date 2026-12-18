#!/bin/bash
# Build paper_icml2027 in a temporary copy and report whether the main text ends on page 8.
W=$(mktemp -d); cp -r /network/scratch/i/istabrak.abbes/rethink_forgetting/paper_icml2027/. $W; cd $W
for i in 1 2 3; do pdflatex -interaction=nonstopmode main.tex >/dev/null; [ $i = 1 ] && bibtex main | grep -i warn; done
grep -aE "undefined|^! |multiply" main.log | head; echo "overfull: $(grep -c Overfull main.log)"
~/envs/rethink/bin/python -c "
from pypdf import PdfReader
r=PdfReader('main.pdf'); print(len(r.pages),'pages')
t=[x for x in r.pages[8].extract_text().split('\n') if not (x.strip().isdigit() and len(x.strip())==3)]
i=next((i for i,x in enumerate(t) if 'Impact Statement' in x or x.strip()=='References'),None); print('lines over page 8:',i); print(t[:4])" 2>/dev/null
echo "build dir: $W"
