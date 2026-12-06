import zipfile,re
src=r'C:\Users\hp\Downloads\conference-template-letter.docx'; out='tmp/template_transitional.docx'
with zipfile.ZipFile(src) as a, zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as b:
 for n in a.namelist():
  x=a.read(n)
  if n.endswith('.rels'):
   x=x.replace(b'http://purl.oclc.org/ooxml/officeDocument/relationships/',b'http://schemas.openxmlformats.org/officeDocument/2006/relationships/')
  if n.endswith('.xml'):
   x=x.replace(b'http://purl.oclc.org/ooxml/wordprocessingml/main',b'http://schemas.openxmlformats.org/wordprocessingml/2006/main')
  b.writestr(n,x)
from docx import Document
d=Document(out)
print('sections',len(d.sections))
for s in d.sections: print('page',s.page_width.inches,s.page_height.inches,'margins',*[round(x.inches,2) for x in [s.top_margin,s.bottom_margin,s.left_margin,s.right_margin]])
for i,p in enumerate(d.paragraphs):
 if p.text.strip(): print(i,repr(p.text[:140]),p.style.name)
