from docx import Document
from pathlib import Path
f=Path(r'C:\Users\hp\Downloads\conference-template-letter.docx'); d=Document(f)
print('sections',len(d.sections))
for s in d.sections: print('page',s.page_width.inches,s.page_height.inches,'margins',s.top_margin.inches,s.bottom_margin.inches,s.left_margin.inches,s.right_margin.inches,'cols',s._sectPr.xpath('./w:cols/@w:num'))
for st in d.styles:
 if st.type==1 and st.name in ['Normal','Title','Subtitle','Heading 1','Heading 2']:
  print('STYLE',st.name,'font',st.font.name,st.font.size.pt if st.font.size else None,'bold',st.font.bold,'align',st.paragraph_format.alignment,'spacing',st.paragraph_format.space_after.pt if st.paragraph_format.space_after else None)
for i,p in enumerate(d.paragraphs[:60]):
 if p.text.strip(): print(i,repr(p.text[:200]),'style=',p.style.name,'align=',p.alignment)
print('tables',len(d.tables))
