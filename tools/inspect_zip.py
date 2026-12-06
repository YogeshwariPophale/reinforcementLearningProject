import zipfile
p=r'C:\Users\hp\Downloads\conference-template-letter.docx'
print(zipfile.is_zipfile(p))
with zipfile.ZipFile(p) as z:
 print(z.namelist())
 for n in z.namelist():
  if n in ['[Content_Types].xml','_rels/.rels','word/document.xml']:
   print(n,z.read(n)[:1000])
