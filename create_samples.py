import os
import docx

def create_txt(path):
    text = """Employee Handbook
=================
Welcome to the Company! This handbook outlines our core policies.

Probationary Period:
All new employees undergo a probation period of 3 months. During probation, either the company or the employee can terminate the employment with a 1 week notice period. Upon successful completion of probation, the employee is confirmed.

Notice Period:
For confirmed permanent employees, the standard notice period is 30 days. Notice must be provided in writing to the HR department.

Employee Conduct:
We maintain a professional, inclusive, and respectful working environment. Discrimination or harassment of any kind is strictly prohibited.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Created TXT: {path}")

def create_docx(path):
    doc = docx.Document()
    doc.add_heading("Leave Policy", level=0)
    
    doc.add_heading("1. Annual Leave Allowance", level=1)
    doc.add_paragraph(
        "All confirmed employees are entitled to 24 days of annual leave per calendar year. "
        "For employees who join mid-year or work part-time, this leave allowance is pro-rated accordingly."
    )
    
    doc.add_heading("2. Carry Forward Rules", level=1)
    doc.add_paragraph(
        "We encourage employees to utilize their leave. However, a maximum of 5 days of unused annual leave "
        "can be carried forward to the next calendar year. Any carried forward leave must be utilized by "
        "March 31st of the following year, after which it will lapse. Any remaining unused leave beyond 5 days "
        "at the end of the year will automatically lapse."
    )
    
    doc.add_heading("3. Sick Leave and Casual Leave", level=1)
    doc.add_paragraph(
        "Employees are entitled to 10 days of sick leave and 6 days of casual leave per year. "
        "Sick leave of more than 3 consecutive days requires a medical certificate."
    )
    
    doc.save(path)
    print(f"Created DOCX: {path}")

def create_pdf(path):
    # A valid minimal PDF with a single page and text layout
    pdf_content = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> /MediaBox [0 0 612 792] /Contents 4 0 R >>
endobj
4 0 obj
<< /Length 300 >>
stream
BT
/F1 14 Tf
72 712 Td
(Company Policy Document) Tj
/F1 12 Tf
0 -30 Td
(1. Remote Work Policy: We support a hybrid model. Employees) Tj
0 -15 Td
(can work from home for up to 2 days per week, subject to) Tj
0 -15 Td
(prior manager approval.) Tj
0 -30 Td
(2. Core Working Hours: Our core working hours are from) Tj
0 -15 Td
(10:00 AM to 4:00 PM local time. All employees must be) Tj
0 -15 Td
(reachable during these core hours.) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000120 00000 n
0000000273 00000 n
trailer
<< /Size 5 /Root 1 0 R >>
startxref
595
%%EOF
"""
    with open(path, "wb") as f:
        f.write(pdf_content)
    print(f"Created PDF: {path}")

def main():
    os.makedirs("sample_documents", exist_ok=True)
    create_txt("sample_documents/employee_handbook.txt")
    create_pdf("sample_documents/company_policy.pdf")
    create_docx("sample_documents/leave_policy.docx")

if __name__ == "__main__":
    main()
