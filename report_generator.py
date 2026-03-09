from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from datetime import datetime


def generate_lab_report(food, method, result):

    filename = f"report_{food}_{datetime.now().timestamp()}.pdf"

    filepath = f"static/reports/{filename}"

    styles = getSampleStyleSheet()

    elements = []

    elements.append(Paragraph("KnowUrBite Food Safety Laboratory Report", styles['Title']))
    elements.append(Spacer(1,20))

    elements.append(Paragraph(f"<b>Food Sample:</b> {food}", styles['Normal']))
    elements.append(Paragraph(f"<b>Test Method:</b> {method}", styles['Normal']))
    elements.append(Paragraph(f"<b>Result:</b> {result}", styles['Normal']))
    elements.append(Paragraph(f"<b>Timestamp:</b> {datetime.now()}", styles['Normal']))
    elements.append(Paragraph(f"<b>Laboratory:</b> KnowUrBite Lab", styles['Normal']))

    elements.append(Spacer(1,30))

    elements.append(Paragraph("This report was generated automatically by the KnowUrBite AI Food Safety System.", styles['Italic']))

    pdf = SimpleDocTemplate(filepath, pagesize=A4)
    pdf.build(elements)

    return filename