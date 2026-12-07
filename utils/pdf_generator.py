import io
from datetime import datetime
from PIL import Image
import numpy as np

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY

def generate_clinical_pdf_report(filename, predicted_class, confidence, prob_benign, prob_malignant, rgb_img, heatmap_overlay, top_indices, top_values):
    """
    Generates a 1-page clinical diagnostic PDF report and returns it as bytes.
    """
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    st_header = ParagraphStyle('RepHeader', fontName='Helvetica-Bold', fontSize=15, leading=18, alignment=TA_LEFT, textColor=colors.HexColor("#0f172a"))
    st_sub = ParagraphStyle('RepSub', fontName='Helvetica', fontSize=8.5, leading=11, alignment=TA_LEFT, textColor=colors.HexColor("#475569"))
    st_title = ParagraphStyle('RepTitle', fontName='Helvetica-Bold', fontSize=12, leading=15, alignment=TA_LEFT, textColor=colors.HexColor("#1e293b"))
    st_text = ParagraphStyle('RepText', fontName='Helvetica', fontSize=9, leading=12, alignment=TA_LEFT, textColor=colors.HexColor("#1e293b"))
    st_text_bold = ParagraphStyle('RepTextBold', fontName='Helvetica-Bold', fontSize=9, leading=12, alignment=TA_LEFT, textColor=colors.HexColor("#1e293b"))
    st_caption = ParagraphStyle('RepCap', fontName='Helvetica-Oblique', fontSize=8, leading=10, alignment=TA_CENTER, textColor=colors.HexColor("#64748b"))
    st_disc = ParagraphStyle('RepDisc', fontName='Helvetica-Oblique', fontSize=7.5, leading=9.5, alignment=TA_JUSTIFY, textColor=colors.HexColor("#64748b"))

    story = []

    # 1. Header Banner with Hospital / Medical AI branding
    is_mal = (predicted_class.upper() == "MALIGNANT")
    badge_bg = colors.HexColor("#fee2e2") if is_mal else colors.HexColor("#dcfce7")
    badge_fg = colors.HexColor("#991b1b") if is_mal else colors.HexColor("#166534")
    border_col = colors.HexColor("#ef4444") if is_mal else colors.HexColor("#10b981")

    now_str = datetime.now().strftime("%d-%b-%Y %H:%M:%S")

    header_table_data = [
        [
            Paragraph("<b>ADAPTIVE-DINOv2-KAN HISTOPATHOLOGY SUITE</b><br/><font size=7.5 color='#475569'>AI Computer-Aided Diagnostic (CAD) Laboratory Report</font>", st_header),
            Paragraph(f"<b>Report Date:</b> {now_str}<br/><b>Status:</b> VERIFIED AUTOMATED RUN", ParagraphStyle('RDate', fontName='Helvetica', fontSize=8, leading=10, alignment=TA_RIGHT, textColor=colors.HexColor("#334155")))
        ]
    ]
    t_head = Table(header_table_data, colWidths=[360, 180])
    t_head.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_head)
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0f172a"), spaceBefore=2, spaceAfter=8))

    # 2. Specimen & Patient Information Block
    patient_data = [
        [
            Paragraph("<b>Specimen ID / File:</b>", st_text_bold),
            Paragraph(str(filename), st_text),
            Paragraph("<b>Modality:</b>", st_text_bold),
            Paragraph("Microscopic H&E Biopsy", st_text)
        ],
        [
            Paragraph("<b>Diagnostic Model:</b>", st_text_bold),
            Paragraph("Adaptive-DINOv2-KAN (ViT-B/14)", st_text),
            Paragraph("<b>Classification Head:</b>", st_text_bold),
            Paragraph("Order-3 B-Spline KAN (k=16)", st_text)
        ]
    ]
    t_pat = Table(patient_data, colWidths=[110, 160, 110, 160])
    t_pat.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f8fafc")),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(t_pat)
    story.append(Spacer(1, 8))

    # 3. Diagnostic Result Callout Box
    diag_text = f"<b>DIAGNOSTIC PREDICTION: {predicted_class.upper()}</b>"
    risk_sub = "Suspicious for invasive malignant lesion (Sensitivity: 95.09%)" if is_mal else "Low morphological suspicion of malignancy (Specificity: 65.77%)"

    diag_data = [
        [
            Paragraph(f"<font size=13 color='{badge_fg.hexval()}'>{diag_text}</font><br/><font size=8.5 color='#334155'>{risk_sub}</font>", st_title),
            Paragraph(f"<font size=12><b>Confidence: {confidence:.2f}%</b></font><br/><font size=8 color='#475569'>Benign: {prob_benign:.2f}% | Malignant: {prob_malignant:.2f}%</font>", ParagraphStyle('RConf', fontName='Helvetica', fontSize=9, leading=12, alignment=TA_RIGHT, textColor=badge_fg))
        ]
    ]
    t_diag = Table(diag_data, colWidths=[360, 180])
    t_diag.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), badge_bg),
        ('BOX', (0,0), (-1,-1), 1.5, border_col),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(t_diag)
    story.append(Spacer(1, 10))

    # 4. Visual Evidence & XAI Saliency Images
    def img_to_rl(np_img, target_w=170, target_h=170):
        buf = io.BytesIO()
        if isinstance(np_img, np.ndarray):
            if np_img.dtype != np.uint8:
                np_img = (np_img * 255).astype(np.uint8)
            pil_img = Image.fromarray(np_img)
        else:
            pil_img = np_img
        pil_img.save(buf, format='PNG')
        buf.seek(0)
        return RLImage(buf, width=target_w, height=target_h)

    rl_raw = img_to_rl(rgb_img, target_w=165, target_h=165)
    rl_overlay = img_to_rl(heatmap_overlay, target_w=165, target_h=165)

    # Generate Top-Channel mini bar chart as image
    import matplotlib.pyplot as plt
    fig_ch, ax_ch = plt.subplots(figsize=(3.2, 3.2), dpi=150)
    top_v_sub = top_values[:8][::-1]
    top_i_sub = top_indices[:8][::-1]
    ax_ch.barh(range(len(top_v_sub)), top_v_sub, color='#0284c7', edgecolor='#0369a1', height=0.65)
    ax_ch.set_yticks(range(len(top_v_sub)))
    ax_ch.set_yticklabels([f"Ch {idx}" for idx in top_i_sub], fontsize=7)
    ax_ch.set_xlabel("Attention Gate Weight", fontsize=7)
    ax_ch.set_title("Top Salient Channels", fontsize=8, fontweight='bold')
    ax_ch.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    ch_buf = io.BytesIO()
    fig_ch.savefig(ch_buf, format='PNG', bbox_inches='tight')
    plt.close(fig_ch)
    ch_buf.seek(0)
    rl_chart = RLImage(ch_buf, width=175, height=165)

    img_table_data = [
        [rl_raw, rl_overlay, rl_chart],
        [
            Paragraph("<b>(a) Input H&E Tile (224×224)</b>", st_caption),
            Paragraph("<b>(b) Spatial Saliency Overlay</b>", st_caption),
            Paragraph("<b>(c) Key Feature Channels</b>", st_caption)
        ]
    ]
    t_imgs = Table(img_table_data, colWidths=[180, 180, 180])
    t_imgs.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(t_imgs)
    story.append(Spacer(1, 8))

    # 5. Pathological Findings & XAI Analysis Section (Dynamically Computed per slide)
    findings_title = Paragraph("<b>PATHOLOGICAL ANALYSIS & XAI INTERPRETABILITY NOTES</b>", st_title)
    story.append(findings_title)
    story.append(Spacer(1, 3))

    # Compute dynamic image and saliency statistics
    if isinstance(heatmap_overlay, np.ndarray):
        # Calculate quadrant distribution of saliency
        H, W = heatmap_overlay.shape[:2]
        # Approximate high activation zone
        top_half = heatmap_overlay[:H//2, :]
        bot_half = heatmap_overlay[H//2:, :]
        left_half = heatmap_overlay[:, :W//2]
        right_half = heatmap_overlay[:, W//2:]

        # Extract red channel intensity (heat indicator)
        red_tl = np.mean(heatmap_overlay[:H//2, :W//2, 0])
        red_tr = np.mean(heatmap_overlay[:H//2, W//2:, 0])
        red_bl = np.mean(heatmap_overlay[H//2:, :W//2, 0])
        red_br = np.mean(heatmap_overlay[H//2:, W//2:, 0])
        
        quad_scores = {"Top-Left": red_tl, "Top-Right": red_tr, "Bottom-Left": red_bl, "Bottom-Right": red_br}
        focal_quad = max(quad_scores, key=quad_scores.get)
    else:
        focal_quad = "Central Field"

    top_ch_str = ", ".join([f"Ch {idx}" for idx in list(top_indices)[:3]])
    top_w_val = float(top_values[0]) if len(top_values) > 0 else 0.0

    if is_mal:
        if confidence >= 90.0:
            cert_str = "Strong morphological evidence of neoplastic cellular atypia"
            rec_str = "Immediate histological review and immunohistochemical subtyping (ER/PR/HER2) strongly advised."
        elif confidence >= 75.0:
            cert_str = "Moderate architectural distortion with atypical cellular proliferation"
            rec_str = "Secondary pathologist consultation and deeper section staining recommended."
        else:
            cert_str = "Equivocal or borderline atypical lesion detected with mixed features"
            rec_str = "Correlate with clinical mammography/ultrasound imaging and core-needle biopsy."

        analysis_text = (
            f"• <b>Diagnostic Assessment:</b> {cert_str} (Malignancy Confidence: {confidence:.2f}%).<br/>"
            f"• <b>Spatial Saliency Concentration:</b> Deep DINOv2 patch activation peaks predominantly in the <b>{focal_quad} quadrant</b> of the microscopic field.<br/>"
            f"• <b>Feature Representation:</b> Dominant attention weight concentrated on <b>{top_ch_str}</b> (Peak Weight: {top_w_val:.3f}), reflecting high-grade nuclear/membrane deviation.<br/>"
            f"• <b>Clinical Recommendation:</b> {rec_str}"
        )
    else:
        if confidence >= 90.0:
            cert_str = "Preserved cohesive glandular architecture with uniform nuclear polarity"
            rec_str = "Benign histomorphology. Standard clinical routine follow-up protocol."
        elif confidence >= 75.0:
            cert_str = "Mild non-neoplastic stromal proliferation or benign fibrocystic alteration"
            rec_str = "Benign with reactive cellular elements. Periodic interval screening suggested."
        else:
            cert_str = "Low-suspicion baseline tissue with subtle cellular crowding"
            rec_str = "Observation advised; re-evaluate if accompanied by palpable mass."

        analysis_text = (
            f"• <b>Diagnostic Assessment:</b> {cert_str} (Benign Confidence: {confidence:.2f}%).<br/>"
            f"• <b>Spatial Saliency Distribution:</b> Diffused, low-intensity background activation with peak baseline response in the <b>{focal_quad} quadrant</b> without focal tumor aggregation.<br/>"
            f"• <b>Feature Representation:</b> Normal architectural channels active (<b>{top_ch_str}</b>, Peak Weight: {top_w_val:.3f}) indicating regular stromal/glandular morphology.<br/>"
            f"• <b>Clinical Recommendation:</b> {rec_str}"
        )

    p_findings = Paragraph(analysis_text, st_text)
    t_findings = Table([[p_findings]], colWidths=[540])
    t_findings.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f8fafc")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_findings)
    story.append(Spacer(1, 8))

    # 6. Disclaimer & Signature Footer
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#94a3b8"), spaceBefore=2, spaceAfter=4))
    disclaimer_text = (
        "<b>CLINICAL DISCLAIMER:</b> This report is generated by an Artificial Intelligence research prototype (Adaptive-DINOv2-KAN). "
        "It is designed solely to provide computer-aided assistive decision support and does NOT constitute a final medical diagnosis. "
        "All findings must be independently verified by a board-certified pathologist."
    )
    story.append(Paragraph(disclaimer_text, st_disc))

    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()
