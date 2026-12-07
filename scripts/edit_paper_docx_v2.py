import shutil
import sys
import zipfile
from pathlib import Path

import docx

SRC = Path("/Users/prince/Desktop/proj1_docs/research_paper 1.docx")
OUT = Path("/Users/prince/Desktop/proj1_docs/research_paper 2.docx")
NEW_FIG = Path("/Users/prince/.gemini/antigravity/brain/9f6c1b27-3fa8-430c-affb-8ce16634e9f8/.user_uploaded/media_1791910770896.png")
TMP = Path("/tmp/rp/stage.docx")

# (old, new) substring replacements, applied run-aware so formatting is preserved
REPLACEMENTS = [
    # ---- first person -> impersonal ----
    ("In this work, we propose Adaptive-DINOv2-KAN", "This work proposes Adaptive-DINOv2-KAN"),
    ("our framework extracts", "the proposed framework extracts"),
    ("Furthermore, we develop a spatial", "Furthermore, this paper develops a spatial"),
    ("our model achieves", "the proposed model achieves"),
    ("Our approach synthesizes", "The proposed approach synthesizes"),
    ("In this work, we strictly enforce patient-level isolation across all experimental splits.",
     "In this work, patient-level isolation is strictly enforced across all experimental splits."),
    ("Our work builds upon", "The proposed work builds upon"),
    ("In this paper, we adapt KANs to", "In this paper, KANs are adapted to"),
    ("We evaluate on the official", "Evaluation is performed on the official"),
    ("We explicitly note that", "It is explicitly noted that"),
    ("Our formal experimental results", "The formal experimental results"),
    ("In this paper, we introduced Adaptive-DINOv2-KAN", "This paper introduced Adaptive-DINOv2-KAN"),
    # ---- numeric-only citations (no author names) ----
    ("Spanhol et al. [3]", "[3]"),
    ("Bardou et al. [5]", "[5]"),
    ("Celik et al. [6]", "[6]"),
    ("Alom et al. [7]", "[7]"),
    ("Gour et al. [8]", "[8]"),
    ("introduced by Dosovitskiy et al. [16]", "introduced in [16]"),
    ("developed by Oquab et al. [11]", "developed in [11]"),
    ("Chen et al. [17] and Ciga et al. [12]", "[17] and [12]"),
    ("Wang et al. [10] and Woo et al. [20]", "[10] and [20]"),
    ("formulated by mathematicians Andrey Kolmogorov [22] and Vladimir Arnold [23]", "formulated in [22] and [23]"),
    ("Liu et al. [13]", "[13]"),
    # ---- reference list typo ----
    ("M.连续", "M. Tegmark"),
    # ---- caption ----
    ("FIGURE 1. Architectural Pipeline of Adaptive-DINOv2-KAN: Multi-scale feature extraction from DINOv2 (Layers 4, 8, 12), Squeeze-and-Excitation channel refinement, adaptive multi-scale fusion with Softmax weight normalization, residual attention gating, and Order-3 B-Spline KAN classification.",
     "FIGURE 1. Architecture of Adaptive-DINOv2-KAN."),
]


def replace_in_paragraph(p, old, new):
    runs = p.runs
    texts = [r.text for r in runs]
    full = "".join(texts)
    idx = full.find(old)
    if idx < 0:
        return False
    end = idx + len(old)
    pos = 0
    first = last = None
    for i, t in enumerate(texts):
        s, e = pos, pos + len(t)
        if first is None and idx < e:
            first = i
        if end <= e:
            last = i
            break
        pos = e
    start_off = idx - sum(len(t) for t in texts[:first])
    end_off = end - sum(len(t) for t in texts[:last])
    if first == last:
        t = texts[first]
        runs[first].text = t[:start_off] + new + t[end_off:]
    else:
        runs[first].text = texts[first][:start_off] + new
        for k in range(first + 1, last):
            runs[k].text = ""
        runs[last].text = texts[last][end_off:]
    return True


def main():
    d = docx.Document(str(SRC))
    counts = {}
    for p in d.paragraphs:
        for old, new in REPLACEMENTS:
            while replace_in_paragraph(p, old, new):
                counts[old] = counts.get(old, 0) + 1
    for t in d.tables:
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    for old, new in REPLACEMENTS:
                        while replace_in_paragraph(p, old, new):
                            counts[old] = counts.get(old, 0) + 1

    # remove duplicated typed bullet glyph where Word list numbering already supplies the bullet
    stripped = 0
    for p in d.paragraphs:
        if p._p.xpath("./w:pPr/w:numPr") and p.text.startswith("\u2022"):
            for r in p.runs:
                if r.text.strip():
                    r.text = r.text.lstrip("\u2022").lstrip()
                    stripped += 1
                    break

    # fix aspect ratio of the architecture figure paragraph (image10.png)
    from PIL import Image
    w, h = Image.open(NEW_FIG).size
    for p in d.paragraphs:
        blips = p._p.xpath(".//a:blip")
        names = p._p.xpath(".//wp:docPr/@name")
        if blips and names and names[0] == "image10.png":
            cx = int(p._p.xpath(".//wp:extent/@cx")[0])
            cy = int(cx * h / w)
            for e in p._p.xpath(".//wp:extent"):
                e.set("cy", str(cy))
            for e in p._p.xpath(".//a:ext[@cx]"):
                e.set("cy", str(cy))
    d.save(str(TMP))

    # replace the image bytes inside the package
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TMP) as zin, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/media/image10.png":
                data = NEW_FIG.read_bytes()
            zout.writestr(item, data)
    print("replacements:", counts)
    print("bullets stripped:", stripped)
    print("saved", OUT)


if __name__ == "__main__":
    main()
