"""Generate the final DOCX report from actual experiment artifacts."""
from __future__ import annotations
import csv, json
from pathlib import Path
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
BLUE, DARK, NAVY, GRAY = (RGBColor(46,116,181), RGBColor(31,77,120),
                           RGBColor(32,55,72), RGBColor(90,90,90))


def font(run, size=11, bold=False, italic=False, color=None):
    run.font.name = "Calibri"; run.font.size = Pt(size)
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    run.bold, run.italic = bold, italic
    if color: run.font.color.rgb = color


def spacing(p, before=0, after=6, line=1.1):
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
    p.paragraph_format.line_spacing = line


def body(doc, text, lead=None):
    p=doc.add_paragraph(); spacing(p)
    if lead and text.startswith(lead):
        font(p.add_run(lead), bold=True); font(p.add_run(text[len(lead):]))
    else: font(p.add_run(text))
    return p


def heading(doc, text, level=1): return doc.add_paragraph(text, style=f"Heading {level}")


def shade(cell, fill="F2F4F7"):
    shd=OxmlElement("w:shd"); shd.set(qn("w:fill"),fill); cell._tc.get_or_add_tcPr().append(shd)


def cell_margins(cell):
    tcpr=cell._tc.get_or_add_tcPr(); mar=OxmlElement("w:tcMar")
    for side,val in (("top",80),("start",120),("bottom",80),("end",120)):
        node=OxmlElement(f"w:{side}"); node.set(qn("w:w"),str(val)); node.set(qn("w:type"),"dxa"); mar.append(node)
    tcpr.append(mar)


def table(doc, headers, rows, widths, size=9):
    assert round(sum(widths),3)==6.5
    t=doc.add_table(rows=1, cols=len(headers)); t.style="Table Grid"; t.autofit=False
    for c,v in zip(t.rows[0].cells,headers): c.text=str(v)
    for row in rows:
        for c,v in zip(t.add_row().cells,row): c.text=str(v)
    pr=t._tbl.tblPr
    w=pr.find(qn("w:tblW")); w.set(qn("w:w"),"9360"); w.set(qn("w:type"),"dxa")
    ind=OxmlElement("w:tblInd"); ind.set(qn("w:w"),"120"); ind.set(qn("w:type"),"dxa"); pr.append(ind)
    for col,width in zip(t._tbl.tblGrid.gridCol_lst,widths): col.set(qn("w:w"),str(round(width*1440)))
    for ri,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if ri==0: trpr.append(OxmlElement("w:tblHeader"))
        for c,width in zip(row.cells,widths):
            c.width=Inches(width); c.vertical_alignment=WD_ALIGN_VERTICAL.CENTER; cell_margins(c)
            tcw=c._tc.get_or_add_tcPr().find(qn("w:tcW")); tcw.set(qn("w:w"),str(round(width*1440))); tcw.set(qn("w:type"),"dxa")
            if ri==0: shade(c)
            for p in c.paragraphs:
                spacing(p,after=2,line=1)
                p.paragraph_format.keep_with_next = ri < len(t.rows)-1
                for r in p.runs: font(r,size,bold=ri==0)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
    return t


def figure(doc, rel, caption, width=6.5):
    path=ROOT/rel
    if not path.exists(): return
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(path),width=Inches(width))
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; spacing(p,after=8,line=1)
    font(p.add_run(caption),9,italic=True,color=GRAY)


def page_field(p):
    r=p.add_run(); begin=OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"),"begin")
    ins=OxmlElement("w:instrText"); ins.set(qn("xml:space"),"preserve"); ins.text=" PAGE "
    end=OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"),"end"); r._r.extend([begin,ins,end]); font(r,9,color=GRAY)


def styles(doc):
    s=doc.sections[0]; s.page_width,s.page_height=Inches(8.5),Inches(11)
    s.top_margin=s.bottom_margin=s.left_margin=s.right_margin=Inches(1); s.header_distance=s.footer_distance=Inches(.492)
    n=doc.styles["Normal"]; n.font.name="Calibri"; n.font.size=Pt(11); n.paragraph_format.space_after=Pt(6); n.paragraph_format.line_spacing=1.1
    for name,size,color,bef,aft in (("Heading 1",16,BLUE,16,8),("Heading 2",13,BLUE,12,6),("Heading 3",12,DARK,8,4)):
        x=doc.styles[name]; x.font.name="Calibri"; x.font.size=Pt(size); x.font.color.rgb=color; x.font.bold=True
        x.paragraph_format.space_before=Pt(bef); x.paragraph_format.space_after=Pt(aft); x.paragraph_format.keep_with_next=True


def read_csv(rel):
    with open(ROOT/rel,newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))


def cover(doc):
    for _ in range(4): doc.add_paragraph()
    items=[("DATASCI 281 | FOUNDATIONS OF COMPUTER VISION",11,True,BLUE,10),
           ("Classifying Cell Types in H&E Histopathology",28,True,NAVY,8),
           ("Handcrafted texture, color, spatial context, and pretrained deep representations on PhenoCell",14,False,GRAY,24),
           ("Final Project Report",13,True,DARK,8),
           ("Anthony Mendoza | Jeff Houser | Hubert Jaegy",11,False,None,4),
           ("August 2, 2026",11,False,GRAY,8),
           ("Code: https://github.com/anthonycarlos13/data281_final_project",9,False,GRAY,24)]
    for text,size,bold,color,after in items:
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; spacing(p,after=after); font(p.add_run(text),size,bold,color=color)
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; spacing(p,before=30,after=0)
    font(p.add_run("Reproducible code, validation-only model selection, per-category analysis, and measured accuracy-efficiency tradeoffs"),10,italic=True,color=GRAY)


def build_report():
    from src.dense_reporting import generate_dense_figures
    generate_dense_figures()
    for p in (ROOT/"results/model_summary.csv",ROOT/"results/deep_model_summary.csv",ROOT/"results/dataset_summary.json",ROOT/"results/dense_phenotyping/summary.csv",ROOT/"figures/model_comparison.png",ROOT/"figures/deep_models/deep_model_comparison.png",ROOT/"figures/dense_phenotyping/local_vs_published_macro_f1.png"):
        if not p.exists(): raise FileNotFoundError(f"Missing {p}; run the pipeline first")
    models=read_csv("results/model_summary.csv"); best=models[0]; deep=read_csv("results/deep_model_summary.csv"); deep_best=deep[0]
    ds=json.loads((ROOT/"results/dataset_summary.json").read_text()); ft=json.loads((ROOT/"results/feature_extraction_timing.json").read_text())
    rt=json.loads((ROOT/"results/resnet18_extraction_timing.json").read_text()); pt=json.loads((ROOT/"results/phikon_grid_extraction_timing.json").read_text()); full=read_csv("results/full_test_summary.csv"); dense=read_csv("results/dense_phenotyping/summary.csv")
    doc=Document(); styles(doc); cover(doc)
    sec=doc.add_section(WD_SECTION.NEW_PAGE); sec.page_width,sec.page_height=Inches(8.5),Inches(11)
    sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1); sec.header_distance=sec.footer_distance=Inches(.492)
    sec.header.is_linked_to_previous=False; sec.footer.is_linked_to_previous=False
    hp=sec.header.paragraphs[0]; font(hp.add_run("DATASCI 281 FINAL PROJECT | PHENOCELL"),9,True,color=GRAY)
    fp=sec.footer.paragraphs[0]; fp.alignment=WD_ALIGN_PARAGRAPH.RIGHT; page_field(fp)

    heading(doc,"Executive Summary")
    body(doc,"This project tests whether traditional computer-vision features and pathology-specific spatial representations can distinguish 14 biological cell types, plus Background, in H&E colorectal histology. The course-aligned track compares HOG; color, stain, and local-binary-pattern features; handcrafted spatial context; ResNet-18; and 1,024-dimensional Phikon-v2 tokens with logistic regression and a linear SVM. A second literature-reproduction track predicts dense 224 x 224 logits and evaluates complete annotated cell instances.")
    body(doc,f"The best executed model was {deep_best['display_name']}, reaching validation biological macro-F1 {float(deep_best['valid_macro_f1_biological']):.3f} and test biological macro-F1 {float(deep_best['test_macro_f1_biological']):.3f}. This improves on ResNet-18 logistic regression (0.166) and the strongest handcrafted representation (0.145). The validation/test splits contain only 3/5 NK patches, making rare-class estimates intrinsically unstable.")
    body(doc,"The instance-level reproduction trained on all 4,662 training tiles and 184,988 annotated training cells. Phikon SimpleSeg reached test macro-F1 0.234 and instance accuracy 0.376, close to the published 0.243 and 0.388. Phikon UNetR reached 0.238 and 0.389, but required a 30.5-million-parameter decoder and much longer training. Because Background and common cell types dominate, biological macro-F1 and per-class F1 are more meaningful than accuracy or weighted F1.")

    heading(doc,"1. Dataset and Classification Question")
    body(doc,"PhenoCell is the PathoCellBench colorectal H&E dataset derived from multiplexed-imaging annotations (dataset: https://huggingface.co/datasets/Kainmueller-Lab/PathoCell). The LMDB contains 6,867 tiles of 224 x 224 pixels. Dataset-provided sample groups define 4,662 training, 1,008 validation, and 1,197 test tiles. Outputs are Background and 14 biological cell types: B cells, macrophages/monocytes, adipocytes, dendritic cells, T cells, granulocytes, NK cells, nerves, plasma cells, smooth muscle, stroma, tumor cells, vasculature/lymphatics, and other cells.")
    body(doc,"Classification units. The course-comparison track converts each tile to a 14 x 14 grid of majority-labeled 16 x 16 patches after removing artificial padding. The reproduction track instead preserves the full semantic and instance masks, predicts dense logits, averages class probabilities inside each ground-truth cell mask, and assigns one prediction per annotated cell.","Classification units.")
    table(doc,["Split","Tiles","Valid patches"],[(s.title(),f"{ds['tile_counts'][s]:,}",f"{ds[f'{s}_patches']:,}") for s in ("train","valid","test")],[2,1.5,3],10)
    figure(doc,"figures/class_distribution_by_split.png","Figure 1. Patch counts by class and split. Background dominates, while dendritic and NK cells are exceptionally rare.")
    rows=[]
    for i in range(15):
        name=ds["labels"].get(str(i),ds["labels"].get(i)); rows.append((i,name,f"{ds['train_class_counts'][str(i)]['count']:,}",f"{ds['valid_class_counts'][str(i)]['count']:,}",f"{ds['test_class_counts'][str(i)]['count']:,}"))
    table(doc,["ID","Category","Train","Validation","Test"],rows,[.45,2.75,1.1,1.1,1.1],8.5)

    heading(doc,"2. Preprocessing")
    body(doc,"Images are converted to RGB floats in [0, 1]. Macenko stain normalization maps H&E values to a fixed reference so color statistics are comparable. Constant-valued borders are detected from images, and a patch is retained only when at least half its area overlaps content.")
    body(doc,"Spatial context averages each patch's valid eight neighbors. Padding patches never contribute to these means. Ground-truth instance masks are excluded from predictors, preventing leakage from cell boundaries.")
    figure(doc,"figures/feature_examples.png","Figure 2. Original images, stain normalization, semantic labels, HOG, LBP, and hematoxylin features on diverse and rare-cell examples.")
    figure(doc,"figures/padding_variation.png","Figure 3. Variable padding across training tiles motivates explicit removal.",6.2)

    heading(doc,"3. Feature Extraction")
    features=[("HOG","Simple","9","Local edge orientations."),("Color/H&E + LBP","Simple","22","Stain density, variation, and texture."),("All handcrafted","Combined","33","Color/stain, LBP, HOG, nucleus fraction and count."),("Handcrafted + context","Combined","66","Local features plus valid-neighbor means."),("ResNet-18","Complex","512","Frozen ImageNet representation of a contextual window."),("Phikon-v2","Advanced","1,024","Histology-pretrained contextual token per 16 x 16 patch.")]
    table(doc,["Representation","Role","Dim.","Rationale"],features,[1.3,.8,.45,3.95],8.5)
    body(doc,"The fair comparison uses identical deterministic stratified rows: up to 3,000 training and 750 validation/test observations per class, retaining every available example for rarer categories.")
    figure(doc,"figures/feature_variation_by_class.png","Figure 4. Representative handcrafted features show substantial within- and between-class overlap.")
    doc.add_page_break(); heading(doc,"3.1 PCA and t-SNE",2)
    body(doc,"PCA was fit to standardized training features. t-SNE was applied after reducing each representation to at most 50 principal components. Plots use 3,000 stratified training patches only. Overlapping colors indicate morphological ambiguity or structure that is not linearly separable.")
    figure(doc,"figures/feature_spaces/pca_tsne__hog.png","Figure 5. HOG space shows extensive overlap, anticipating weak classification.")
    figure(doc,"figures/feature_spaces/pca_tsne__handcrafted_context_66.png","Figure 6. Spatial context creates more organized local structure but persistent overlap.")
    figure(doc,"figures/feature_spaces/pca_tsne__resnet18.png","Figure 7. ResNet-18 embeddings show the clearest class-dependent neighborhoods.")
    figure(doc,"figures/feature_spaces/pca_tsne__phikon_v2.png","Figure 8. Phikon-v2 pathology tokens form stronger biologically relevant neighborhoods.")

    heading(doc,"4. Classification and Hyperparameter Search")
    body(doc,"Two course-aligned classifiers are applied to every representation: multinomial logistic regression and a linear SVM. The SVM uses hinge loss optimized by stochastic gradient descent so it remains practical for 1,024-dimensional features. Standardization is fit inside each pipeline.")
    body(doc,"Logistic regression searches C in {0.01, 0.1, 1, 10} and class weighting on/off. The SVM searches the same inverse-regularization settings through its SGD penalty. Configuration selection uses validation biological macro-F1; winners are refit on the complete comparison training subset. Test labels are never used for parameter selection.")
    body(doc,"Class imbalance. Balanced weights were selected only for the ResNet SVM among the twelve required feature/classifier pairs. The neural Phikon heads use class-balanced cross-entropy, but with three validation NK patches, inverse-frequency weighting can still amplify label noise.","Class imbalance.")

    heading(doc,"5. Results")
    figure(doc,"figures/model_comparison.png","Figure 9. Test biological macro-F1 for all required feature/classifier combinations.")
    result=[]
    for r in models: result.append((r["feature_display"],r["classifier"].replace("_"," "),f"{float(r['valid_macro_f1_biological']):.3f}",f"{float(r['test_macro_f1_biological']):.3f}",f"{float(r['test_accuracy']):.3f}",f"{float(r['train_seconds']):.2f}",f"{float(r['test_ms_per_patch']):.4f}"))
    table(doc,["Feature","Classifier","Val F1","Test F1","Acc.","Train s","ms/patch"],result,[2,1.05,.78,.78,.62,.62,.65],7.5)
    body(doc,"Among the two course classifiers, Phikon-v2 plus logistic regression ranked first at test biological macro-F1 0.241, compared with 0.166 for ResNet-18. Context improved the handcrafted logistic model from 0.120 to 0.145. HOG alone remained near 0.06, showing that edge orientation without stain and neighborhood information is insufficient.")
    figure(doc,"figures/classification/per_class_f1__phikon_v2__logistic_regression.png","Figure 10. Per-class test F1 for the best course-classifier model. B cells and tumor cells are strongest; NK cells remain unrecognized.",6.3)
    figure(doc,"figures/classification/confusion__phikon_v2__logistic_regression.png","Figure 11. Row-normalized confusion matrix for the best course-classifier model.",6.2)
    body(doc,"Category behavior. Phikon logistic regression achieved F1 0.545 for B cells, 0.514 for tumor cells, and 0.358 for granulocytes, but 0 for NK cells; dendritic-cell F1 was 0.034. Pathology pretraining improves common categories, while extremely rare immune types remain vulnerable to support and label noise.","Category behavior.")

    heading(doc,"5.1 Advanced Pathology Architectures",2)
    body(doc,"Phikon-v2 produces 196 contextual 1,024-dimensional tokens per tile, exactly matching the 14 x 14 target grid. Identical selected rows supervise four frozen-token heads: an independent MLP, a residual spatial CNN, a two-layer 2D transformer, and a multi-scale pyramid that fuses token-level, 3 x 3, 7 x 7, and whole-tile context.")
    figure(doc,"figures/deep_models/deep_model_comparison.png","Figure 12. Pathology-specific pretraining substantially improves on the ImageNet baseline; frozen spatial heads outperform partial fine-tuning.",6.3)
    doc.add_page_break()
    deep_result=[]
    for r in deep: deep_result.append((r["display_name"],r["training_regime"],f"{float(r['valid_macro_f1_biological']):.3f}",f"{float(r['test_macro_f1_biological']):.3f}",f"{float(r['test_accuracy']):.3f}",f"{float(r['train_seconds']):.1f}",f"{float(r['test_ms_per_patch']):.3f}"))
    table(doc,["Model","Regime","Val F1","Test F1","Acc.","Train s","ms/patch"],deep_result,[2.25,1.15,.62,.62,.55,.63,.68],7.1)
    figure(doc,"figures/deep_models/validation_curves.png","Figure 13. Validation-only early stopping selects the frozen-head epoch before test evaluation.",5.9)
    body(doc,"The frozen multi-scale pyramid ranked first with validation/test biological macro-F1 0.241/0.249. Its 337,807-parameter head trained in 62.1 seconds. The token MLP reached 0.238, the 2D transformer 0.236, and the spatial CNN 0.232. A larger head was therefore not automatically better.")
    doc.add_page_break()
    figure(doc,"figures/deep_models/best_per_class_f1.png","Figure 14. Per-class test F1 for the best model. B cells and tumor cells exceed 0.55, while NK cells remain unsupported.",6.1)
    figure(doc,"figures/deep_models/best_confusion_matrix.png","Figure 15. Row-normalized confusion matrix for the frozen Phikon multi-scale pyramid.",6.0)
    body(doc,"The multi-scale model raised tumor-cell F1 to 0.554, B-cell F1 to 0.573, granulocyte F1 to 0.387, plasma-cell F1 to 0.409, and nerve F1 to 0.123. Dendritic F1 remained 0.046 and NK F1 remained 0 because only 37/5 test examples support those categories.")

    heading(doc,"5.2 Literature-Aligned Instance Evaluation",2)
    body(doc,"The patch models above satisfy the course requirement, but they are not directly comparable with PathoCellBench. The reproduction track therefore implements the benchmark's dense formulation while preserving the course results as a separate experiment.")
    changes=[
        ("Instance evaluation","Full 224 x 224 semantic and instance masks; probabilities are averaged within each ground-truth cell."),
        ("Complete split","All 4,662 training tiles and 184,988 annotated training instances; no common-class cap."),
        ("SimpleSeg","Frozen final Phikon token grid, 1 x 1 class projection, and bilinear upsampling."),
        ("UNetR","Final four frozen Phikon layers plus a high-resolution decoder and RGB skip path."),
        ("Imbalance recipe","Class-aware uniform tile sampling, EMA inverse-frequency loss, Background exclusion, and 0.05 label smoothing."),
        ("Stronger encoder","Virchow2 support was implemented and initialization attempted, but HTTP 403 blocked weight loading before a memory test.")
    ]
    table(doc,["Reproduction change","Implementation"],changes,[1.35,5.15],8.2)
    dense_result=[]
    total_minutes={"phikon_v2__simple_seg":33.2,"phikon_v2__unetr":51.9}
    for r in dense:
        dense_result.append((r["display_name"],f"{int(float(r['trainable_parameters'])):,}",f"{float(r['valid_macro_f1_biological']):.3f}",f"{float(r['test_macro_f1_biological']):.3f}",f"{float(r['test_accuracy_micro']):.3f}",f"{total_minutes[r['architecture']]:.1f}",f"{float(r['test_inference_seconds']):.1f}"))
    table(doc,["Dense model","Trainable","Val F1","Test F1","Inst. acc.","Train min","Test s"],dense_result,[1.65,1.0,.68,.68,.72,.82,.95],7.8)
    body(doc,"SimpleSeg required 15,375 trainable parameters and reached test macro-F1 0.234, within 0.009 of the published 0.243. UNetR used 30,458,511 trainable parameters and reached 0.238: a 0.004 gain at substantially greater cost. Its instance accuracy of 0.389 was close to the published SimpleSeg accuracy of 0.388, but below the published Phikon UNetR macro-F1 of 0.280.")
    figure(doc,"figures/dense_phenotyping/local_vs_published_macro_f1.png","Figure 16. Local instance-level results approach the official Phikon SimpleSeg baseline; stronger published encoders remain the clearest next opportunity.",6.3)
    figure(doc,"figures/dense_phenotyping/dense_validation_curves.png","Figure 17. Validation-only checkpoint selection chose SimpleSeg epoch 6 and UNetR epoch 5.",5.8)
    figure(doc,"figures/dense_phenotyping/dense_per_class_f1.png","Figure 18. Per-class instance F1 and test support. Both dense models score zero for dendritic and NK cells.",6.3)
    body(doc,"Per-class interpretation. UNetR improved tumor (0.624), macrophage/monocyte (0.398), plasma-cell (0.331), and adipocyte (0.102) F1. SimpleSeg was better for T cells (0.367), granulocytes (0.333), nerves (0.151), stroma (0.032), and other cells (0.015). Dendritic (84 test cells) and NK (23 test cells) F1 remained zero for both, so weighting and sampling alone did not solve the rare-class problem.","Per-class interpretation.")

    heading(doc,"6. Generalizability")
    body(doc,"Tiles are grouped by sample before training, reducing leakage from adjacent regions. The best frozen Phikon validation/test macro-F1 values (0.241/0.249) are close, while both last-block fine-tunes scored lower on validation and test. This supports frozen transfer as the more generalizable choice for the available labels.")
    body(doc,"Selected handcrafted models were also evaluated on all 200,407 test patches. The context-logistic model reached accuracy 0.539 and weighted F1 0.625 but biological macro-F1 only 0.080. This gap confirms that accuracy is dominated by Background and common categories.")
    doc.add_page_break()
    table(doc,["Full-test feature","Accuracy","Bio. macro-F1","Weighted F1"],[(r["representation"],f"{float(r['accuracy']):.3f}",f"{float(r['macro_f1_biological']):.3f}",f"{float(r['weighted_f1']):.3f}") for r in full],[2.7,1,1.5,1.3],9)
    body(doc,"Rare-class support is the main uncertainty. Repeated grouped cross-validation, sample-level bootstrap intervals, more rare-cell examples, and evaluation on the supplied medical domain-shift splits would strengthen generalization claims.")
    body(doc,"The dense reproduction provides the stronger external-validity check: it uses every official training tile and evaluates 42,876 test cells. Local SimpleSeg validation/test macro-F1 values of 0.232/0.234 are close, and its test score is within 0.009 of the published result. UNetR validation/test macro-F1 values of 0.239/0.238 are likewise stable, although both local models remain below the paper's fully trained UNetR.")

    heading(doc,"7. Efficiency Versus Accuracy")
    handcrafted=sum(ft.values()); resnet=sum(v for k,v in rt.items() if k.endswith("_seconds")); phikon=sum(v for k,v in pt.items() if k.endswith("_seconds"))
    body(doc,f"Handcrafted extraction over 1,149,139 patches required {handcrafted:.1f} seconds. ResNet extraction for 53,129 capped patches required {resnet:.1f} seconds on CPU. Phikon-v2 encoded full grids for 6,497 participating tiles in {phikon:.1f} seconds on GPU. Hardware differs, so these extraction times characterize deployment cost rather than a controlled speed ranking.")
    body(doc,"Course-track accuracy solution. The frozen Phikon multi-scale pyramid achieved the best patch biological macro-F1 (0.249). Its head trained in 62.1 seconds and inferred 8,660 test patches in 0.946 seconds after token extraction. Partial fine-tuning cost about 254 seconds and was less accurate.","Course-track accuracy solution.")
    body(doc,"Instance-level solution. Phikon SimpleSeg accumulated about 33.2 minutes across staged convergence runs and required 20.9 seconds for the 1,197-tile test split; UNetR required 51.9 training minutes and 30.2 test seconds. The 0.004 macro-F1 gain does not justify UNetR's approximately 1,982-fold increase in trainable decoder parameters on this hardware.","Instance-level solution.")
    body(doc,"Efficiency-optimized solution. Nine-dimensional HOG plus logistic regression trained in 0.30 seconds and inferred the test subset in 0.0013 seconds, but macro-F1 was only 0.058. Color/H&E plus LBP is a better middle ground at 0.109; spatial context is the strongest non-deep compromise at 0.145.","Efficiency-optimized solution.")

    heading(doc,"8. Advanced Deep-Model Findings")
    body(doc,"Phikon-v2 is a pathology-specific ViT-L/16 foundation model pretrained on 460 million histology tiles. Its 16-pixel patching yields 196 contextual tokens per tile, exactly matching the 14 x 14 grid and supporting dense upsampling. PatchTST was not used because it is designed for temporal forecasting; SimpleSeg, UNetR, DPT, and other 2D dense decoders preserve image-grid locality and match the literature.")
    body(doc,"The course neural variants used class-balanced cross-entropy and validation early stopping; unfreezing the final Phikon block did not improve patch macro-F1. The dense reproduction instead used the official EMA inverse-frequency loss, class-aware tile sampler, Background exclusion, label smoothing, geometric augmentation, elastic deformation, and HED color perturbation. A stronger pathology encoder is the highest-value next experiment: published SimpleSeg macro-F1 is 0.303 for UNI2 and 0.286 for Virchow2, compared with 0.243 for Phikon. Virchow2 code is present, but its gated weights require approved Hugging Face access.")

    heading(doc,"9. Limitations")
    lim=[("Patch labels","The course track uses majority labels; the dense track resolves this with per-instance pooling."),("Rare classes","NK and dendritic F1 remain zero even with class-aware sampling and weighted loss."),("Training budget","Local dense runs are much shorter than the benchmark's 20,000 optimizer steps."),("Domain","Phikon is H&E-pretrained, but external organs, scanners, and stains remain untested."),("Label quality","Automated segmentation and registration introduce noise."),("Encoder access","Virchow2 is gated and UNI2/Virchow2 weights were unavailable in this environment."),("Compute fairness","Phikon ran on GPU and ResNet on CPU; extraction times are not hardware-controlled.")]
    table(doc,["Limitation","Consequence"],lim,[1.35,5.15],9)

    heading(doc,"10. Team Contributions")
    contrib=[("Anthony Mendoza","Data ingestion, normalization/padding, patch/context features, baseline/deep modeling, integrated experiments, reproducibility, and report assembly."),("Jeff Houser","EDA; HOG and edge features; representative images and feature illustrations."),("Hubert Jaegy","Multiclass HGB ROC analysis and diagnostic visualization.")]
    table(doc,["Team member","Primary contributions"],contrib,[1.6,4.9],9)
    body(doc,"Assignments reflect repository history and notebook authorship. Team members should verify the wording and complete the confidential peer survey.")

    heading(doc,"11. Conclusion")
    body(doc,"The project completes the progression from handcrafted features through ImageNet transfer, pathology-specific spatial modeling, and a faithful instance-level benchmark reproduction. The course-track frozen Phikon multi-scale pyramid reached patch macro-F1 0.249. On 42,876 test cells, dense Phikon SimpleSeg reached macro-F1 0.234 and UNetR 0.238, showing that a 30.5-million-parameter decoder adds little over a 15,375-parameter linear projection on this hardware. The highest-value next step is a stronger accessible pathology encoder, followed by rare-class-focused data and label review; weighting alone did not recover dendritic or NK cells.")

    heading(doc,"References")
    refs=["Luscher, J., et al. (2025). PathoCellBench: A Comprehensive Benchmark for Cell Phenotyping. MICCAI 2025, 411-420.","Kainmueller-Lab. Pathology Foundation Model Benchmark: https://github.com/Kainmueller-Lab/Pathology-Foundation-Model-Benchmark.","Kurata, Y., et al. (2025). Multiple instance learning using pathology foundation models effectively predicts kidney disease diagnosis and clinical classification. Scientific Reports, 15, 35298.","He, K., et al. (2016). Deep Residual Learning for Image Recognition. CVPR.","Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. CVPR.","Ojala, T., et al. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. IEEE TPAMI, 24(7), 971-987.","Macenko, M., et al. (2009). A method for normalizing histology slides for quantitative analysis. IEEE ISBI.","Filiot, A., Jacob, P., Mac Kain, A., & Saillard, C. (2024). Phikon-v2, a large and public feature extractor for biomarker prediction. arXiv:2409.09173."]
    for ref in refs:
        p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.25); p.paragraph_format.first_line_indent=Inches(-.25); spacing(p,after=5,line=1); font(p.add_run(ref),9.5)

    heading(doc,"Appendix A. Rubric Alignment")
    rub=[("Proposal","Dataset link, examples, resolution, categories, counts, question, and feature rationale."),("Feature Extraction","Two simple features, ResNet and Phikon complex features, illustrations, variation, PCA, t-SNE, interpretation."),("Classification","Two course classifiers per representation plus spatial heads, dense SimpleSeg and UNetR, per-class plots, confusion matrices, and instance-level metrics."),("Generalizability","Grouped splits, validation-only search, fixed seed, final test evaluation, full-test sensitivity."),("Efficiency vs Accuracy","Measured handcrafted, ResNet, Phikon, head-training, fine-tuning, and inference costs with explicit solutions."),("Explanation","Commented modules, CLI, tests, readable figures, and limitations."),("Group Contribution","Named contribution table and peer-survey reminder.")]
    table(doc,["Rubric area","Evidence"],rub,[1.55,4.95],8.5)

    OUT.mkdir(exist_ok=True); path=OUT/"final_project_report.docx"; doc.save(path); return str(path)

if __name__=="__main__": print(build_report())
