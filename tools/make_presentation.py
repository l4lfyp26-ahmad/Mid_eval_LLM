"""Builds llm_loader_presentation.pptx.

Usage: python tools/make_presentation.py OUTPUT.pptx   (needs python-pptx)
"""
import sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.oxml.ns import qn

OUT = sys.argv[1] if len(sys.argv) > 1 else "llm_loader_presentation.pptx"

INK = RGBColor(0x1B, 0x1F, 0x2A)
SLATE = RGBColor(0x2B, 0x3A, 0x4A)
AMBER = RGBColor(0xF2, 0xA5, 0x41)
TEAL = RGBColor(0x2F, 0x8F, 0x89)
MUTED = RGBColor(0x5F, 0x6B, 0x78)
GREY = RGBColor(0xA9, 0xB4, 0xBE)
TINT = RGBColor(0xEE, 0xF2, 0xF5)
LINE = RGBColor(0xC9, 0xD2, 0xDA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ICE = RGBColor(0xCA, 0xDC, 0xEA)
HEAD, BODY, MONO = "Cambria", "Calibri", "Courier New"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
count = [0]


def text(slide, x, y, w, h, content, size=16, color=INK, bold=False, font=BODY,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, spacing=6):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = content if isinstance(content, list) else [content]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        runs = line if isinstance(line, list) else [(line, {})]
        for chunk, opt in runs:
            r = p.add_run()
            r.text = chunk
            f = r.font
            f.name = opt.get("font", font)
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold)
            f.italic = opt.get("italic", italic)
            f.color.rgb = opt.get("color", color)
    return box


def shape(slide, kind, x, y, w, h, fill, line=None, radius=None):
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if radius is not None and kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def badge(slide, x, y, label, fill=AMBER, color=INK, d=0.6, size=16):
    c = shape(slide, MSO_SHAPE.OVAL, x, y, d, d, fill)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(size), True, color
    return c


def arrow(slide, x1, y1, x2, y2, color=MUTED):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = color
    ln.line.width = Pt(2)
    el = ln.line._get_or_add_ln()
    el.append(el.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return ln


def hline(slide, x1, x2, y, color=LINE, width=3):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    ln.line.color.rgb, ln.line.width = color, Pt(width)


def bullets(box, indent=0.3):
    for p in box.text_frame.paragraphs:
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(indent))))
        pPr.set("indent", str(-Emu(Inches(indent))))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))


def new_slide(title=None, dark=False, notes=""):
    s = prs.slides.add_slide(BLANK)
    count[0] += 1
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = INK if dark else WHITE
    if title:
        text(s, 0.6, 0.45, 12.1, 0.9, title, size=36, bold=True, font=HEAD,
             color=WHITE if dark else INK, anchor=MSO_ANCHOR.MIDDLE)
    if not dark:
        text(s, 0.6, 7.0, 6, 0.3, "llm_loader  ·  CPU inference engine", size=10, color=MUTED)
        text(s, 11.73, 7.0, 1.0, 0.3, str(count[0]), size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def chip_grid(slide, x, y, cols, rows, cell, gap, lit):
    for r in range(rows):
        for c in range(cols):
            shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x + c * (cell + gap), y + r * (cell + gap),
                  cell, cell, AMBER if (r, c) in lit else SLATE, radius=0.18)


def style_chart(ch, title):
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    f = ch.chart_title.text_frame.paragraphs[0].runs[0].font
    f.size, f.bold, f.name, f.color.rgb = Pt(14), True, BODY, INK
    ca, va = ch.category_axis, ch.value_axis
    for ax in (ca, va):
        ax.tick_labels.font.size, ax.tick_labels.font.name, ax.tick_labels.font.color.rgb = Pt(12), BODY, MUTED
    va.major_gridlines.format.line.color.rgb = LINE
    ca.format.line.color.rgb = LINE
    va.format.line.fill.background()


def labels(plot, fmt, pos=None, color=INK):
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.font.size, dl.font.name, dl.font.color.rgb = Pt(12), BODY, color
    dl.number_format, dl.number_format_is_linked = fmt, False
    if pos is not None:
        dl.position = pos


def stat_column(slide, x, items, top=1.85, step=1.55, w=3.8):
    for i, (big, body) in enumerate(items):
        y = top + i * step
        text(slide, x, y, w, 0.6, big, size=26, bold=True, font=HEAD, color=TEAL)
        text(slide, x, y + 0.6, w, 0.85, body, size=14, color=SLATE)


# 1. Title ------------------------------------------------------------------
s = new_slide(dark=True, notes=(
    "Introduce the project: an inference engine that runs large language models on an ordinary CPU. "
    "It is written in C, needs no GPU, and can split a model across several machines."))
text(s, 0.8, 2.0, 7.2, 1.2, "llm_loader", size=60, bold=True, font=HEAD, color=WHITE)
text(s, 0.8, 3.25, 7.0, 1.2, "Running large language models on everyday CPUs", size=26, color=ICE)
text(s, 0.8, 5.6, 7.0, 0.4, "Final Year Project  ·  December 2026", size=16, color=AMBER)
chip_grid(s, 8.7, 1.55, 6, 6, 0.55, 0.18, {(0, 4), (1, 1), (2, 3), (2, 4), (3, 0), (4, 2), (5, 5), (3, 3)})

# 2. Problem ----------------------------------------------------------------
s = new_slide("Big models usually need big GPUs", notes=(
    "Most LLM tools assume a GPU. Many machines only have CPUs. The goal was an engine that runs well on any of them, "
    "is easy to extend to new models, and can combine several machines when one is not enough."))
cards = [
    ("1", "The problem", "Language models are large and slow. Most tools expect an expensive GPU that many computers don't have."),
    ("2", "The goal", "Run real models on an ordinary CPU, at good speed, with results that match the original model."),
    ("3", "The approach", "A C engine with swappable parts, CPU-specific tuning, compact quantized weights and multi-machine support."),
]
for i, (n, head, body) in enumerate(cards):
    x = 0.6 + i * 4.1
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.9, 3.8, 3.5, TINT, radius=0.06)
    badge(s, x + 0.4, 2.3, n)
    text(s, x + 0.4, 3.2, 3.0, 0.5, head, size=22, bold=True, font=HEAD)
    text(s, x + 0.4, 3.85, 3.0, 1.5, body, size=16, color=SLATE)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.6, 5.75, 12.1, 0.8, INK, radius=0.2)
text(s, 0.9, 5.75, 11.5, 0.8, [[("Tested on: ", {"bold": True, "color": AMBER}),
     ("two ordinary laptops joined by a network switch. No GPU anywhere.", {"color": WHITE})]],
     size=16, anchor=MSO_ANCHOR.MIDDLE)

# 3. What it does -----------------------------------------------------------
s = new_slide("What llm_loader can do", notes=(
    "Walk through the five capabilities. On the right is a real command and its output on the laptop CPU."))
rows = [
    ("Runs GGUF files", "Llama, Mistral and Qwen2, with quantized weights kept small"),
    ("Runs Hugging Face models", "GPT-2, Llama, Mistral and Qwen2 after a one-time conversion"),
    ("Tunes itself to the CPU", "Picks the fastest code and thread counts at start-up"),
    ("Loads quickly", "Memory-maps the model file instead of copying it"),
    ("Uses several machines", "Splits one model's layers across worker computers"),
]
for i, (head, body) in enumerate(rows):
    y = 1.75 + i * 0.98
    badge(s, 0.6, y + 0.05, str(i + 1), fill=TEAL, color=WHITE, d=0.55, size=15)
    text(s, 1.4, y, 5.6, 0.4, head, size=18, bold=True)
    text(s, 1.4, y + 0.4, 5.6, 0.4, body, size=14, color=MUTED)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 7.4, 1.75, 5.35, 4.75, INK, radius=0.05)
text(s, 7.75, 2.05, 4.8, 4.2, [
    [("$ make", {"color": AMBER})],
    [("$ build/llm_loader \\", {"color": AMBER})],
    [("    --model SmolLM2-135M.Q4_K_M.gguf \\", {"color": ICE})],
    [("    --tokenizer smollm2/ \\", {"color": ICE})],
    [("    --prompt 'The capital of France is'", {"color": ICE})],
    [("", {})],
    [("loaded BLIS (avx2)", {"color": MUTED})],
    [("assistant> the capital of France.", {"color": WHITE})],
    [("", {})],
    [("$ build/llm_loader --hardware", {"color": AMBER})],
    [("effective: 8 logical / 4 physical", {"color": WHITE})],
    [("avx2=1 fma=1 avx512f=0; GEMM=BLIS", {"color": WHITE})],
], size=14, font=MONO, spacing=4)

# 4. Architecture -----------------------------------------------------------
s = new_slide("Four swappable parts, one generation loop", notes=(
    "Each kind of part has a registry. When a model is opened, each registry picks the part that fits, using the file's "
    "own settings, never the model's name. The shared generation loop only talks to these interfaces. Plugins can add parts at run time."))
parts = [("Format loader", "GGUF, engine .bin"), ("Model adapter", "Llama, Qwen2, GPT-2"),
         ("Tokenizer", "BPE, SentencePiece"), ("Math backend", "C, AVX2, BLIS")]
for i, (head, ex) in enumerate(parts):
    x = 0.6 + i * 3.1
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.8, 2.8, 1.5, TINT, line=LINE, radius=0.1)
    text(s, x + 0.2, 1.98, 2.4, 0.45, head, size=18, bold=True, align=PP_ALIGN.CENTER)
    text(s, x + 0.2, 2.5, 2.4, 0.6, ex, size=14, color=MUTED, align=PP_ALIGN.CENTER)
    arrow(s, x + 1.4, 3.3, x + 1.4, 4.0)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.6, 4.05, 12.1, 1.0, INK, radius=0.15)
text(s, 0.6, 4.05, 12.1, 1.0, "Shared generation loop:  tokenize  →  run model  →  choose token  →  print",
     size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 5.45, 12.1, 0.9, [[("Parts are chosen from the file's own settings, never by model name. ", {"bold": True}),
     ("Plugins (.so files) can add new parts without rebuilding the engine.", {})]], size=16, color=SLATE)

# 5. One prompt -------------------------------------------------------------
s = new_slide("One prompt, start to finish", notes=(
    "Prefill processes the whole prompt at once and fills the KV cache. Decode then produces one token at a time, "
    "using the cache so each step only works on the newest token."))
steps = [("Read options", "Parse the command line; convert a Hugging Face model if needed"),
         ("Open the model", "Map the file, check every tensor, choose the parts"),
         ("Tune the CPU", "Measure a few options and keep the fastest (cached)"),
         ("Prefill", "Run the whole prompt at once and fill the KV cache"),
         ("Decode", "One token at a time, reusing the cache"),
         ("Stop", "End token, stop text or token limit; free the buffers")]
seg = 12.1 / len(steps)
hline(s, 0.6 + seg / 2, 0.6 + seg * (len(steps) - 0.5), 2.6)
for i, (head, body) in enumerate(steps):
    cx = 0.6 + seg * (i + 0.5)
    hot = i in (3, 4)
    badge(s, cx - 0.4, 2.2, str(i + 1), fill=AMBER if hot else TEAL, color=INK if hot else WHITE, d=0.8, size=20)
    text(s, cx - 0.95, 3.25, 1.9, 0.45, head, size=18, bold=True, align=PP_ALIGN.CENTER)
    text(s, cx - 0.95, 3.8, 1.9, 1.6, body, size=14, color=MUTED, align=PP_ALIGN.CENTER)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.6, 5.55, 12.1, 0.95, TINT, radius=0.15)
text(s, 0.9, 5.55, 11.5, 0.95, [[("KV cache: ", {"bold": True}),
     ("the saved attention data for every earlier token, so each new token needs only a little work.", {})]],
     size=16, anchor=MSO_ANCHOR.MIDDLE)

# 6. Hardware ---------------------------------------------------------------
s = new_slide("The hardware it runs on", notes=(
    "Everything was built and measured on ordinary laptops. Laptop A is the main development machine and the coordinator. "
    "Laptop B is the worker for the distributed test; its worker process reported 8 physical cores and 11.8 GiB of free memory. "
    "The two are joined by a switch; the link negotiated 100 Mb/s with a 0.85 ms ping."))
machines = [
    ("A", "Laptop A  ·  coordinator", TEAL, WHITE, [
        "Intel Core i5-8250U, 4 cores / 8 threads, up to 3.4 GHz",
        "AVX2, FMA and F16C (no AVX-512)",
        "Cache: 32 KB L1 + 256 KB L2 per core, 6 MB L3",
        "32 GB RAM, Linux, GCC 14.3 (-O3)",
        "Bundled BLIS 3.0 library (OpenMP)"]),
    ("B", "Laptop B  ·  worker", AMBER, INK, [
        "8 physical cores (reported by the worker)",
        "11.8 GiB free memory",
        "Same source code and build",
        "Runs llm_worker, no tokenizer or Python needed"]),
]
for i, (tag, head, col, fg, items) in enumerate(machines):
    x = 0.6 + i * 4.35
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.75, 4.05, 4.0, TINT, radius=0.05)
    badge(s, x + 0.3, 2.0, tag, fill=col, color=fg, d=0.6, size=18)
    text(s, x + 1.05, 2.0, 2.9, 0.6, head, size=18, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    bullets(text(s, x + 0.35, 2.9, 3.5, 3.5, items, size=14, color=SLATE, spacing=9))
x = 9.3
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.75, 3.45, 4.0, INK, radius=0.05)
text(s, x + 0.3, 2.0, 2.9, 0.6, "Network", size=18, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
for j, (big, small) in enumerate([("100 Mb/s", "Ethernet link through a switch"), ("0.85 ms", "ping between the laptops"),
                                  ("TCP", "LLMD protocol, optional password")]):
    y = 2.7 + j * 1.0
    text(s, x + 0.3, y, 2.9, 0.55, big, size=26, bold=True, font=HEAD, color=AMBER)
    text(s, x + 0.3, y + 0.55, 2.9, 0.5, small, size=13, color=ICE)

text(s, 0.6, 6.05, 12.1, 0.5, "The worker reports Laptop B's core count and free memory, not its CPU model. "
     "The 100 Mb/s link speed was read from the network card (ethtool).", size=12, color=MUTED, italic=True)

# 7. Quantization -----------------------------------------------------------
s = new_slide("Quantized weights stay small, and run faster", notes=(
    "GGUF files store weights in 4 to 8 bits per value. Instead of unpacking them to 32-bit floats, the engine keeps them "
    "packed and unpacks tiny blocks inside the math. TinyLlama-1.1B Q4_K_M against the old unpack-to-FP32 path."))
for i, (big, label, sub) in enumerate([("7.3×", "less memory", "4,856 MB → 669 MB"),
                                       ("5.3×", "faster generation", "2.2 → 11.7 tokens/s"),
                                       ("44×", "faster loading", "9.3 s → 0.2 s")]):
    x = 0.6 + i * 4.1
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.8, 3.8, 3.0, TINT, radius=0.06)
    text(s, x, 2.0, 3.8, 1.3, big, size=66, bold=True, font=HEAD, color=TEAL, align=PP_ALIGN.CENTER)
    text(s, x, 3.35, 3.8, 0.5, label, size=20, bold=True, align=PP_ALIGN.CENTER)
    text(s, x, 3.9, 3.8, 0.5, sub, size=14, color=MUTED, align=PP_ALIGN.CENTER)
text(s, 0.6, 5.15, 12.1, 0.5, "TinyLlama-1.1B Q4_K_M, compared with unpacking the weights to FP32",
     size=12, color=MUTED, italic=True)
text(s, 0.6, 5.65, 12.1, 0.8, [[("Supported: ", {"bold": True}),
     ("F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K.  Math stays in FP32, so results match the original model.", {})]],
     size=16, color=SLATE)

# 8. Optimisations table ----------------------------------------------------
s = new_slide("Optimisations and what each one bought", notes=(
    "Every optimisation was measured on Laptop A, before and after, with interleaved runs. "
    "The thread-pool row is about avoiding a problem: when idle OpenMP and pool threads spin, multi-threaded matrix "
    "multiplies were measured 50 to 150 times slower. INT8 activations are studied but not built yet."))
table_rows = [
    ("Optimisation", "Measured effect", "Code"),
    ("Packed quantized weights", "Peak memory 4,856 → 669 MB; generation 2.2 → 11.7 tok/s (TinyLlama)", "kernel/quant.c"),
    ("Memory-mapped loading", "Load 190 → 69 ms; memory right after load 415 → 47 MiB (Qwen2)", "tensor.c, gguf_loader.c"),
    ("Chunked attention (online softmax)", "At 2,241 tokens of context: generation 1.3–1.9×, prompt 1.35–1.6× faster", "kernel/attention.c"),
    ("Precomputed RoPE table", "Position rotation for 512 tokens 10–11× faster", "kernel/rope.c"),
    ("Thread pool that sleeps", "Avoids the 50–150× slowdown measured when idle threads spin", "kernel/quant.c, backend.c"),
    ("Auto-tuning per machine", "Uses more threads only if ≥ 15–25% faster; cached per CPU and power state", "kernel/autotune.c"),
    ("Batched Q/K/V and gate/up", "One thread hand-off instead of five per layer", "kernel/linear.c"),
]
widths = [3.3, 6.4, 2.4]
tbl = s.shapes.add_table(len(table_rows), 3, Inches(0.6), Inches(1.6), Inches(sum(widths)), Inches(5.1)).table
for j, w in enumerate(widths):
    tbl.columns[j].width = Inches(w)
for i, row in enumerate(table_rows):
    tbl.rows[i].height = Inches(0.6 if i else 0.5)
    for j, val in enumerate(row):
        c = tbl.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = INK if i == 0 else (TINT if i % 2 else WHITE)
        c.margin_left = c.margin_right = Inches(0.12)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = c.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = val
        f = r.font
        f.name = MONO if (j == 2 and i) else BODY
        f.size = Pt(12 if (j == 2 and i) else 14)
        f.bold = i == 0 or j == 0
        f.color.rgb = WHITE if i == 0 else (MUTED if j == 2 else INK)
tblPr = tbl._tbl.tblPr
for attr in ("bandRow", "firstRow"):
    tblPr.set(attr, "0")

# 9. Speed tricks -----------------------------------------------------------
s = new_slide("How the engine gets speed out of a CPU", notes=(
    "Six ideas behind the numbers on the previous slide, in plain words."))
tricks = [("Run-time CPU checks", "One program for every x86-64 CPU; AVX2 and BLIS only when supported"),
          ("Packed quantized math", "32-value blocks unpacked in registers; no full-size copy"),
          ("Batched projections", "Q, K and V (and gate and up) run as one job"),
          ("A thread pool that sleeps", "Idle threads never spin and steal CPU time"),
          ("Auto-tuning", "Thread counts per matrix size measured and cached per machine"),
          ("Chunked attention", "No full score table; up to 1.9× faster on long contexts")]
for i, (head, body) in enumerate(tricks):
    x, y = 0.6 + (i % 3) * 4.1, 1.8 + (i // 3) * 2.45
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, 3.8, 2.15, TINT, radius=0.08)
    badge(s, x + 0.3, y + 0.3, str(i + 1), fill=TEAL, color=WHITE, d=0.5, size=14)
    text(s, x + 1.0, y + 0.3, 2.6, 0.5, head, size=17, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.3, y + 1.0, 3.25, 1.05, body, size=14, color=SLATE)

# 10. llama.cpp -------------------------------------------------------------
s = new_slide("How it compares with llama.cpp", notes=(
    "Same laptop (Laptop A), same GGUF files, 121 to 146 token prompt, 64 generated tokens, llama.cpp on its best thread count. "
    "llama.cpp generates 1.1 to 1.7x faster, mainly because it converts activations to 8-bit integers. "
    "llm_loader keeps FP32 so results match the original model. On reading prompts llm_loader is faster on Qwen2 Q4_K_M."))
cd = CategoryChartData()
cd.categories = ["SmolLM2-135M Q4_K_M", "Qwen2-0.5B Q4_K_M", "Qwen2-0.5B Q8_0", "TinyLlama-1.1B Q4_K_M"]
cd.add_series("llm_loader", (49.7, 17.0, 15.5, 8.5))
cd.add_series("llama.cpp", (80.9, 23.2, 17.5, 14.5))
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.6), Inches(7.6), Inches(5.0), cd).chart
style_chart(ch, "Generation speed (tokens per second, higher is better)")
ch.has_legend = True
ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
ch.legend.font.size, ch.legend.font.name = Pt(12), BODY
for ser, col in zip(ch.series, (TEAL, AMBER)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
ch.plots[0].gap_width = 60
labels(ch.plots[0], "0.0", XL_LABEL_POSITION.OUTSIDE_END)
stat_column(s, 8.7, [("1.1–1.7×", "llama.cpp's lead when generating text"),
                     ("224 vs 182", "tokens/s reading a Qwen2 prompt: llm_loader is faster"),
                     ("FP32 math", "llm_loader trades some speed for results that match the original model")],
            top=1.8, step=1.6, w=4.0)

# 11. Distributed: real test ------------------------------------------------
s = new_slide("Tested on two real laptops", notes=(
    "Real test on 2026-12-05: Qwen2-0.5B Q4_K_M, the same 11-token prompt, 96 generated tokens, greedy decoding, two runs each "
    "(the runs agreed within 1%). In every setup the text was exactly the same as on one laptop. Times are the whole command, "
    "including loading. Splitting was slower here, and the next slide shows why: the network."))
for i, (head, body, fill, fg, sub) in enumerate([
        ("Laptop A", "coordinator\nlayers 0–11 + embedding", INK, WHITE, ICE),
        ("Laptop B", "llm_worker\nlayers 12–23 + output head", TINT, INK, MUTED)]):
    x = 0.6 + i * 3.4
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.8, 2.6, 1.7, fill, line=None if fill == INK else LINE, radius=0.1)
    text(s, x + 0.15, 1.98, 2.3, 0.45, head, size=18, bold=True, color=fg, align=PP_ALIGN.CENTER)
    text(s, x + 0.15, 2.5, 2.3, 0.9, body.split("\n"), size=13, color=sub, align=PP_ALIGN.CENTER, spacing=2)
arrow(s, 3.25, 2.65, 3.95, 2.65)
text(s, 3.05, 2.85, 1.1, 0.4, "switch", size=12, color=MUTED, align=PP_ALIGN.CENTER)
cd = CategoryChartData()
cd.categories = ["Split 12 / 12 layers", "Split 6 / 18 layers", "All layers on Laptop B", "Laptop A alone"]
cd.add_series("seconds", (9.14, 8.35, 7.58, 6.85))
ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(3.75), Inches(6.4), Inches(2.95), cd).chart
style_chart(ch, "Time for a 96-token answer (seconds, lower is better)")
ch.has_legend = False
ser = ch.series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = AMBER
pt = ser.points[3]
pt.format.fill.solid()
pt.format.fill.fore_color.rgb = TEAL
ch.plots[0].gap_width = 45
labels(ch.plots[0], "0.0 \"s\"", XL_LABEL_POSITION.OUTSIDE_END)
stat_column(s, 7.6, [("Same text", "in every setup, word for word, as on one laptop"),
                     ("306 + 440 MiB", "planned memory per laptop: each holds only its own layers"),
                     ("Slower here", "the 100 Mb/s link adds about 50 ms to every token")],
            top=1.8, step=1.6, w=5.1)

# 12. Where the time goes ---------------------------------------------------
s = new_slide("Where the time goes in each token", notes=(
    "Per-step times reported by the coordinator, minus the estimated network time. Each token, the last stage sends back the "
    "full score list: 151,936 numbers, about 594 KiB. At 100 Mb/s that takes about 51 ms, more than half of every step. "
    "Laptop B computes about twice as fast per layer as Laptop A. If the last worker chose the token itself and sent back "
    "4 bytes, the 12/12 split would take about 44 ms per token, faster than Laptop A alone (67 to 84 ms). A gigabit switch "
    "would cut the network part to about 5 ms."))
cd = CategoryChartData()
cd.categories = ["All on Laptop B", "Split 6 / 18", "Split 12 / 12", "Split 12 / 12, token-only reply (projected)"]
cd.add_series("Laptop A compute", (0, 12.7, 24.9, 24.9))
cd.add_series("Laptop B compute", (26.3, 21.6, 17.5, 17.5))
cd.add_series("Network (score list)", (51, 51, 51, 1))
ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED, Inches(0.6), Inches(1.6), Inches(7.7), Inches(5.0), cd).chart
style_chart(ch, "Milliseconds per generated token")
ch.has_legend = True
ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
ch.legend.font.size, ch.legend.font.name = Pt(12), BODY
for ser, col in zip(ch.series, (TEAL, AMBER, GREY)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
ch.plots[0].gap_width = 50
ch.plots[0].overlap = 100
labels(ch.plots[0], "0;;;", XL_LABEL_POSITION.CENTER)
stat_column(s, 8.8, [("≈ 51 ms", "to send the 594 KiB score list over 100 Mb/s, every token"),
                     ("≈ 2×", "Laptop B is about twice as fast per layer as Laptop A"),
                     ("≈ 44 ms", "per token if only the chosen token comes back: faster than one laptop")],
            top=1.8, step=1.6, w=3.95)

# 13. Correctness -----------------------------------------------------------
s = new_slide("Proving the results are right", notes=(
    "Every supported real model was compared with Hugging Face Transformers: next-token scores agree to about 1e-4 or better "
    "and greedy generation picks the same tokens. Every pipeline split, including the real two-laptop runs, gave identical output."))
for i, (big, body) in enumerate([("25", "model and file-type combinations match Hugging Face"),
                                 ("≤ 1e-4", "largest difference in next-token scores"),
                                 ("100%", "of pipeline splits identical, including two real laptops"),
                                 ("0", "compiler warnings; sanitizer runs clean")]):
    x = 0.6 + i * 3.1
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.9, 2.8, 3.0, TINT, radius=0.08)
    text(s, x, 2.15, 2.8, 1.1, big, size=48, bold=True, font=HEAD, color=TEAL, align=PP_ALIGN.CENTER)
    text(s, x + 0.25, 3.35, 2.3, 1.4, body, size=15, color=SLATE, align=PP_ALIGN.CENTER)
text(s, 0.6, 5.25, 12.1, 1.2, [[("How: ", {"bold": True}),
     ("C unit tests, Hugging Face reference tests, a real-model test list, and quantized math checked against "
      "gguf-py (llama.cpp's own Python package).", {})]], size=16, color=SLATE)

# 14. Status ----------------------------------------------------------------
s = new_slide("Where the project stands", notes=(
    "The engine supports the configurations that were tested, not every model in existence."))
for i, (head, col, items) in enumerate([
        ("Works today", TEAL, ["GGUF and Hugging Face models (Llama, Mistral, Qwen2, GPT-2)",
                               "Quantized weights, memory-mapped loading",
                               "Automatic CPU tuning, long-context attention",
                               "Pipeline across real machines, plugins"]),
        ("Not yet", AMBER, ["GPUs, AVX-512 and ARM-specific code",
                            "Qwen3, Gemma, Phi and other families",
                            "Splitting single layers across machines",
                            "Chat memory and a server API"])]):
    x = 0.6 + i * 6.2
    shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 1.8, 5.9, 3.9, TINT, radius=0.05)
    badge(s, x + 0.35, 2.1, "✓" if i == 0 else "…", fill=col, color=WHITE if i == 0 else INK, d=0.6, size=18)
    text(s, x + 1.15, 2.1, 4.4, 0.6, head, size=22, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    bullets(text(s, x + 0.45, 3.05, 5.1, 2.5, items, size=16, color=SLATE, spacing=12))

# 15. Next steps ------------------------------------------------------------
s = new_slide("What comes next", notes=(
    "Step 1 comes straight from the two-laptop test: choosing the token on the last worker removes the 594 KiB reply and "
    "about 50 ms per token on a 100 Mb/s link. INT8 activations are the biggest single compute gain: 2.4 to 2.8x faster "
    "kernels measured, with a small accuracy cost, so they would be optional."))
nexts = [("Token-only reply", "last worker picks the token: about −50 ms per token"),
         ("Optional INT8 math", "2.4–2.8× faster kernels (measured)"),
         ("Profile the Llama path", "close the TinyLlama prompt gap"),
         ("Concurrent pipeline", "several requests in flight at once"),
         ("Tensor parallelism", "split each layer across machines")]
seg = 12.1 / len(nexts)
hline(s, 0.6 + seg / 2, 0.6 + seg * (len(nexts) - 0.5), 3.0)
for i, (head, body) in enumerate(nexts):
    cx = 0.6 + seg * (i + 0.5)
    badge(s, cx - 0.4, 2.6, str(i + 1), fill=AMBER if i == 0 else TEAL, color=INK if i == 0 else WHITE, d=0.8, size=20)
    text(s, cx - 1.15, 3.7, 2.3, 0.8, head, size=18, bold=True, align=PP_ALIGN.CENTER)
    text(s, cx - 1.15, 4.5, 2.3, 1.0, body, size=14, color=MUTED, align=PP_ALIGN.CENTER)
shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.6, 5.6, 12.1, 0.9, TINT, radius=0.15)
text(s, 0.9, 5.6, 11.5, 0.9, [[("Goal: ", {"bold": True}),
     ("match llama.cpp's speed on CPUs, and make two laptops faster than one, while keeping an exact FP32 mode.", {})]],
     size=16, anchor=MSO_ANCHOR.MIDDLE)

# 16. Summary ---------------------------------------------------------------
s = new_slide(dark=True, notes="Recap the three takeaways and invite questions.")
text(s, 0.8, 0.9, 11.7, 0.9, "Summary", size=40, bold=True, font=HEAD, color=WHITE)
for i, (head, body) in enumerate([
        ("Runs real models on a plain CPU", "GGUF and Hugging Face, quantized, tuned to the machine"),
        ("Correct by design", "matches Hugging Face; identical output across two real laptops"),
        ("Measured, with a clear plan", "1.1–1.7× behind llama.cpp; the network fix and INT8 come next")]):
    y = 2.2 + i * 1.25
    badge(s, 0.8, y, str(i + 1), d=0.65, size=18)
    text(s, 1.75, y - 0.05, 7.2, 0.45, head, size=22, bold=True, color=WHITE)
    text(s, 1.75, y + 0.45, 7.2, 0.45, body, size=15, color=ICE)
text(s, 0.8, 6.2, 7.5, 0.6, "Questions?", size=28, bold=True, font=HEAD, color=AMBER)
chip_grid(s, 9.6, 2.1, 4, 4, 0.55, 0.18, {(0, 2), (1, 0), (2, 3), (3, 1)})

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
