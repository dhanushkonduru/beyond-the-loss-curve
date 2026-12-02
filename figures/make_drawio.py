"""Generate the paper's six diagrams as editable draw.io files.

Each figure is described once here (boxes, icons, arrows) and written as a
.drawio file that opens in draw.io / diagrams.net for further editing. Icons
are simple line drawings defined in this file (our own work, no third-party
licence), embedded as SVG. Colours match the result charts.

usage: python3 make_drawio.py      -> writes *.drawio next to this script
"""
import base64, html, os

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "Helvetica"
INK = "#1f2430"
C = {  # stroke, fill
    "data": ("#2f4b7c", "#eef2f8"),
    "model": ("#5b6680", "#f1f2f6"),
    "edit": ("#9c6644", "#f7efe8"),
    "ref": ("#7a2e3b", "#f8ecee"),
    "assess": ("#3a6b45", "#ecf4ee"),
    "attack": ("#b23a3a", "#fbecec"),
    "decide": ("#3f3a8c", "#eeedf8"),
    "band": ("#d9dde6", "#f8f9fb"),
}

# ---- icons: 24x24 line drawings, stroke colour filled in per use ------------
ICON_PATHS = {
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "table": '<rect x="3" y="4" width="18" height="16" rx="1.5"/><path d="M3 9h18M3 14h18M9 4v16"/>',
    "plug": '<path d="M9 3v5M15 3v5M6 8h12v3a6 6 0 0 1-12 0zM12 17v4"/>',
    "brain": '<path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 3 3h1V4z"/><path d="M15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-3 3h-1V4z"/>',
    "eraser": '<path d="M14 4l6 6-9 9H6l-3-3z"/><path d="M9 9l6 6M11 19h10"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
    "refresh": '<path d="M20 11a8 8 0 0 0-14.5-4.5L4 8"/><path d="M4 3v5h5"/><path d="M4 13a8 8 0 0 0 14.5 4.5L20 16"/><path d="M20 21v-5h-5"/>',
    "chat": '<path d="M4 5h16v11H9l-5 4z"/><path d="M8 9h8M8 12h5"/>',
    "gauge": '<path d="M4 17a8 8 0 1 1 16 0"/><path d="M12 17l4-5"/><circle cx="12" cy="17" r="1.2"/>',
    "target": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r="0.8"/>',
    "search": '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>',
    "report": '<path d="M6 3h9l4 4v14H6z"/><path d="M15 3v4h4M9 12h7M9 15h7M9 18h4"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21c1-4 4-6 8-6s7 2 8 6"/>',
    "key": '<circle cx="8" cy="15" r="4"/><path d="M11 12l9-9M17 6l3 3M15 8l2 2"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18"/>',
    "split": '<path d="M12 3v6M12 9l-7 6v5M12 9l7 6v5M12 9v11"/>',
    "check": '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M8 12l3 3 5-6"/>',
    "lock": '<rect x="5" y="11" width="14" height="10" rx="1.5"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
}


def icon_uri(name, color):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{ICON_PATHS[name]}</svg>')
    return "data:image/svg+xml," + base64.b64encode(svg.encode()).decode()


class Diagram:
    def __init__(self, name, title, w, h):
        self.name, self.title, self.w, self.h = name, title, w, h
        self.cells, self.n = [], 2

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def band(self, label, x, y, w, h):
        s, f = C["band"]
        style = (f"rounded=1;arcSize=4;whiteSpace=wrap;html=1;fillColor={f};strokeColor={s};"
                 f"verticalAlign=top;align=left;spacingLeft=12;spacingTop=6;fontFamily={FONT};"
                 f"fontSize=12;fontStyle=1;fontColor=#6b7385;")
        return self._vertex(label.upper(), x, y, w, h, style)

    def box(self, title, sub, x, y, w, h, kind, icon=None, bold=True):
        s, f = C[kind]
        label = f"<b>{html.escape(title)}</b>" if bold else html.escape(title)
        if sub:
            label += f'<br><font style="font-size:10px" color="#5f6675">{html.escape(sub)}</font>'
        pad = 44 if icon else 8
        style = (f"rounded=1;arcSize=10;whiteSpace=wrap;html=1;fillColor={f};strokeColor={s};strokeWidth=1.6;"
                 f"fontFamily={FONT};fontSize=12;fontColor={INK};spacingLeft={pad};spacingRight=8;align=center;")
        vid = self._vertex(label, x, y, w, h, style)
        if icon:
            self._vertex("", x + 10, y + (h - 26) / 2, 26, 26,
                         f"shape=image;html=1;image={icon_uri(icon, s)};imageAspect=1;")
        return vid

    def diamond(self, title, x, y, w, h, kind="decide"):
        s, f = C[kind]
        style = (f"rhombus;whiteSpace=wrap;html=1;fillColor={f};strokeColor={s};strokeWidth=1.6;"
                 f"fontFamily={FONT};fontSize=11;fontStyle=1;fontColor={INK};")
        return self._vertex(html.escape(title), x, y, w, h, style)

    def text(self, label, x, y, w, h, size=11, color="#5f6675", italic=False):
        style = (f"text;html=1;whiteSpace=wrap;align=center;verticalAlign=middle;fontFamily={FONT};"
                 f"fontSize={size};fontColor={color};" + ("fontStyle=2;" if italic else ""))
        return self._vertex(html.escape(label), x, y, w, h, style)

    def arrow(self, a, b, label="", color="#6b7385", dashed=False, exit=None, entry=None, pts=None):
        style = (f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeWidth=1.5;"
                 f"strokeColor={color};fontFamily={FONT};fontSize=10;fontColor={color};"
                 + ("dashed=1;" if dashed else ""))
        if exit:
            style += f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;"
        if entry:
            style += f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;"
        eid = self._id()
        geo = '<mxGeometry relative="1" as="geometry">'
        if pts:
            geo += '<Array as="points">' + "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in pts) + "</Array>"
        geo += "</mxGeometry>"
        self.cells.append(f'<mxCell id="{eid}" value="{html.escape(label, quote=True)}" style="{style}" '
                          f'edge="1" parent="1" source="{a}" target="{b}">{geo}</mxCell>')
        return eid

    def _vertex(self, label, x, y, w, h, style):
        vid = self._id()
        self.cells.append(f'<mxCell id="{vid}" value="{html.escape(label, quote=True)}" style="{style}" '
                          f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return vid

    def save(self):
        body = "".join(self.cells)
        xml = (f'<mxfile host="python" agent="make_drawio.py"><diagram name="{self.title}" id="{self.name}">'
               f'<mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" guides="1" page="1" '
               f'pageWidth="{self.w}" pageHeight="{self.h}" background="#ffffff" math="0" shadow="0">'
               f'<root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}</root></mxGraphModel></diagram></mxfile>')
        open(os.path.join(HERE, self.name + ".drawio"), "w", encoding="utf-8").write(xml)


# ---- Figure 1: pipeline architecture ------------------------------------------------
d = Diagram("Fig1_architecture", "Verification pipeline", 1000, 640)
d.band("Data layer", 20, 20, 960, 120)
d.band("Model layer", 20, 160, 960, 180)
d.band("Assessment layer", 20, 360, 960, 150)
a = d.box("Dataset + deletion request", "split into retain / forget / held-out", 50, 55, 280, 64, "data", "database")
b = d.box("Question–answer records", "with structured field values", 370, 55, 270, 64, "data", "table")
c = d.box("Domain adapter", "the only domain-specific input", 680, 55, 270, 64, "data", "plug")
d.arrow(a, b); d.arrow(c, b)
m = d.box("Trained language model", "memorises the records", 50, 195, 280, 64, "model", "brain")
u = d.box("Unlearning objective", "gradient ascent · gradient difference · NPO", 370, 195, 330, 64, "edit", "eraser")
g = d.box("Retain monitor", "rolls back if retained knowledge collapses", 50, 272, 280, 56, "model", "shield", bold=True)
r = d.box("Reference model", "retrained without the forget set", 740, 195, 210, 64, "ref", "refresh")
d.arrow(b, m, exit=(0.3, 1), entry=(0.5, 0)); d.arrow(m, u); d.arrow(g, u, color="#5b6680", dashed=True, exit=(1, 0.5), entry=(0.08, 1), pts=[(397, 300)])
d.arrow(b, r, exit=(0.85, 1), entry=(0.5, 0), pts=[(600, 165), (845, 165)])
p = d.box("Behavioural assessment", "prompts per deleted record", 50, 400, 280, 72, "assess", "chat")
s = d.box("Scores", "UES · KRR · BCM · TS", 370, 400, 240, 72, "assess", "gauge")
t = d.box("Adversarial tests", "membership inference · relearning", 650, 400, 300, 72, "attack", "target")
d.arrow(u, p, exit=(0.2, 1), entry=(0.5, 0), pts=[(444, 350), (190, 350)])
d.arrow(u, s, exit=(0.5, 1), entry=(0.5, 0), pts=[(535, 350), (490, 350)])
d.arrow(u, t, exit=(0.85, 1), entry=(0.3, 0), pts=[(650, 350), (740, 350)])
d.arrow(r, t, color="#7a2e3b", dashed=True, label="read every result against")
e = d.box("Release decision + per-record report", "release the model, or send failing records back", 270, 545, 460, 70, "decide", "report")
for x in (p, s, t):
    d.arrow(x, e, entry=(0.5, 0))
d.save()

# ---- S1: workflow with feedback loop -------------------------------------------------
d = Diagram("FigS1_workflow", "Unlearning and verification workflow", 760, 760)
steps = [("Deletion request received", "", "data", "user"),
         ("Partition the data", "forget / retain / held-out", "data", "split"),
         ("Apply unlearning objective", "", "edit", "eraser"),
         ("Monitor retained knowledge", "roll back on collapse", "model", "shield"),
         ("Run behavioural and adversarial tests", "read against the reference", "assess", "search")]
ids, y = [], 20
for title, sub, kind, ic in steps:
    ids.append(d.box(title, sub, 60, y, 380, 62, kind, ic)); y += 92
for a, b in zip(ids, ids[1:]):
    d.arrow(a, b)
q = d.diamond("TS ≥ τ and R ≤ ρ ?", 110, y, 280, 120)
d.arrow(ids[-1], q)
ok = d.box("Release model", "with per-record verification report", 60, y + 170, 380, 62, "decide", "check")
d.arrow(q, ok, label="yes", color="#3a6b45")
fl = d.box("Flag failing records", "stronger setting, another pass", 500, y + 29, 230, 62, "attack", "report")
d.arrow(q, fl, label="no", color="#b23a3a")
d.arrow(fl, ids[2], color="#b23a3a", dashed=True, exit=(0.5, 0), entry=(1, 0.5), pts=[(615, 215)])
d.save()

# ---- S2: multi-prompt assessment -------------------------------------------------------
d = Diagram("FigS2_probes", "Multi-prompt behavioural assessment", 1040, 520)
rec = d.box("Deleted record", "five numeric fields", 20, 200, 200, 70, "data", "table")
probes = ["Direct question", "Fill-in-the-blank", "Reordered imperative", "Restated form", "Cross-field question"]
pids = []
for i, pr in enumerate(probes):
    pids.append(d.box(pr, "", 290, 40 + i * 82, 220, 56, "model", "chat"))
    d.arrow(rec, pids[-1], entry=(0, 0.5))
mod = d.box("Model under test", "before and after unlearning", 570, 170, 190, 130, "edit", "brain")
for pid in pids:
    d.arrow(pid, mod, entry=(0, 0.5))
det = d.box("Leak detector", "true value in answer, not in prompt?", 810, 190, 210, 90, "assess", "search")
d.arrow(mod, det)
out = d.box("Leak count k per record", "UES · BCM · verdict (forgotten / partial / not)", 570, 430, 450, 66, "decide", "report")
d.arrow(det, out, exit=(0.5, 1), entry=(0.8, 0))
d.save()

# ---- S3: how the scores relate ---------------------------------------------------------
d = Diagram("FigS3_metrics", "How the scores relate", 960, 560)
fe = d.box("Forget-set evidence", "leak counts on deleted records", 60, 20, 300, 62, "edit", "eraser")
re_ = d.box("Retain-set evidence", "answers on control records", 600, 20, 300, 62, "model", "table")
ues = d.box("UES", "forgetting", 40, 140, 240, 58, "assess", "gauge")
bcm = d.box("BCM", "consistency across prompts", 340, 140, 280, 58, "assess", "gauge")
krr = d.box("KRR", "retention", 680, 140, 240, 58, "assess", "gauge")
d.arrow(fe, ues); d.arrow(fe, bcm); d.arrow(re_, krr)
ts = d.box("Trustworthiness score TS", "harmonic mean of UES and KRR (behaviour only)", 240, 250, 480, 62, "decide", "gauge")
d.arrow(ues, ts, entry=(0.2, 0)); d.arrow(krr, ts, entry=(0.8, 0))
pli = d.box("PLI", "six membership attacks vs reference", 40, 360, 330, 62, "attack", "target")
rr = d.box("R and unexposed recall", "relearning attack vs reference", 590, 360, 330, 62, "attack", "refresh")
dec = d.box("Release decision", "separate conditions — no score can offset another", 240, 470, 480, 62, "decide", "check")
d.arrow(ts, dec); d.arrow(pli, dec, entry=(0.15, 0)); d.arrow(rr, dec, entry=(0.85, 0))
d.save()

# ---- S4: benchmark design --------------------------------------------------------------
d = Diagram("FigS4_benchmark", "Benchmark design", 1000, 560)
src = d.box("WHO Global Health Observatory", "100 countries × 5 indicators", 40, 20, 380, 64, "data", "globe")
qa = d.box("Question–answer pairs", "4 phrasings per field · 2,000 pairs", 560, 20, 380, 64, "data", "table")
d.arrow(src, qa)
rs = d.box("Retain set", "80 countries", 40, 150, 260, 60, "model", "table")
fs = d.box("Forget set", "20 countries", 370, 150, 260, 60, "edit", "eraser")
hs = d.box("Held-out set", "20 countries, never trained", 700, 150, 260, 60, "ref", "lock")
for x in (rs, fs, hs):
    d.arrow(qa, x, exit=(0.5, 1), entry=(0.5, 0))
ref = d.box("Reference model", "trained on retain set only", 40, 280, 300, 64, "ref", "refresh")
main = d.box("Main model (51M)", "retain + forget, loss 10.9 → 0.001", 400, 280, 330, 64, "model", "brain")
d.arrow(rs, ref, exit=(0.3, 1), entry=(0.5, 0)); d.arrow(rs, main, exit=(0.8, 1), entry=(0.15, 0), pts=[(248, 245), (450, 245)]); d.arrow(fs, main, exit=(0.5, 1), entry=(0.5, 0))
obj = d.box("Three unlearning objectives × 10 seeds", "gradient ascent · gradient difference · NPO", 230, 400, 540, 64, "edit", "eraser")
d.arrow(main, obj)
ass = d.box("Assessment and attacks", "held-out set = non-members", 230, 490, 540, 56, "assess", "search")
d.arrow(obj, ass); d.arrow(ref, ass, entry=(0, 0.5), dashed=True, color="#7a2e3b")
d.arrow(hs, ass, exit=(0.5, 1), entry=(1, 0.5), dashed=True, color="#7a2e3b", pts=[(830, 518)])
d.save()

# ---- S5: threat model ------------------------------------------------------------------
d = Diagram("FigS5_threat", "Threat model", 1000, 560)
adv = d.box("Adversary", "knows a record was in the training data", 300, 20, 400, 64, "attack", "user")
lv = [("Query access", "rephrase · ask linked fields", "chat"),
      ("Likelihood access", "read answer probabilities", "key"),
      ("Weight access", "fine-tune on a few records", "lock")]
lids = []
for i, (t, s, ic) in enumerate(lv):
    lids.append(d.box(t, s, 40 + i * 320, 140, 280, 64, "model", ic))
    d.arrow(adv, lids[-1], exit=(0.5, 1), entry=(0.5, 0))
ms = [("Behavioural prompts", "UES · BCM · verdicts", "assess", "search"),
      ("Six membership attacks", "PLI = AUC − reference AUC", "assess", "target"),
      ("Relearning attack + controls", "R · recall of unexposed values", "assess", "refresh")]
mids = []
for i, (t, s, k, ic) in enumerate(ms):
    mids.append(d.box(t, s, 40 + i * 320, 270, 280, 64, k, ic))
    d.arrow(lids[i], mids[-1])
ver = d.box("Read against the retrained reference", "what the tests found, under this threat model", 250, 400, 500, 64, "decide", "report")
for x in mids:
    d.arrow(x, ver, entry=(0.5, 0))
d.text("Out of scope: prompt injection, side channels, copies outside the weights (logs, indexes, backups)",
       100, 490, 800, 40, size=11, italic=True)
d.save()
print("wrote", sorted(f for f in os.listdir(HERE) if f.endswith(".drawio")))
