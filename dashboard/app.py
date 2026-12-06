import json
from pathlib import Path
from collections import Counter

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from compare_utils import CLASS_NAMES, score_vs_gt, summary_vs_gt, agreement

COMP_DIR = Path(r"C:\RDD2022_YOLO_Project\gemini_comparison")

COLORS = {"gt": "#2ecc71", "yolo": "#e74c3c", "gemini": "#f5a623"}
NAME_COLOR = {"Ground truth": COLORS["gt"], "YOLO": COLORS["yolo"], "Gemini": COLORS["gemini"]}

st.set_page_config(page_title="YOLO vs Gemini | Road Damage", page_icon="🛣️", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1400px;}
.hero {
    padding: 1.4rem 1.8rem; border-radius: 16px; margin-bottom: 1.2rem;
    background: linear-gradient(135deg, #1f3b73 0%, #3b6fd8 60%, #6aa6ff 100%);
}
.hero .title {font-size: 2rem; font-weight: 700; color: #ffffff !important; line-height: 1.2;}
.hero .sub {font-size: 1rem; color: #e8f0ff !important; margin-top: .35rem;}
.dot {display: inline-block; width: .8rem; height: .8rem; border-radius: 50%; margin-right: .5rem;}
button[data-baseweb="tab"] p {font-size: 1.05rem; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="title">🛣️ Road Damage Detection</div>
  <div class="sub">My fine-tuned YOLOv8 model vs Google Gemini &nbsp;·&nbsp;
  20 test images with ground truth + 20 photos of my own street</div>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data helpers
@st.cache_data(show_spinner=False)
def _load(name, mtime):
    return json.loads((COMP_DIR / name).read_text())


def get_rows(name):
    """mtime is part of the cache key, so re-running the notebook refreshes the data."""
    f = COMP_DIR / name
    return _load(name, f.stat().st_mtime) if f.exists() else None


@st.cache_data(show_spinner=False)
def render_img(path, dets_json, color, max_w=720):
    """Resize first, then draw boxes. Cached so reruns are instant."""
    img = Image.open(path).convert("RGB")
    scale = min(1.0, max_w / img.width)
    if scale < 1:
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    d = ImageDraw.Draw(img)
    for det in json.loads(dets_json):
        x1, y1, x2, y2 = [v * scale for v in det["box"]]
        d.rectangle((x1, y1, x2, y2), outline=color, width=3)
        tag = det["label"] + (f' {det["conf"]:.2f}' if "conf" in det else "")
        tw = d.textlength(tag)
        d.rectangle((x1, max(0, y1 - 14), x1 + tw + 6, max(14, y1)), fill=color)
        d.text((x1 + 3, max(0, y1 - 13)), tag, fill="white")
    return img


def class_counts(rows, with_gt=False):
    data = {}
    if with_gt:
        data["Ground truth"] = Counter(d["label"] for r in rows for d in r["gt"])
    data["YOLO"] = Counter(d["label"] for r in rows for d in r["yolo"])
    data["Gemini"] = Counter(d["label"] for r in rows for d in r["gemini"])
    return pd.DataFrame(data).reindex(CLASS_NAMES).fillna(0)


def grouped_bar(df, x_title="", y_title="", height=320, fmt=".0f"):
    d = df.copy()
    d.index.name = "x"
    long = d.reset_index().melt(id_vars="x", var_name="series", value_name="value")
    colors = [NAME_COLOR.get(c, "#4c78a8") for c in df.columns]
    legend = None if len(df.columns) == 1 else alt.Legend(title=None, orient="top")
    chart = (
        alt.Chart(long)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("x:N", sort=list(df.index), title=x_title, axis=alt.Axis(labelAngle=-25)),
            xOffset=alt.XOffset("series:N"),
            y=alt.Y("value:Q", title=y_title),
            color=alt.Color("series:N",
                            scale=alt.Scale(domain=list(df.columns), range=colors),
                            legend=legend),
            tooltip=["x", "series", alt.Tooltip("value:Q", format=fmt)],
        )
        .properties(height=height, width="container")
    )
    st.altair_chart(chart)


def ms(v):
    return f"{v:.0f} ms" if v else "n/a"


# ------------------------------------------------------------------ image viewer
def show_row(r, with_gt):
    cols = st.columns(3)
    if with_gt:
        cols[0].image(render_img(r["path"], json.dumps(r["gt"]), COLORS["gt"]),
                      caption=f'Ground truth · {len(r["gt"])} boxes', output_format="JPEG")
    else:
        cols[0].image(render_img(r["path"], "[]", None),
                      caption="Original photo", output_format="JPEG")
    cols[1].image(render_img(r["path"], json.dumps(r["yolo"]), COLORS["yolo"]),
                  caption=f'My YOLO model · {len(r["yolo"])} boxes · {ms(r["yolo_ms"])}',
                  output_format="JPEG")
    cols[2].image(render_img(r["path"], json.dumps(r["gemini"]), COLORS["gemini"]),
                  caption=f'Gemini · {len(r["gemini"])} boxes · {ms(r["gemini_ms"])}',
                  output_format="JPEG")


def viewer(rows, key, with_gt):
    mode = st.radio("Display", ["One image at a time", "All images"], horizontal=True,
                    key=f"{key}_mode", label_visibility="collapsed")
    if mode == "All images":
        with st.spinner("Rendering images..."):
            for n, r in enumerate(rows, 1):
                st.markdown(f"**{n}. {r['image']}**")
                show_row(r, with_gt)
                st.divider()
    else:
        i = st.selectbox("Choose an image", range(len(rows)),
                         format_func=lambda k: f"{k + 1}. {rows[k]['image']}", key=key)
        show_row(rows[i], with_gt)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About")
    st.write("Compares my fine-tuned YOLOv8 road-damage model with Google Gemini "
             "on the same images.")
    st.subheader("Box colours")
    for label, k in (("Ground truth", "gt"), ("My YOLO model", "yolo"), ("Gemini", "gemini")):
        st.markdown(f"<span class='dot' style='background:{COLORS[k]}'></span>{label}",
                    unsafe_allow_html=True)
    st.subheader("How scores work")
    st.caption("A detection counts as correct when its box overlaps a ground-truth box "
               "(IoU ≥ 0.5) and the class matches. Gemini returns no confidence scores, "
               "so mAP is not computed.")
    if st.button("Reload results"):
        st.cache_data.clear()
        st.rerun()

# ------------------------------------------------------------------ tabs
tab1, tab2 = st.tabs(["🧪 Test set (with ground truth)", "🏠 My street (no ground truth)"])

# ---------------- Tab 1 ----------------
with tab1:
    rows = get_rows("test_results.json")
    if rows is None:
        st.warning("test_results.json not found. Run the test-set cells in the notebook first.")
    else:
        df = score_vs_gt(rows)
        summ = summary_vs_gt(df)

        st.subheader("Overall performance")
        a, b = st.columns(2)
        for col, who, title in ((a, "yolo", "My YOLO model"), (b, "gemini", "Gemini")):
            with col.container(border=True):
                st.markdown(f"<span class='dot' style='background:{COLORS[who]}'></span>"
                            f"<b>{title}</b>", unsafe_allow_html=True)
                m = st.columns(4)
                m[0].metric("Precision", f"{summ.loc[who, 'precision']:.2f}")
                m[1].metric("Recall", f"{summ.loc[who, 'recall']:.2f}")
                m[2].metric("F1", f"{summ.loc[who, 'f1']:.2f}")
                m[3].metric("Avg time", ms(summ.loc[who, "avg_ms"]))

        left, right = st.columns(2)
        with left:
            st.subheader("Precision / recall / F1")
            chart = summ[["precision", "recall", "f1"]].T
            chart.index = ["Precision", "Recall", "F1"]
            chart.columns = ["YOLO", "Gemini"]
            grouped_bar(chart, y_title="Score", fmt=".2f")
        with right:
            st.subheader("Boxes found per class")
            grouped_bar(class_counts(rows, with_gt=True), y_title="Boxes")

        with st.expander("Per-image TP / FP / FN table"):
            st.dataframe(df, hide_index=True)

        st.subheader("Image viewer")
        viewer(rows, "test_viewer", with_gt=True)

# ---------------- Tab 2 ----------------
with tab2:
    rows = get_rows("street_results.json")
    if rows is None:
        st.warning("street_results.json not found. Run the street-photo cells in the notebook first.")
    else:
        ag = agreement(rows)
        st.info("There is no ground truth for these photos, so the numbers below show how much "
                "the two systems **agree**, not which one is correct.")

        with st.container(border=True):
            c = st.columns(6)
            c[0].metric("YOLO boxes", int(ag["yolo_boxes"].sum()))
            c[1].metric("Gemini boxes", int(ag["gemini_boxes"].sum()))
            c[2].metric("Agreed (same class)", int(ag["agree_same_class"].sum()))
            c[3].metric("Agreed (any class)", int(ag["agree_any_class"].sum()))
            c[4].metric("YOLO avg time", ms(ag["yolo_ms"].mean()))
            c[5].metric("Gemini avg time", ms(ag["gemini_ms"].mean()))

        left, right = st.columns(2)
        with left:
            st.subheader("Image-level agreement")
            order = ["Both detect damage", "Both find nothing", "Only YOLO detects", "Only Gemini detects"]
            status = ag["status"].value_counts().reindex(order).fillna(0).to_frame("Images")
            grouped_bar(status, y_title="Images")
        with right:
            st.subheader("Boxes found per class")
            grouped_bar(class_counts(rows), y_title="Boxes")

        with st.expander("Per-image table"):
            st.dataframe(ag, hide_index=True)

        st.subheader("Image viewer")
        viewer(rows, "street_viewer", with_gt=False)