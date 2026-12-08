from __future__ import annotations

from io import BytesIO
from pathlib import Path
import hashlib

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "detect" / "clean7-yolo11" / "weights" / "best.pt"
EXAMPLES = ROOT / "data" / "examples"
PROCESSED_EXAMPLES = ROOT / "data" / "processed" / "test" / "images"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
EXAMPLE_LABELS = {
    "look-dress": "Чорна вечірня сукня",
    "look-runway": "Образ із жакетом",
    "look-winter": "Пальто та шарф",
    "city-friends": "Прогулянка містом",
    "street-alyssa": "Куртка, джинси й чоботи",
    "paris-menswear": "Яскраве пальто в Парижі",
}
CLASSES = {
    "top": ("Верх (Top)", "#F43F5E"),
    "bottom": ("Низ (Bottom)", "#0EA5E9"),
    "outer": ("Верхній одяг (Outer)", "#6366F1"),
    "dress": ("Сукня (Dress)", "#A855F7"),
    "shoes": ("Взуття (Shoes)", "#F59E0B"),
    "bag": ("Сумка (Bag)", "#10B981"),
    "hat": ("Головний убір (Hat)", "#14B8A6"),
}
CLASS_ORDER = ("bag", "bottom", "dress", "hat", "shoes", "outer", "top")
COLOR_NAMES = {
    "black": "чорний",
    "white": "білий",
    "gray": "сірий",
    "blue": "синій",
    "light_blue": "блакитний",
    "red": "червоний",
    "green": "зелений",
    "beige": "бежевий",
    "brown": "коричневий",
    "yellow": "жовтий",
}
COLOR_SWATCHES = {
    "black": "#18181B",
    "white": "#FFFFFF",
    "gray": "#9CA3AF",
    "blue": "#2563EB",
    "light_blue": "#38BDF8",
    "red": "#EF4444",
    "green": "#22C55E",
    "beige": "#D6C3A5",
    "brown": "#854D0E",
    "yellow": "#EAB308",
}


st.set_page_config(page_title="ClothVision — Детекція одягу", page_icon="✳️", layout="wide")
st.markdown(
    """
    <style>
    :root {
      --paper:#FFF5F8; --surface:#FFFFFF; --ink:#30232A; --muted:#85737C;
      --line:#F0DCE4; --pink:#D94878; --pink-dark:#B83262;
      --pink-soft:#FCE6EE; --pink-pale:#FFF9FB;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .stApp {
      background:
        radial-gradient(ellipse at 92% 2%,#F7DCE780 0,transparent 30rem),
        radial-gradient(ellipse at 0% 40%,#FBEAF180 0,transparent 26rem),
        linear-gradient(180deg,#FFF0F5 0,var(--paper) 350px);
      color:var(--ink); font-family:"Avenir Next",Avenir,-apple-system,BlinkMacSystemFont,sans-serif;
    }
    .block-container { max-width:1380px; padding:1.55rem 2.2rem 3.5rem; }
    [data-testid="stVerticalBlock"] { gap:.9rem; }
    h1, h2, h3, p, label { color:var(--ink); }
    .page-header {
      display:flex; align-items:center; justify-content:space-between;
      gap:1rem; margin:0 0 1.6rem; padding:.25rem 0 1.15rem;
      border-bottom:1px solid #EAD4DE;
    }
    .brand { display:flex; align-items:center; gap:.9rem; }
    .brand-mark {
      width:48px; height:48px; display:grid; place-items:center;
      border-radius:16px; background:linear-gradient(145deg,#E65A89,#C9366A); color:#FFF9FC;
      box-shadow:0 7px 18px #C9366A33;
    }
    .brand-mark svg { width:27px; height:27px; }
    .brand-title {
      margin:0; color:var(--ink); font-family:"Avenir Next",Avenir,sans-serif;
      font-size:1.75rem; font-weight:750; letter-spacing:-.055em;
    }
    .brand-subtitle {
      margin:.18rem 0 0; color:#927985; font-size:.7rem;
      font-weight:550; letter-spacing:.12em; text-transform:uppercase;
    }
    .model-badge {
      display:flex; align-items:center; gap:.45rem;
      border:1px solid #EED9E2; border-radius:999px; background:#FFFFFFC9;
      padding:.55rem .9rem; color:#69535E; font-size:.77rem; white-space:nowrap;
    }
    .model-dot { color:#52A77B; font-size:.62rem; }
    [data-testid="column"]:not(:has(.st-key-panel-divider)) > div[data-testid="stVerticalBlock"] {
      background:var(--surface); border:1px solid #F0DEE5; border-radius:21px;
      padding:1.35rem; box-shadow:0 14px 38px #7D354F0C;
    }
    .st-key-panel-divider {
      position:relative; display:flex; justify-content:center; height:100%; min-height:100vh;
    }
    .st-key-panel-divider::before {
      content:""; width:1px; flex:1; margin:1.5rem 0;
      background:linear-gradient(180deg,transparent,#E8C8D5 12%,#E8C8D5 88%,transparent);
    }
    .st-key-panel-divider::after {
      content:""; position:absolute; top:50%; left:50%; width:9px; height:9px;
      border:3px solid #FFF5F8; border-radius:50%; background:#D94878;
      box-shadow:0 0 0 1px #E8C8D5; transform:translate(-50%,-50%);
    }
    .panel-title {
      margin:0; color:var(--ink); font-size:1.28rem;
      font-weight:700; letter-spacing:-.035em;
    }
    .panel-caption { margin:0 0 .75rem; color:#8D7D85; font-size:.84rem; }
    .section-kicker {
      margin:0 0 .35rem; color:var(--pink); font-size:.65rem;
      font-weight:750; letter-spacing:.16em; text-transform:uppercase;
    }
    .result-empty {
      min-height:320px; display:flex; flex-direction:column;
      align-items:center; justify-content:center; text-align:center;
      color:#897781; border:1px dashed #E7CBD6; border-radius:17px;
      padding:2rem; background:linear-gradient(145deg,#FFFAFC,#FFF0F5);
    }
    .result-empty .empty-icon {
      width:48px; height:48px; display:grid; place-items:center;
      margin-bottom:.85rem; border-radius:16px; background:var(--pink-soft);
      color:var(--pink); font-size:1.35rem;
    }
    .result-empty strong { color:var(--ink); font-size:.98rem; font-weight:650; }
    .result-empty span { margin-top:.35rem; font-size:.82rem; }
    .no-detections {
      display:flex; align-items:center; gap:.7rem; margin-top:.8rem;
      padding:.85rem 1rem; border:1px solid #F0D5E0; border-radius:13px;
      background:linear-gradient(110deg,#FFF8FA,#FCEBF1); color:#795363;
      font-size:.88rem; line-height:1.5;
    }
    .no-detections-icon {
      display:grid; place-items:center; flex:0 0 30px; width:30px; height:30px;
      border-radius:10px; background:#F8DDE7; color:#C9366A; font-size:1rem;
    }
    .summary { display:flex; gap:.75rem; margin:.25rem 0 1rem; }
    .summary-item {
      flex:1; background:#FFF7FA; border:1px solid #F0DDE5;
      border-radius:14px; padding:.8rem 1rem;
    }
    .summary-label { color:#8C7882; font-size:.76rem; }
    .summary-value { color:var(--pink-dark); font-size:1.4rem; font-weight:700; margin-top:.2rem; }
    .object-card {
      display:flex; align-items:center; justify-content:space-between;
      gap:.8rem; background:#FFFFFF; border:1px solid #F0E4E9;
      border-radius:12px; padding:.8rem .9rem; margin-top:.55rem;
    }
    .object-name { display:flex; align-items:center; gap:.6rem; font-weight:550; }
    .class-dot, .color-dot { display:inline-block; width:11px; height:11px;
      border-radius:50%; flex:0 0 11px; }
    .object-details { display:flex; align-items:center; gap:.75rem;
      color:#84737C; font-size:.82rem; white-space:nowrap; }
    .result-tools { display:flex; gap:.55rem; margin:.1rem 0 .85rem; }
    .result-tools span {
      display:inline-flex; align-items:center; gap:.35rem; padding:.28rem .6rem;
      border:1px solid #F0DDE5; border-radius:999px; background:#FFF7FA;
      color:#705965; font-size:.73rem;
    }
    .stButton > button {
      border-radius:11px; min-height:2.55rem; font-weight:550;
      transition:all .16s ease;
    }
    .stButton > button:not([kind="primary"]) {
      color:#624B57; background:#FFFFFF; border:1px solid #EBD8E1;
    }
    .stButton > button[kind="primary"] {
      color:#fff !important; background:linear-gradient(110deg,#E45483,#C9366A) !important;
      border-color:#D94878 !important; box-shadow:0 6px 15px #C9366A29;
    }
    .stButton > button[kind="primary"] *,
    .stButton > button[data-testid="stBaseButton-primary"] *,
    [data-testid="stDownloadButton"] button * {
      color:#fff !important;
      -webkit-text-fill-color:#fff !important;
      fill:#fff !important;
    }
    .stButton > button:not([kind="primary"]):hover {
      border-color:#E4AFC2; background:#FFF5F8; color:var(--pink-dark);
    }
    .stButton > button[kind="primary"]:hover {
      color:#fff !important; background:#B83262 !important; border-color:#B83262 !important;
    }
    [data-testid="stDownloadButton"] > button,
    [data-testid="stFileUploader"] button {
      color:#fff !important;
      background:linear-gradient(110deg,#E45483,#C9366A) !important;
      border:1px solid #D94878 !important;
      border-radius:11px !important;
      min-height:2.7rem !important;
      padding:.55rem .85rem !important;
      font-size:.88rem !important;
      font-weight:600 !important;
      box-shadow:0 6px 15px #C9366A20;
    }
    [data-testid="stDownloadButton"] > button *,
    [data-testid="stFileUploader"] button * {
      color:#fff !important;
      fill:#fff !important;
    }
    [data-testid="stDownloadButton"] > button:hover,
    [data-testid="stFileUploader"] button:hover {
      color:#fff !important; background:#B83262 !important;
      border-color:#B83262 !important;
    }
    [data-testid="stImage"] img {
      border:1px solid #EFDFE6; border-radius:13px;
    }
    .gallery-title {
      margin:1.4rem 0 0; color:var(--ink); font-size:1.08rem; font-weight:700;
    }
    .gallery-caption { margin:0 0 .3rem; color:#8D7D85; font-size:.82rem; }
    [data-testid="stFileUploaderDropzone"] {
      border:1px dashed #E5CBD6; border-radius:14px; background:#FFFAFC;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
      border-color:#E49BB4; background:#FFF4F8;
    }
    button[data-baseweb="tab"] { color:#8A7881; font-weight:550; }
    button[data-baseweb="tab"][aria-selected="true"] { color:var(--pink-dark); }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:var(--pink); }
    [data-testid="stExpander"] {
      border:1px solid #F0E0E7; border-radius:13px; background:#FFFAFC;
    }
    [class*="st-key-example-card-"] [data-testid="stVerticalBlockBorderWrapper"] {
      height:100%; padding:.6rem; border-radius:17px;
      border:1px solid #EFDFE6; background:#FFFFFF;
      transition:border-color .16s ease, box-shadow .16s ease;
    }
    [class*="st-key-example-card-"] [data-testid="stImage"] img {
      width:100%; height:clamp(230px,28vw,330px); object-fit:contain;
      border-radius:12px; background:#FFF7FA;
    }
    [class*="st-key-example-card-selected-"] [data-testid="stVerticalBlockBorderWrapper"] {
      border-color:#D94878; box-shadow:0 0 0 2px #D948781A;
    }
    .st-key-selected-preview [data-testid="stImage"] img {
      max-height:420px; object-fit:contain; background:#FFF7FA;
    }
    .st-key-result-preview [data-testid="stImage"] img {
      max-height:560px; object-fit:contain; background:#FFF7FA;
    }
    @media (max-width: 700px) {
      .block-container { padding:1rem 1rem 2rem; }
      .page-header { align-items:flex-start; flex-direction:column; gap:.85rem; }
      .model-badge { white-space:normal; }
      [data-testid="column"]:not(:has(.st-key-panel-divider)) > div[data-testid="stVerticalBlock"] {
        padding:1rem;
      }
      .st-key-panel-divider {
        display:none;
      }
      .result-empty { min-height:230px; }
      [class*="st-key-example-card-"] [data-testid="stImage"] img { height:230px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model() -> tuple[YOLO, str]:
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Не знайдено ваги моделі: {WEIGHTS}")
    if torch.cuda.is_available():
        device = "0"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    return YOLO(str(WEIGHTS)), device


def class_key(class_id: int, names: dict | list) -> str:
    name = names.get(class_id, "") if isinstance(names, dict) else names[class_id]
    key = str(name).strip().lower()
    aliases = {"jacket": "outer", "shirt": "top", "shoe": "shoes"}
    key = aliases.get(key, key)
    if key in CLASSES:
        return key
    return CLASS_ORDER[class_id] if 0 <= class_id < len(CLASS_ORDER) else "top"


def dominant_color(image_bgr: np.ndarray, box: tuple[int, int, int, int]) -> str:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    center = image_bgr[
        y1 + int(height * 0.25) : y2 - int(height * 0.25),
        x1 + int(width * 0.25) : x2 - int(width * 0.25),
    ]
    if center.size == 0:
        center = image_bgr[y1:y2, x1:x2]
    if center.size == 0:
        return "gray"

    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue, saturation, value = hsv.T
    color_ids = np.full(len(hsv), -1, dtype=np.int8)

    neutral = saturation < 38
    color_ids[neutral & (value < 65)] = 0  # black
    color_ids[neutral & (value >= 65) & (value < 175)] = 1  # gray
    color_ids[neutral & (value >= 175)] = 2  # white

    chromatic = ~neutral
    color_ids[chromatic & ((hue < 8) | (hue >= 170))] = 3  # red
    warm = chromatic & (hue >= 8) & (hue < 25)
    color_ids[warm & ((value < 145) | (saturation >= 145))] = 4  # brown
    color_ids[warm & (color_ids < 0)] = 5  # beige
    color_ids[chromatic & (hue >= 25) & (hue < 36)] = 6  # yellow
    color_ids[chromatic & (hue >= 36) & (hue < 85)] = 7  # green
    color_ids[chromatic & (hue >= 85) & (hue < 101)] = 8  # light blue
    color_ids[chromatic & ((hue >= 101) & (hue < 137) | (hue >= 137) & (hue < 170))] = 9  # blue

    names = (
        "black", "gray", "white", "red", "brown",
        "beige", "yellow", "green", "light_blue", "blue",
    )
    valid_ids = color_ids[color_ids >= 0]
    if valid_ids.size == 0:
        return "gray"
    counts = np.bincount(valid_ids, minlength=len(names))
    return names[int(np.argmax(counts))]


def unify_category_colors(detections: list[dict]) -> None:
    colors_by_category: dict[str, dict[str, tuple[int, float]]] = {}
    for item in detections:
        category_colors = colors_by_category.setdefault(item["key"], {})
        color_key = item["color_key"]
        count, confidence_total = category_colors.get(color_key, (0, 0.0))
        category_colors[color_key] = (
            count + 1,
            confidence_total + item["confidence"],
        )

    dominant_by_category = {
        category: max(colors, key=lambda color: colors[color])
        for category, colors in colors_by_category.items()
    }
    for item in detections:
        item["color_key"] = dominant_by_category[item["key"]]


def detect(image_rgb: np.ndarray, confidence: float) -> tuple[np.ndarray, list[dict]]:
    model, device = load_model()
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    predictions = model.predict(
        source=image_bgr,
        imgsz=640,
        conf=confidence,
        device=device,
        agnostic_nms=True,
        verbose=False,
    )
    result = predictions[0]
    annotated = image_rgb.copy()
    detections = []
    height, width = image_rgb.shape[:2]

    for prediction in result.boxes:
        class_id = int(prediction.cls.item())
        key = class_key(class_id, model.names)
        label, color = CLASSES[key]
        x1, y1, x2, y2 = map(int, prediction.xyxy[0].tolist())
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height, y2))
        bgr_color = tuple(int(color[index : index + 2], 16) for index in (5, 3, 1))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr_color, 2, cv2.LINE_AA)
        confidence_value = float(prediction.conf.item())
        tag = f"{key}  {confidence_value:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(tag, font, 0.5, 1)[0]
        tag_y = max(0, y1 - text_size[1] - 10)
        cv2.rectangle(
            annotated,
            (x1, tag_y),
            (min(width - 1, x1 + text_size[0] + 10), tag_y + text_size[1] + 8),
            bgr_color,
            -1,
        )
        cv2.putText(
            annotated,
            tag,
            (x1 + 5, tag_y + text_size[1] + 3),
            font,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        color_key = dominant_color(image_bgr, (x1, y1, x2, y2))
        detections.append(
            {
                "key": key,
                "label": label,
                "class_color": color,
                "confidence": confidence_value,
                "color_key": color_key,
            }
        )
    unify_category_colors(detections)
    return annotated, detections


def render_detections(detections: list[dict]) -> None:
    if not detections:
        st.markdown(
            '<div class="no-detections">'
            '<span class="no-detections-icon">✦</span>'
            '<span>На цьому фото одяг не знайдено. Спробуйте інше зображення '
            'або трохи знизьте поріг впевненості.</span></div>',
            unsafe_allow_html=True,
        )
        return
    for item in detections:
        color_key = item["color_key"]
        st.markdown(
            f"""
            <div class="object-card">
              <div class="object-name">
                <span class="class-dot" style="background:{item['class_color']}"></span>
                <span>{item['label']}</span>
              </div>
              <div class="object-details">
                <span>{item['confidence']:.0%}</span>
                <span class="color-dot" style="background:{COLOR_SWATCHES[color_key]};
                  border:1px solid #D4D4D8"></span>
                <span>{COLOR_NAMES[color_key]}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


st.markdown(
    """
    <div class="page-header">
      <div class="brand">
        <div class="brand-mark">
          <svg viewBox="0 0 32 32" fill="none" aria-hidden="true">
            <path d="M16 7.5a3 3 0 1 0-3-3" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
            <path d="M16 7.5 4.5 16h23L16 7.5Z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>
            <path d="M8 16v9h16v-9" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>
          </svg>
        </div>
        <div>
          <h1 class="brand-title">ClothVision</h1>
          <p class="brand-subtitle">Style · detail · discovery</p>
        </div>
      </div>
      <div class="model-badge"><span class="model-dot">●</span> YOLO11n · 7 класів · mAP50 83.5%</div>
    </div>
    """,
    unsafe_allow_html=True,
)

left, divider, right = st.columns([0.92, 0.025, 1.08], gap="large")


def select_example(path: str) -> None:
    st.session_state["example_path"] = path
    st.session_state["source_mode"] = "example"


def select_upload() -> None:
    st.session_state["source_mode"] = "upload"


def select_camera() -> None:
    st.session_state["source_mode"] = "camera"


with left:
    st.markdown(
        '<p class="section-kicker">01 &nbsp; / &nbsp; YOUR LOOK</p>'
        '<p class="panel-title">Обери образ</p>'
        '<p class="panel-caption">Додайте фото або скористайтеся камерою</p>',
        unsafe_allow_html=True,
    )
    upload_tab, camera_tab = st.tabs(["Завантажити фото", "Камера"])
    with upload_tab:
        uploaded = st.file_uploader(
            "Перетягніть файл сюди або натисніть, щоб обрати",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
            on_change=select_upload,
        )
    with camera_tab:
        camera_image = st.camera_input(
            "Зробіть фото", label_visibility="collapsed", on_change=select_camera
        )
    with st.expander("Додатково: поріг впевненості"):
        st.caption(
            "Це мінімальна впевненість моделі для показу знайденого одягу. "
            "Залиште 30% для звичайного використання; збільшуйте поріг, "
            "якщо хочете бачити лише найбільш упевнені знахідки."
        )
        confidence = st.slider(
            "Показувати знахідки від",
            min_value=0.15,
            max_value=0.85,
            value=0.30,
            step=0.05,
            format="%.2f",
        )

    example_files = []
    for examples_dir in (EXAMPLES, PROCESSED_EXAMPLES):
        if examples_dir.is_dir():
            example_files = [
                path
                for path in examples_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ]
            example_files.sort(
                key=lambda path: (
                    list(EXAMPLE_LABELS).index(path.stem)
                    if path.stem in EXAMPLE_LABELS
                    else len(EXAMPLE_LABELS),
                    path.name.lower(),
                )
            )
            example_files = example_files[:6]
            if example_files:
                break
    if not example_files:
        fallback_example = ROOT / "test2.jpg"
        if fallback_example.is_file():
            example_files = [fallback_example]
    if example_files:
        st.markdown(
            '<p class="gallery-title">Готові образи</p>'
            '<p class="gallery-caption">Обери фото, щоб спробувати розпізнавання без завантаження.</p>',
            unsafe_allow_html=True,
        )
        for start in range(0, len(example_files), 2):
            example_columns = st.columns(2)
            for index, (column, example) in enumerate(
                zip(example_columns, example_files[start : start + 2]),
                start=start,
            ):
                with column:
                    is_selected = (
                        st.session_state.get("example_path") == str(example)
                        and st.session_state.get("source_mode", "example") == "example"
                    )
                    with st.container(border=True, key=f"example-card-{index}"):
                        st.image(str(example), width="stretch")
                        st.button(
                            "✓ Обрано" if is_selected else "Обрати фото",
                            key=f"example_{index}",
                            type="primary" if is_selected else "secondary",
                            width="stretch",
                            on_click=select_example,
                            args=(str(example),),
                        )

    source_mode = st.session_state.get("source_mode")
    if source_mode not in {"upload", "camera", "example"}:
        source_mode = (
            "upload" if uploaded
            else "camera" if camera_image
            else "example" if st.session_state.get("example_path")
            else None
        )
    selected_file = (
        uploaded if source_mode == "upload"
        else camera_image if source_mode == "camera"
        else None
    )
    selected_bytes = selected_file.getvalue() if selected_file else None
    selected_name = (
        selected_file.name if source_mode == "upload" and selected_file
        else "Фото з камери" if selected_file
        else ""
    )
    if source_mode == "example" and st.session_state.get("example_path"):
        example_path = Path(st.session_state["example_path"])
        if example_path.is_file():
            selected_bytes = example_path.read_bytes()
            selected_name = example_path.name

    source_image = None
    source_hash = None
    if selected_bytes:
        source_hash = hashlib.sha256(selected_bytes).hexdigest()
        if source_hash != st.session_state.get("_last_source_hash"):
            st.session_state["_scroll_target"] = "analyze"
            st.session_state["_last_source_hash"] = source_hash
        try:
            source_image = Image.open(BytesIO(selected_bytes)).convert("RGB")
            with st.container(key="selected-preview"):
                st.image(source_image, caption=selected_name, width="stretch")
        except (UnidentifiedImageError, OSError) as error:
            st.error(f"Не вдалося відкрити зображення: {error}")
    else:
        st.session_state["_last_source_hash"] = None

    with st.container(key="analyze-section"):
        analyze = st.button(
            "Розпізнати одяг",
            type="primary",
            width="stretch",
            disabled=source_image is None,
        )
    if analyze and source_image is not None and source_hash is not None:
        try:
            with st.spinner("Аналізуємо зображення…"):
                annotated, detections = detect(np.asarray(source_image), confidence)
            st.session_state["analysis"] = {
                "hash": source_hash,
                "confidence": confidence,
                "image": annotated,
                "detections": detections,
            }
            st.session_state["_scroll_target"] = "result"
        except Exception as error:
            st.error(f"Не вдалося виконати детекцію: {error}")

with divider:
    st.container(key="panel-divider")

with right:
    st.markdown(
        '<p class="section-kicker">02 &nbsp; / &nbsp; THE DETAILS</p>'
        '<p class="panel-title">Що ми знайшли</p>'
        '<p class="panel-caption">Знайдені предмети та їхні характеристики</p>',
        unsafe_allow_html=True,
    )
    analysis = st.session_state.get("analysis")
    if (
        analysis
        and analysis["hash"] == source_hash
        and analysis["confidence"] == confidence
    ):
        detections = analysis["detections"]
        st.markdown(
            f"""
            <div class="summary">
              <div class="summary-item">
                <div class="summary-label">Знайдено речей</div>
                <div class="summary-value">{len(detections)}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.container(key="result-preview"):
            st.image(analysis["image"], width="stretch")
        st.markdown(
            '<div class="result-tools">'
            f'<span>✦ &nbsp; {len(detections)} предметів</span>'
            f'<span>◉ &nbsp; {len({item["key"] for item in detections})} категорій</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Завантажити фото з рамками",
            data=cv2.imencode(
                ".png",
                cv2.cvtColor(analysis["image"], cv2.COLOR_RGB2BGR),
            )[1].tobytes(),
            file_name="clothvision-result.png",
            mime="image/png",
            width="stretch",
        )
        render_detections(detections)
    else:
        st.markdown(
            '<div class="result-empty"><div class="empty-icon">✳</div>'
            '<strong>Результат з’явиться тут</strong>'
            '<span>Додайте зображення та натисніть «Розпізнати одяг»</span></div>',
            unsafe_allow_html=True,
        )

scroll_target = st.session_state.pop("_scroll_target", None)
if scroll_target == "analyze":
    st.html(
        """
        <script>
        requestAnimationFrame(() => setTimeout(() => {
          document.querySelector(".st-key-analyze-section")
            ?.scrollIntoView({ behavior: "smooth", block: "center" });
        }, 120));
        </script>
        """,
        unsafe_allow_javascript=True,
    )
elif scroll_target == "result":
    st.html(
        """
        <script>
        requestAnimationFrame(() => setTimeout(() => {
          const target = document.querySelector(".st-key-result-preview")
            || document.querySelectorAll('[data-testid="column"]')[1];
          target?.scrollIntoView({ behavior: "smooth", block: "center" });
        }, 120));
        </script>
        """,
        unsafe_allow_javascript=True,
    )
