import csv
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from engine import Analyzer, Config, STATUS, Telemetry, chain_ways

st.set_page_config(
    page_title="Syr Darya Drone AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Modern light interface ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'Manrope',sans-serif;}
.stApp {background:linear-gradient(180deg,#f4f8ff 0%,#f8fbff 45%,#eef5fb 100%);}
.block-container {padding-top:1.5rem;max-width:1500px;}
.hero {background:linear-gradient(115deg,#0b3a67,#087eaa 65%,#21a6bd);
 color:white;padding:28px 32px;border-radius:22px;margin-bottom:20px;
 box-shadow:0 12px 35px rgba(14,75,120,.18);}
.hero h1 {font-size:2rem;margin:0;font-weight:800;}
.hero p {margin:8px 0 0;color:#d9f3ff;font-size:1rem;}
.metric-card {background:white;border:1px solid #e2ebf4;border-radius:16px;
 padding:16px 18px;box-shadow:0 5px 18px rgba(25,70,110,.06);min-height:100px;}
.metric-label {font-size:.82rem;color:#668099;font-weight:700;}
.metric-value {font-size:1.55rem;color:#123c5c;font-weight:800;margin-top:5px;}
.section-title {font-size:1.12rem;font-weight:800;color:#123c5c;margin:12px 0 8px;}
.note {background:#eaf5ff;border-left:4px solid #168ac0;padding:12px 15px;
 border-radius:8px;color:#28516e;}
div[data-testid="stSidebar"] {background:#f0f6fc;}
.stButton>button {border-radius:10px;font-weight:700;}
[data-testid="stFileUploader"] {background:white;border-radius:14px;padding:10px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🌊 Syr Darya Drone AI</h1>
  <p>Дрон арқылы Сырдария өзенін бейне бойынша бақылау · River monitoring dashboard</p>
</div>
""", unsafe_allow_html=True)

# ---------- Helpers ----------
REGIONS = {
    "Қызылорда облысы": "Кызылординская область",
    "Түркістан облысы": "Туркестанская область",
    "Бүкіл Сырдария": "Вся Сырдарья (Кыргызстан → Аральское море)",
}
COLORS = {
    "drought": "#ff9800",
    "normal": "#2ecc71",
    "warning": "#f1c40f",
    "flood": "#e74c3c",
}
LABELS = {k: STATUS[k][0] for k in STATUS}

def metric(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True
    )

def load_river_cache():
    p = Path(__file__).with_name("river_cache.json")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        # Return a manageable set of geometries for browser map rendering.
        return data
    except Exception:
        return {}

def simplify_path(points, max_points=2500):
    if len(points) <= max_points:
        return points
    step = max(1, len(points) // max_points)
    return points[::step] + ([points[-1]] if points[-1] != points[::step][-1] else [])

def render_map(records, region_name):
    cache = load_river_cache()
    cache_key = REGIONS.get(region_name, "Кызылординская область")
    ways = cache.get(cache_key, [])
    layers = []
    paths = []
    for way in ways:
        path = [[float(p[1]), float(p[0])] for p in simplify_path(way, 1200)]
        if len(path) > 1:
            paths.append(path)
    if paths:
        layers.append(pdk.Layer(
            "PathLayer", data=[{"path": p} for p in paths],
            get_path="path", get_color=[24, 133, 190, 180],
            width_scale=2, width_min_pixels=2, pickable=False
        ))
    if records:
        pts = [{
            "lon": float(r["lon"]), "lat": float(r["lat"]),
            "color": [int(COLORS.get(r["status"], "#2ecc71")[1:3],16),
                      int(COLORS.get(r["status"], "#2ecc71")[3:5],16),
                      int(COLORS.get(r["status"], "#2ecc71")[5:7],16), 220],
            "label": LABELS.get(r["status"], r["status"]),
            "q": float(r["q_m3s"]), "width": float(r["width_m"])
        } for r in records]
        layers.append(pdk.Layer(
            "ScatterplotLayer", data=pts, get_position="[lon, lat]",
            get_fill_color="color", get_radius=55, radius_min_pixels=4,
            radius_max_pixels=11, pickable=True
        ))
        path = [[float(r["lon"]), float(r["lat"])] for r in records]
        if len(path) > 1:
            layers.append(pdk.Layer(
                "PathLayer", data=[{"path": path}], get_path="path",
                get_color=[10, 115, 170, 200], width_scale=3,
                width_min_pixels=3
            ))
    view = pdk.ViewState(latitude=44.85, longitude=65.51, zoom=7, pitch=0)
    st.pydeck_chart(pdk.Deck(
        layers=layers, initial_view_state=view,
        tooltip={"html":"<b>{label}</b><br/>Q: {q} м³/с<br/>Ені: {width} м"}
    ), use_container_width=True)

def parse_uploaded_telemetry(upload):
    if upload is None:
        return None
    suffix = Path(upload.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(upload.getvalue())
        return f.name

def run_video(video_bytes, video_name, telemetry_path, cfg, sample_step,
              speed_factor, hue_low, hue_high, sat_low, val_low,
              frame_stride, max_frames):
    suffix = Path(video_name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(video_bytes)
    tmp.close()
    cap = cv2.VideoCapture(tmp.name)
    if not cap.isOpened():
        Path(tmp.name).unlink(missing_ok=True)
        raise RuntimeError("Видеоны ашу мүмкін болмады. MP4/AVI/MOV файлын қолданып көріңіз.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    duration = total / fps
    analyzer = Analyzer(cfg)
    analyzer.lo = np.array([hue_low, sat_low, val_low], dtype=np.uint8)
    analyzer.hi = np.array([hue_high, 255, 255], dtype=np.uint8)
    tel = Telemetry()
    if telemetry_path:
        tel.load(telemetry_path)
    else:
        cache = load_river_cache()
        ways = cache.get("Кызылординская область", [])
        if ways:
            chain = chain_ways(ways)
            if len(chain) >= 2:
                tel.set_fallback(chain, start=(44.85,65.51))
    records, preview_frames = [], []
    progress = st.progress(0, text="Бейне талданып жатыр…")
    status_box = st.empty()
    frame_idx, sample_bucket, next_sample = 0, [], sample_step
    processed = 0
    while True:
        ok, frame = cap.read()
        if not ok or processed >= max_frames:
            break
        if frame_idx % frame_stride != 0:
            frame_idx += 1
            continue
        scale = min(640 / frame.shape[1], 1.0)
        frame = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        t = frame_idx / fps
        lat, lon, alt = tel.position(t, duration)
        res = analyzer.process(frame, fps / frame_stride, alt=alt, t=t)
        sample_bucket.append(res)
        if not preview_frames or processed % max(1, int(fps / frame_stride * 2)) == 0:
            rgb = cv2.cvtColor(res["frame"], cv2.COLOR_BGR2RGB)
            preview_frames.append((t, rgb))
        if t >= next_sample or processed == 0:
            if sample_bucket:
                from collections import Counter
                stat = Counter(x["status"] for x in sample_bucket).most_common(1)[0][0]
                records.append({
                    "t": round(t,2), "lat": lat, "lon": lon, "status": stat,
                    "width_m": float(np.median([x["width_m"] for x in sample_bucket])),
                    "v_ms": float(np.median([x["v"] for x in sample_bucket])),
                    "q_m3s": float(np.median([x["q"] for x in sample_bucket])),
                    "ratio": float(np.median([x["ratio"] for x in sample_bucket]))
                })
                sample_bucket = []
            next_sample += sample_step
        frame_idx += 1
        processed += 1
        if processed % 5 == 0:
            progress.progress(min(processed / min(total, max_frames*frame_stride), 1.0),
                              text=f"Талдау: {processed} кадр")
    cap.release()
    Path(tmp.name).unlink(missing_ok=True)
    progress.progress(1.0, text="Талдау аяқталды")
    status_box.success(f"Өңделген кадр саны: {processed}. Өлшеу нүктелері: {len(records)}")
    return records, preview_frames, duration

# ---------- Sidebar controls ----------
with st.sidebar:
    st.markdown("## ⚙️ Талдау параметрлері")
    st.caption("Бастапқы desktop-нұсқадағы Config параметрлері")
    altitude = st.slider("Дрон биіктігі, м", 10, 1000, 100, 10)
    hfov = st.slider("Камераның көлденең көру бұрышы, °", 30, 120, 70)
    depth = st.slider("Орташа тереңдік, м", 0.1, 30.0, 2.0, 0.1)
    normal_width = st.number_input("Қалыпты ен, м (0 = авто)", 0.0, 5000.0, 0.0, 1.0)
    sample_step = st.slider("Өлшеу аралығы, секунд", 0.5, 30.0, 1.0, 0.5)
    st.divider()
    st.markdown("### 🎨 Су түсін баптау (HSV)")
    hue_low = st.slider("Hue төменгі шегі", 0, 179, 80)
    hue_high = st.slider("Hue жоғарғы шегі", 0, 179, 130)
    sat_low = st.slider("Saturation төменгі шегі", 0, 255, 30)
    val_low = st.slider("Value төменгі шегі", 0, 255, 30)
    st.divider()
    frame_stride = st.select_slider("Кадрларды іріктеу", options=[1,2,3,4,5,8,10], value=3,
                                    help="Үлкен мән талдауды жылдамдатады.")
    max_frames = st.slider("Өңделетін кадр санының шегі", 100, 20000, 4000, 100)
    st.caption("Ескерту: есептеу уақыты видео ұзақтығы мен сервер ресурсына тәуелді.")

# ---------- Main workflow ----------
tab_overview, tab_analyze, tab_results, tab_about = st.tabs(
    ["📊 Шолу панелі", "🎥 Видео талдау", "📍 Нәтижелер", "ℹ️ Жоба туралы"]
)

with tab_overview:
    st.markdown('<div class="section-title">Өзен мониторингінің негізгі көрсеткіштері</div>',
                unsafe_allow_html=True)
    current = st.session_state.get("records", [])
    if current:
        n = len(current)
        avg_q = np.mean([r["q_m3s"] for r in current])
        avg_w = np.mean([r["width_m"] for r in current])
        avg_v = np.mean([r["v_ms"] for r in current])
        critical = sum(r["status"] != "normal" for r in current)
        cols = st.columns(4)
        with cols[0]: metric("Өлшеу нүктелері", str(n))
        with cols[1]: metric("Орташа су шығыны", f"{avg_q:,.1f} м³/с")
        with cols[2]: metric("Орташа өзен ені", f"{avg_w:,.1f} м")
        with cols[3]: metric("Нормаға сай емес нүктелер", str(critical))
        st.markdown("#### Соңғы талдаудың картасы")
        render_map(current, st.session_state.get("region", "Қызылорда облысы"))
    else:
        cols = st.columns(4)
        with cols[0]: metric("Өлшеу нүктелері", "—")
        with cols[1]: metric("Су шығыны Q", "—")
        with cols[2]: metric("Өзен ені", "—")
        with cols[3]: metric("Мониторинг күйі", "Дайын")
        st.markdown('<div class="note">Алдымен «Видео талдау» бөлімінен дрон видеосын жүктеп, талдауды бастаңыз. '
                    'Картада Қызылорда маңындағы Сырдария арнасы көрсетіледі.</div>',
                    unsafe_allow_html=True)
        render_map([], "Қызылорда облысы")

with tab_analyze:
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown("#### 1. Дрон видеосын жүктеу")
        video = st.file_uploader("MP4, MOV, AVI немесе MKV", type=["mp4","mov","avi","mkv"],
                                 key="video_upload")
        st.markdown("#### 2. GPS телеметриясы (міндетті емес)")
        telemetry = st.file_uploader("CSV (t,lat,lon[,alt]) немесе DJI SRT",
                                     type=["csv","srt"], key="telemetry_upload")
        st.markdown("#### 3. Өзен учаскесі")
        region = st.selectbox("Картадағы аймақ", list(REGIONS.keys()), index=0)
        st.session_state["region"] = region
        st.caption("OSM өзен геометриясының жергілікті кэші картада қолданылады.")
    with right:
        st.markdown("#### Талдау алдында")
        st.info("Су түсі бастапқыда HSV диапазонымен анықталады. Жарық, лайлылық және маусымдық түс өзгерісі нәтижеге әсер етуі мүмкін.")
        st.warning("Су шығыны — бастапқы кодтағы жуық формуламен есептелетін бағалау. Нақты гидрологиялық өлшеуді алмастырмайды.")
        st.markdown("#### Қосу")
        run = st.button("🚀 Видеоны талдауды бастау", type="primary",
                        use_container_width=True, disabled=video is None)
    if run and video is not None:
        cfg = Config(altitude=float(altitude), hfov=float(hfov), depth=float(depth),
                     normal_width=float(normal_width) if normal_width > 0 else None)
        telem_path = parse_uploaded_telemetry(telemetry)
        try:
            with st.spinner("Бейне өңделуде…"):
                recs, frames, dur = run_video(
                    video.getvalue(), video.name, telem_path, cfg, float(sample_step),
                    1.0, hue_low, hue_high, sat_low, val_low, int(frame_stride), int(max_frames)
                )
            st.session_state["records"] = recs
            st.session_state["preview_frames"] = frames
            st.session_state["video_duration"] = dur
            st.success("Талдау нәтижелері сақталды. «Нәтижелер» бөлімінен қараңыз.")
        except Exception as e:
            st.error(f"Талдау қатесі: {e}")
        finally:
            if telem_path:
                Path(telem_path).unlink(missing_ok=True)
    frames = st.session_state.get("preview_frames", [])
    if frames:
        st.markdown("#### Өңделген видео кадрлары")
        chosen = st.select_slider("Кадрды таңдау", options=list(range(len(frames))),
                                  format_func=lambda i: f"{frames[i][0]:.1f} сек")
        st.image(frames[chosen][1], caption=f"Талдаудан өткен кадр · {frames[chosen][0]:.1f} сек",
                 use_container_width=True)

with tab_results:
    records = st.session_state.get("records", [])
    st.markdown("#### Өлшеу нәтижелері")
    if records:
        df = pd.DataFrame(records)
        status_counts = df["status"].map(LABELS).value_counts().rename_axis("Күй").reset_index(name="Саны")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Су шығынының өзгерісі**")
            st.line_chart(df.set_index("t")[["q_m3s"]], height=260)
        with c2:
            st.markdown("**Өзен енінің өзгерісі**")
            st.line_chart(df.set_index("t")[["width_m"]], height=260)
        st.markdown("**Жағдай санаттары**")
        st.bar_chart(status_counts.set_index("Күй"), height=220)
        st.markdown("**Өлшеулер кестесі**")
        view_df = df.copy()
        view_df["status"] = view_df["status"].map(LABELS)
        st.dataframe(view_df, use_container_width=True, hide_index=True)
        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        geojson = {"type":"FeatureCollection","features":[]}
        for r in records:
            geojson["features"].append({
                "type":"Feature",
                "geometry":{"type":"Point","coordinates":[r["lon"],r["lat"]]},
                "properties":{k:v for k,v in r.items() if k not in ("lat","lon")}
            })
        b1,b2 = st.columns(2)
        with b1:
            st.download_button("⬇️ CSV есебін жүктеу", csv_bytes,
                               "syr_darya_report.csv", "text/csv",
                               use_container_width=True)
        with b2:
            st.download_button("⬇️ GeoJSON картасын жүктеу",
                               json.dumps(geojson, ensure_ascii=False, indent=2).encode("utf-8"),
                               "syr_darya_report.geojson", "application/geo+json",
                               use_container_width=True)
        st.markdown("#### Картадағы өлшеу нүктелері")
        render_map(records, st.session_state.get("region", "Қызылорда облысы"))
    else:
        st.info("Әзірге нәтиже жоқ. Видео талдау бөлімінде бейнені өңдеңіз.")

with tab_about:
    st.markdown("""
    ### Жобаның мақсаты
    Дроннан түсірілген бейне арқылы Сырдария өзенінің су бетін бақылауға арналған
    веб-платформа. Бұл нұсқа бастапқы desktop жобасындағы талдау ядросын пайдаланады.

    ### Талдау кезеңдері
    1. Видео кадрларын оқу және өлшемін бейімдеу.
    2. HSV түс кеңістігінде судың маскасын анықтау.
    3. Камера биіктігі мен көру бұрышы арқылы пиксель масштабын есептеу.
    4. Өзен енін, оптикалық ағын бойынша беткі жылдамдықты және жуық су шығынын бағалау.
    5. Еннің қалыпты мәнге қатынасы бойынша жағдайды жіктеу: **ЗАСУХА / НОРМА / ВНИМАНИЕ / ПАВОДОК**.
    6. GPS телеметриясымен өлшеу нүктелерін картаға түсіру және CSV/GeoJSON экспорттау.

    ### Маңызды шектеулер
    - Су сегментациясы бастапқы кодтағы HSV түс диапазонына негізделген, нейрондық желі емес.
    - Камера геометриясы, биіктік, орташа тереңдік және қалыпты өзен ені нәтижеге әсер етеді.
    - Су шығыны формуласы бастапқы жобадағы жуық коэффициенттерді қолданады.
    - Нәтижелер ғылыми/операциялық шешім қабылдау алдында далалық гидрологиялық өлшеулермен тексерілуі керек.
    """)
    st.caption("Карта деректері: OpenStreetMap өзен геометриясының кэші. Базалық карта: OpenStreetMap / CARTO.")
