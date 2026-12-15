import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

# ── 페이지 설정 ──────────────────────────────
st.set_page_config(page_title="하트 체크", page_icon="🫀", layout="wide")


# ── 모델 불러오기 (처음 한 번만) ──────────────
@st.cache_resource
def load_models():
    model = keras.models.load_model("heart_model.keras")
    scaler = joblib.load("scaler.pkl")
    xray = keras.models.load_model("xray_model.keras")
    return model, scaler, xray


heart_model, heart_scaler, xray_model = load_models()


# ── 예측 함수 (2단계와 같음) ──────────────────
# 열 순서: age, sex, cp, trestbps, chol, fbs, restecg,
#          thalach, exang, oldpeak, slope, ca, thal
def predict(*values):
    """검사 수치 13개 → 심장질환 확률(0~1)"""
    x = heart_scaler.transform([values])
    return float(heart_model.predict(x, verbose=0)[0][0])


def preprocess(img):
    """X-ray 사진 → 96×96 · 3채널 · 0~1, 모양 (1, 96, 96, 3)"""
    gray = ImageOps.exif_transpose(img).convert("L")
    gray = ImageOps.fit(gray, (64, 64), Image.BICUBIC)      # 학습 사진과 같은 64×64
    gray = gray.resize((96, 96), Image.BILINEAR)
    x = np.asarray(gray, dtype="float32") / 255.0
    return np.repeat(x[..., np.newaxis], 3, axis=-1)[np.newaxis]


def predict_xray(img):
    """흉부 X-ray 1장 → 심장비대 확률(0~1)"""
    return float(xray_model.predict(preprocess(img), verbose=0)[0][0])


def xray_problem(img):
    """X-ray로 볼 수 없는 사진이면 이유를, 괜찮으면 None을 돌려줌 (안전장치 ③)"""
    if min(img.size) < 64:
        return "사진이 너무 작습니다. 가로·세로 64픽셀 이상인 사진을 올려주세요."
    a = np.asarray(img.convert("RGB").resize((128, 128))).astype(int)
    if max(np.abs(a[..., 0] - a[..., 1]).mean(), np.abs(a[..., 1] - a[..., 2]).mean()) >= 12:
        return "흉부 X-ray(흑백) 사진만 올려주세요. 컬러 사진은 판독하지 않습니다."
    if a.std() < 15:
        return "사진에 내용이 거의 없습니다. 흉부 X-ray 사진인지 다시 확인하세요."
    return None


# ── 위험 단계 (기획서 기준) ────────────────────
# 낮음: 40% 미만 / 애매: 40~60% / 높음: 60% 초과
def risk_level(pct):
    """위험도(%) → (단계 이름, 색 상자, 안내 문구)"""
    if pct < 40:
        return "낮음", st.success, "현재 검사 수치로는 심장질환 위험도가 낮습니다."
    if pct <= 60:
        return "애매", st.warning, "판단이 애매한 구간입니다. 재검사나 의사 상담을 권장합니다."
    return "높음", st.error, "진료 전에 의사에게 이 환자를 먼저 알려주세요."


def xray_level(pct):
    """심장비대 확률(%) → (판독 결과, 색 상자, 안내 문구)"""
    if pct < 40:
        return "심장비대 가능성 낮음", st.success, "이 사진에서는 심장비대 가능성이 낮게 나왔습니다."
    if pct <= 60:
        return "판독 보류", st.warning, "판단이 애매한 구간입니다. 재촬영이나 의사 판독을 권장합니다."
    return "심장비대 의심", st.error, "진료 전에 의사에게 이 사진을 먼저 보여주세요."


# ── 선택형 항목: 화면에 보일 글자 ↔ 모델에 넣을 코드 ──
SEX = {1: "남성", 0: "여성"}
CP = {1: "전형적 협심증", 2: "비전형적 협심증", 3: "비협심증성 통증", 4: "무증상"}
FBS = {0: "120 mg/dL 이하", 1: "120 mg/dL 초과"}
RESTECG = {0: "정상", 1: "ST-T 이상", 2: "좌심실 비대"}
EXANG = {0: "없음", 1: "있음"}
SLOPE = {1: "상승", 2: "평탄", 3: "하강"}
CA = {0: "0개", 1: "1개", 2: "2개", 3: "3개"}
THAL = {3: "정상", 6: "고정 결손", 7: "가역적 결손"}

# 숫자 입력칸 범위 (학습 데이터 범위 = 기획서)
RANGES = {
    "나이": (29, 77),
    "안정 시 혈압": (94, 200),
    "콜레스테롤": (126, 564),
    "최대 심박수": (71, 202),
    "ST 하강": (0.0, 6.2),
}


def choice(label, options, default):
    """코드값 목록을 한글로 보여 주고, 고른 코드값을 돌려줌"""
    keys = list(options.keys())
    return st.selectbox(label, keys, index=keys.index(default),
                        format_func=lambda k: options[k])


def number(label, key, default, step=1, fmt=None):
    """숫자 입력칸 만들기 (허용 범위는 칸 이름 옆에 표시)

    min_value/max_value를 넣으면 범위 밖 숫자가 앱에 전달되지 않고
    직전 값으로 계산되므로, 범위는 아래 안전장치 ③에서 직접 검사한다.
    """
    lo, hi = RANGES[key]
    return st.number_input(f"{label} · {lo} ~ {hi}", value=default,
                           step=step, format=fmt)


# ── 화면: 제목 + 참고용 안내 (안전장치 ②: 항상 표시) ──
st.title("🫀 하트 체크")
st.write("검사 수치 13개와 흉부 X-ray로 심장 상태를 확인하는 외래 진료 보조 앱")
st.caption("⚠️ 수업용 시제품입니다. 이 결과는 진단이 아닌 참고용입니다. 최종 판단은 의사가 합니다.")

# ── 화면: 왼쪽 사이드바 입력 13개 (안전장치 ③: 범위 제한) ──
# 기본값 = 2단계 시험값 ② (위험도 약 43%)
with st.sidebar:
    st.header("환자 검사 수치 (심장질환 위험도 탭)")

    st.subheader("기본 정보")
    age = number("나이 (세)", "나이", 54)
    sex = choice("성별", SEX, 1)

    st.subheader("증상 · 혈액 검사")
    cp = choice("가슴 통증 유형", CP, 3)
    trestbps = number("안정 시 혈압 (mmHg)", "안정 시 혈압", 150)
    chol = number("콜레스테롤 (mg/dL)", "콜레스테롤", 232)
    fbs = choice("공복 혈당", FBS, 0)

    st.subheader("심전도 · 운동부하검사")
    restecg = choice("안정 시 심전도", RESTECG, 2)
    thalach = number("최대 심박수 (회/분)", "최대 심박수", 165)
    exang = choice("운동 유발 협심증", EXANG, 0)
    oldpeak = number("ST 하강 (mm)", "ST 하강", 1.6, step=0.1, fmt="%.1f")
    slope = choice("ST 기울기", SLOPE, 1)

    st.subheader("영상 검사")
    ca = choice("주요 혈관 수 (형광 투시)", CA, 0)
    thal = choice("탈륨 검사 결과", THAL, 7)

    run = st.button("위험도 계산", type="primary")

# ── 탭 ①: 심장질환 위험도 (표 데이터 · DNN) ──────
def show_heart():
    inputs = (age, sex, cp, trestbps, chol, fbs, restecg,
              thalach, exang, round(oldpeak, 1), slope, ca, thal)
    if run:
        st.session_state["calculated"] = inputs
    # 값을 바꾸면 이전 결과를 지우고, X-ray 탭을 쓰는 동안에는 결과를 유지
    if st.session_state.get("calculated") != inputs:
        st.info("왼쪽에 검사 수치를 넣고 [위험도 계산]을 누르세요.")
        return

    # 안전장치 ③: 범위를 벗어나면 예측하지 않고 멈춤
    numbers = {"나이": age, "안정 시 혈압": trestbps, "콜레스테롤": chol,
               "최대 심박수": thalach, "ST 하강": round(oldpeak, 1)}
    bad = [f"{k} {v} (허용 범위 {RANGES[k][0]} ~ {RANGES[k][1]})"
           for k, v in numbers.items() if not RANGES[k][0] <= v <= RANGES[k][1]]
    if bad:
        st.error(f"입력값을 다시 확인하세요: {', '.join(bad)}")
        return

    p = predict(*inputs)           # 학습할 때와 같은 순서
    pct = round(p * 100, 1)        # 화면 숫자와 단계 기준을 똑같이 맞춤
    level, box, message = risk_level(pct)
    col1, col2 = st.columns([1, 2])
    col1.metric("심장질환 위험도", f"{pct:.1f}%")
    with col2:
        box(f"위험 단계: **{level}**")
        if level != "낮음":
            box(message)           # 안전장치 ①: 애매 → 재검사 권장
        else:
            st.write(message)
    st.progress(p, text=f"위험도 {pct:.1f}%  (낮음 < 40% ≤ 애매 ≤ 60% < 높음)")


# ── 탭 ②: 흉부 X-ray 심장비대 판독 (이미지 · CNN) ──
def show_xray():
    st.write("성인의 정면 흉부 X-ray 사진 1장을 올리면 심장비대(심장이 커진 상태) 가능성을 보여 줍니다.")
    up = st.file_uploader("흉부 X-ray 사진 (PNG · JPG)", type=["png", "jpg", "jpeg"])
    if up is None:
        st.info("X-ray 사진을 올리면 바로 판독합니다.")
        return
    try:
        img = Image.open(up)
        img.load()
    except Exception:
        st.error("사진을 열 수 없습니다. 다른 PNG · JPG 파일을 올려주세요.")
        return

    col1, col2 = st.columns([1, 2])
    col1.image(img, caption="올린 사진", width="stretch")   # 칸 너비에 맞춤
    with col2:
        problem = xray_problem(img)          # 안전장치 ③
        if problem:
            st.error(problem)
            return
        p = predict_xray(img)
        pct = round(p * 100, 1)
        result, box, message = xray_level(pct)
        st.metric("심장비대 확률", f"{pct:.1f}%")
        box(f"판독 결과: **{result}**")
        box(message)
        st.progress(p, text=f"확률 {pct:.1f}%  (낮음 < 40% ≤ 판독 보류 ≤ 60% < 의심)")


tab1, tab2 = st.tabs(["심장질환 위험도", "흉부 X-ray 판독"])
with tab1:
    show_heart()
with tab2:
    show_xray()
