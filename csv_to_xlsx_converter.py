import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========================= 사용자 설정 =========================
# CSV들이 들어있는 상위 폴더
INPUT_FOLDER = r"C:\Users\HOBEOM\OneDrive\바탕 화면\실험\260116\15um\10_6 300 0.33 20ul 20k 40ms"
# 변환+보정된 XLSX 저장 폴더(단일)
XLSX_FOLDER_NAME = "excel"

# 플롯 생성 여부 및 저장 폴더 (excel/plots)
MAKE_PLOTS = True
PLOTS_SUBFOLDER = "plots"

# ▷ 베이스라인 구간: 'first_n' | 'all_rows' | 'percentile'
BASELINE_MODE = "all_rows"
FIRST_N_ROWS = 1500      # 'first_n'일 때 사용 (초반 안정구간 길이로 조정)
PERCENTILE = 1.0         # 'percentile'일 때 사용(하위 1% 권장, 0.5~5 사이 튜닝)

# 채널 열 인덱스 (0=TIME, 1=CH1(SSC), 2=CH2(FSC))
TIME_COL = 0
SSC_COL  = 1
FSC_COL  = 2
# =============================================================


# ───────────────────────── 유틸 ─────────────────────────
def ensure_folder(path: str):
    os.makedirs(path, exist_ok=True)
    return path

def read_csv_fallback(csv_path: str) -> pd.DataFrame:
    """인코딩/구분자 자동 시도하여 CSV를 DataFrame으로 로드"""
    encodings = ["utf-8", "utf-8-sig", "cp949", "ISO-8859-1"]
    seps = [",", "\t", ";"]
    last_err = None
    for enc in encodings:
        for sep in seps:
            try:
                return pd.read_csv(csv_path, header=None, sep=sep, encoding=enc, engine="python")
            except Exception as e:
                last_err = e
                continue
    raise last_err if last_err else RuntimeError("CSV 읽기 실패")

def parse_if_single_text_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    어떤 장비/도구에서 저장된 CSV가 '한 열 안에 TIME,CH1,CH2...'가
    통째로 들어있는 경우가 있어 쉼표 기준으로 분리해줌.
    """
    if df.shape[1] == 1 and df[0].astype(str).str.contains(",").mean() > 0.5:
        return df[0].astype(str).str.split(",", expand=True)
    return df

def find_header_row(df: pd.DataFrame) -> int:
    """첫 열이 'TIME'인 헤더 행을 찾고, 없으면 14행 가정(Tektronix 기본형)"""
    for i in range(min(100, len(df))):
        if str(df.iloc[i, 0]).strip().upper() == "TIME":
            return i
    return 14

_num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

def _extract_first_float(x) -> float | None:
    """문자/수치 혼재 셀에서 첫 번째 실수 추출 (예: '1.00E-3 s/div' → 1.00E-3)"""
    if pd.isna(x):
        return None
    if isinstance(x, (int, float, np.number)):
        try:
            return float(x)
        except Exception:
            return None
    m = _num_re.search(str(x))
    return float(m.group()) if m else None

def _find_meta_value(df: pd.DataFrame, keys: list[str], search_rows=20, search_cols=6) -> float | None:
    """
    상단 메타 영역(기본 20행 × 6열)에서 특정 키워드가 포함된 행을 찾아
    같은 행의 다른 열들에서 숫자를 추출.
    """
    R = min(search_rows, len(df))
    C = min(search_cols, df.shape[1])
    for r in range(R):
        for c in range(C):
            s = str(df.iloc[r, c]).lower()
            if any(k.lower() in s for k in keys):
                # 같은 행의 다른 셀들에서 숫자 찾아보기(오른쪽 우선)
                for cc in list(range(c+1, C)) + list(range(0, c)):
                    val = _extract_first_float(df.iloc[r, cc])
                    if val is not None:
                        return val
    return None

def get_horizontal_scale_and_record_length(df: pd.DataFrame, hdr: int) -> tuple[float | None, int | None]:
    """
    Horizontal Scale (s/div), Record Length(샘플 개수) 추출 시도.
    - 메타에서 못 찾으면 예전 포맷처럼 df.loc[5,1]도 시도.
    - Record Length는 데이터 행 개수로도 대체 가능.
    """
    hscale = _find_meta_value(df, ["horizontal", "scale"])  # s/div일 것
    if hscale is None:
        hscale = _extract_first_float(df.iloc[5, 1]) if df.shape[1] > 1 and len(df) > 5 else None

    rec_len = _find_meta_value(df, ["record", "length"])
    if rec_len is not None:
        rec_len = int(rec_len) if rec_len > 0 else None

    # 데이터 행 수로 대체 가능
    npoints = len(df) - (hdr + 1)
    if (rec_len is None) or (rec_len <= 0):
        rec_len = int(npoints) if npoints > 0 else None

    return hscale, rec_len

def to_numeric_inplace(df: pd.DataFrame, row0: int, cols):
    for c in cols:
        if c < df.shape[1]:
            df.loc[row0:, c] = pd.to_numeric(df.loc[row0:, c], errors="coerce")

def choose_baseline_range(df: pd.DataFrame, hdr: int):
    """보정에 사용할 행 범위(r0, r1) 반환 (r1은 exclusive)"""
    first_data = hdr + 1
    last_data  = len(df)
    if BASELINE_MODE == "all_rows":
        return first_data, last_data
    if BASELINE_MODE == "first_n":
        return first_data, min(first_data + FIRST_N_ROWS, last_data)
    if BASELINE_MODE == "percentile":
        return first_data, last_data
    # 기본 폴백: first_n
    return first_data, min(first_data + FIRST_N_ROWS, last_data)

def zero_baseline_inplace(df: pd.DataFrame, col: int, r0: int, r1: int):
    """r0:r1 구간의 기준값(최솟값 혹은 퍼센타일)을 빼서 0점 이동"""
    s = pd.to_numeric(df.loc[r0:r1-1, col], errors="coerce")
    if BASELINE_MODE == "percentile":
        b = np.nanpercentile(s, PERCENTILE)
    else:
        b = np.nanmin(s)
    if pd.isna(b):
        return None
    df.loc[r0:r1-1, col] = s - b
    return float(b)

def build_time_axis_zero_based(hscale: float, rec_len: int, npoints: int) -> np.ndarray:
    """
    시간은 0 s부터 시작.
    총 시간 = hscale * 16
    시간 간격 dt = (hscale * 16) / Record Length
    → 샘플 인덱스 i에 대해 t[i] = i * dt  (길이 npoints에 맞춤)
    """
    T_total = hscale * 16.0
    dt = T_total / float(rec_len)
    t = np.arange(npoints, dtype=float) * dt
    return t

def plot_signal(time_s: np.ndarray, y: np.ndarray, title: str, ylabel: str, save_path: str):
    """단일 채널 플롯 저장 (그리드/스타일 최소화)"""
    plt.figure(figsize=(5, 4))
    plt.plot(time_s, y, linewidth=0.7, label=None)
    plt.xlabel("Time [S]")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ──────────────────────── 메인 루프 ────────────────────────
def convert_correct_and_plot_all(input_folder: str, xlsx_sub: str):
    out_dir = ensure_folder(os.path.join(input_folder, xlsx_sub))
    plots_dir = ensure_folder(os.path.join(out_dir, PLOTS_SUBFOLDER)) if MAKE_PLOTS else None
    csv_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".csv")]

    if not csv_files:
        print("ℹ️ 처리할 CSV가 없습니다.")
        return

    for fname in sorted(csv_files):
        csv_path = os.path.join(input_folder, fname)
        root, _ = os.path.splitext(fname)
        xlsx_path = os.path.join(out_dir, root + ".xlsx")

        try:
            # 1) CSV 읽기 (+ 1열 통문자면 쉼표 분리)
            df_raw = read_csv_fallback(csv_path)
            df = parse_if_single_text_column(df_raw.copy())

            # 2) 헤더/데이터 시작 위치 확인 및 숫자 변환
            hdr = find_header_row(df)
            data_start = hdr + 1
            to_numeric_inplace(df, data_start, cols=[SSC_COL, FSC_COL])

            # 3) 메타에서 Horizontal Scale, Record Length 추출
            hscale, rec_len = get_horizontal_scale_and_record_length(df, hdr)
            if (hscale is None) or (rec_len is None) or (rec_len <= 0):
                raise RuntimeError(f"메타 파싱 실패: Horizontal Scale={hscale}, Record Length={rec_len}")

            # 4) 시간축을 0부터 재계산해 덮어쓰기 (음수 시간 무시)
            npoints = len(df) - data_start
            time_axis = build_time_axis_zero_based(hscale, rec_len, npoints)
            # 헤더 셀은 'TIME'로 표기 (혹시 아니면 교체)
            df.iloc[hdr, TIME_COL] = "TIME"
            # 데이터부 시간 덮어쓰기
            df.loc[data_start:, TIME_COL] = time_axis


            # ★ 추가: FSC_COL의 마지막 10개 데이터를 전체 평균으로 대체
            if FSC_COL < df.shape[1]:
                fsc_vals = pd.to_numeric(df.loc[data_start:, FSC_COL], errors="coerce")
                overall_mean = fsc_vals.mean(skipna=True)
                n_replace = 10  # 항상 10개
                # 마지막 10개 데이터 인덱스
                df.loc[len(df) - n_replace:, FSC_COL] = overall_mean
                
            # 5) 보정 구간 선택 및 SSC/FSC 보정(최솟값 또는 퍼센타일)
            r0, r1 = choose_baseline_range(df, hdr)
            mins = {}
            if SSC_COL < df.shape[1]:
                mins["SSC(CH1)"] = zero_baseline_inplace(df, SSC_COL, r0, r1)
            if FSC_COL < df.shape[1]:
                mins["FSC(CH2)"] = zero_baseline_inplace(df, FSC_COL, r0, r1)
                
            # 6) 변환+보정 결과 XLSX 저장 → excel/ 아래
            df.to_excel(xlsx_path, index=False, header=False, engine="openpyxl")
            print(f"✅ 변환+보정 저장: {os.path.relpath(xlsx_path, input_folder)}")

            # 7) (선택) 플롯 저장: 방금 계산한 time_axis 사용
            if MAKE_PLOTS and npoints > 0:
                ssc = pd.to_numeric(df.loc[data_start:, SSC_COL], errors="coerce").to_numpy() if SSC_COL < df.shape[1] else None
                fsc = pd.to_numeric(df.loc[data_start:, FSC_COL], errors="coerce").to_numpy() if FSC_COL < df.shape[1] else None

                if (ssc is not None) and np.any(~np.isnan(ssc)):
                    plot_signal(time_axis, ssc,
                                title=f"{root} - SSC Raw Data Plot",
                                ylabel="SSC [V]",
                                
                                save_path=os.path.join(plots_dir, f"{root}_SSC.png"))
                if (fsc is not None) and np.any(~np.isnan(fsc)):
                    plot_signal(time_axis, fsc,
                                title=f"{root} - FSC Raw Data Plot",
                                ylabel="FSC [V]",
                               
                                save_path=os.path.join(plots_dir, f"{root}_FSC.png"))

        except Exception as e:
            print(f"❌ 실패: {fname} | {e}")

    print("\n🎉 모든 CSV 처리 완료")


if __name__ == "__main__":
    convert_correct_and_plot_all(INPUT_FOLDER, XLSX_FOLDER_NAME)
