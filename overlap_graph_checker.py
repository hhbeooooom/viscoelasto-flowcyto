import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 사용자 설정 (파일 경로 및 파라미터)
# ==========================================

# 분석할 엑셀 파일의 경로를 여기에 입력하세요.
target_file_path = r"C:\Users\HOBEOM\OneDrive\바탕 화면\실험\260116\9um\300 0.33 20ul 20k 40ms\4\excel\TEK00050.xlsx"

# 입자 크기 및 조건 설정 (기존 코드와 동일하게 설정)
particle_size = '10um_0.33_20ul_result'

# Threshold 설정 (기존 코드 값 유지)
fsc_thresholds = {
    '10um_0.32_20ul_1st' : (0.005, 0.03),
    '10um_0.32_20ul_result' : (0.007318, 0.014078),
    '10um_0.33_10ul_1st' : (0.002, 0.5),        #
    '10um_0.33_10ul_result' : (0.251, 0.371),
    '10um_0.33_20ul_1st' : (0.002, 0.03),
    '10um_0.33_20ul_result' : (0.002, 0.014),
    '6um_0.32_20ul_1st' : (0.0035, 0.5),
    '6um_0.32_20ul_result' : (0.003866, 0.013560),
    '6um_0.33_20ul_1st' : (0.002, 0.02),
    '6um_0.33_20ul_result' : (0.0025, 0.015),
    '3um_0.32_20ul_1st' : (0.0035, 0.02),     
    '3um_0.32_20ul_result' : (0.0035, 0.014538),
    '3um_0.33_20ul_1st' : (0.0008, 0.01),
    '3um_0.33_20ul_result' : (0.0008, 0.004),
    '3um_0.33_25ul_1st' : (0.001, 0.02),
    '3um_0.33_25ul_result' : (0.0009, 0.0021),
    '3um_0.33_15ul_1st' : (0.001, 0.02),
    '3um_0.33_15ul_result' : (0.0012, 0.0030),
    '3um_0.33_10ul_1st' : (0.0015, 0.02),
    '3um_0.33_10ul_result' : (0.0018, 0.0036),
    '1um' : (0, 0) 
}

ssc_thresholds = {
    '10um_0.32_20ul_1st' : (0.1, 0.5),
    '10um_0.32_20ul_result' : (0.201572, 0.303726),
    '10um_0.33_10ul_1st' : (0.005, 0.5),        #
    '10um_0.33_10ul_result' : (0.251, 0.371),
    '10um_0.33_20ul_1st' : (0.01, 0.5),
    '10um_0.33_20ul_result' : (0.1, 0.4),
    '6um_0.32_20ul_1st' : (0.007, 0.5),
    '6um_0.32_20ul_result' : (0.007, 0.06),
    '6um_0.33_20ul_1st' : (0.006, 0.5),
    '6um_0.33_20ul_result' : (0.012, 0.096),
    '3um_0.32_20ul_1st' : (0.001, 0.02),
    '3um_0.32_20ul_result' : (0.001, 0.004541), 
    '3um_0.33_20ul_1st' : (0.0015, 0.02),
    '3um_0.33_20ul_result' : (0.0021, 0.004),
    '3um_0.33_25ul_1st' : (0.0002, 0.02),
    '3um_0.33_25ul_result' : (0.0002, 0.0013),
    '3um_0.33_15ul_1st' : (0.0005, 0.02),
    '3um_0.33_15ul_result' : (0.0004, 0.0016),
    '3um_0.33_10ul_1st' : (0.0005, 0.02),
    '3um_0.33_10ul_result' : (0.0006, 0.0019),
    '1um' : (0, 0) 
}

# ==========================================
# 2. 분석 함수 정의
# ==========================================

def extract_groups(TFparameter):
    groups = []
    start = None
    for i, val in enumerate(TFparameter):
        if val and start is None:
            start = i
        elif not val and start is not None:
            groups.append((start, i-1))
            start = None
    if start is not None:
        groups.append((start, len(TFparameter) - 1))
    return groups

def filter_groups(TFparameter, min_length=0):
    return [(start, end) for start, end in TFparameter if (end - start + 1) >= min_length]

def merge_groups(groups, min_distance):
    if not groups:
        return []
    merged = [groups[0]]
    for g in groups[1:]:
        if g[0] - merged[-1][1] <= min_distance:
            merged[-1] = (merged[-1][0], g[1])
        else:
            merged.append(g)
    return merged

def overlap_check(fsc_groups, ssc_groups): 
    matched_pairs = []
    for f in fsc_groups:
        for s in ssc_groups:
            # 교차 검증 (겹치는지 확인)
            if f[1] >= s[0] and s[1] >= f[0]:
                matched_pairs.append((f, s))
    return matched_pairs

# ==========================================
# 3. 메인 실행 코드
# ==========================================

def main():
    print(f"파일 읽는 중: {target_file_path}")
    
    try:
        # 데이터 로드
        df = pd.read_excel(target_file_path, header=None)
        
        # 데이터 추출 (기존 코드 범위: 16~200015)
        fsc = df.loc[16:20015, 2].to_numpy(dtype=float)
        ssc = df.loc[16:20015, 1].to_numpy(dtype=float)
        horizontal_scale = float(df.loc[4, 1])
        sample_interval = float(df.loc[5, 1])
        time_axis = np.linspace(0, sample_interval * len(fsc), len(fsc))

        # 임계값 가져오기
        fsc_min, fsc_max = fsc_thresholds[particle_size]
        ssc_min, ssc_max = ssc_thresholds[particle_size]

        # FSC Delay 보정
        if horizontal_scale == 0.04:
            delay = 2
        elif horizontal_scale == 0.004:
            delay = 100
        else:
            delay = 0

        if delay > 0:
            if delay < len(fsc):
                fsc = np.concatenate([fsc[delay:], np.full(delay, np.nan)])
            else:
                fsc = np.full_like(fsc, np.nan)

        # 그룹화 최소 거리 설정
        if horizontal_scale == 0.04:
            min_distance = 3
        elif horizontal_scale == 0.004:
            min_distance = 30
        elif horizontal_scale == 0.001:
            min_distance = 100
        else:
            min_distance = 2

        # Peak 데이터 추출 (Boolean Mask)
        fsc_mask = (fsc >= fsc_min) & (fsc <= fsc_max)
        ssc_mask = (ssc >= ssc_min) & (ssc <= ssc_max)

        # 그룹화 진행
        fsc_extract = extract_groups(fsc_mask)
        ssc_extract = extract_groups(ssc_mask)

        # 필터링 및 병합
        fsc_filter = filter_groups(fsc_extract, min_length = 8)
        ssc_filter = filter_groups(ssc_extract, min_length = 8)

        fsc_groups = merge_groups(fsc_filter, min_distance)
        ssc_groups = merge_groups(ssc_filter, min_distance)

        # Overlap 확인 (반환값: 매칭된 쌍의 리스트)
        matched_pairs = overlap_check(fsc_groups, ssc_groups)
        
        # [수정 1] 그래프 표시용 좌표(Start, End) 추출
        # matched_pairs는 ((f_s, f_e), (s_s, s_e)) 형태이므로 이를 하나의 그리기 좌표로 변환해야 함
        final_overlapped_groups_graph = []
        for f_group, s_group in matched_pairs:
            f_start, f_end = f_group
            s_start, s_end = s_group
            
            # 두 구간을 모두 포함하는 합집합 범위 계산
            draw_start = min(f_start, s_start)
            draw_end = max(f_end, s_end)
            final_overlapped_groups_graph.append((draw_start, draw_end))

        # [수정 2] 변수명 수정 (overlapped_groups -> matched_pairs 또는 final_overlapped_groups_graph)
        print(f"분석 완료: 총 {len(final_overlapped_groups_graph)}개의 Overlap 구간이 검출되었습니다.")

        # --- 그래프 그리기 ---
        fig, ax = plt.subplots(2, 1, figsize=(6, 6), sharex=True)

        # FSC Graph
        ax[0].plot(time_axis, fsc, label="FSC", color='skyblue')
        ax[0].set_ylabel("FSC [V]", fontweight='bold')
        ax[0].tick_params(axis='both', labelsize=10, length=5)
        ax[0].legend(loc='upper right')
        ax[0].grid(False)

        # SSC Graph
        ax[1].plot(time_axis, ssc, label="FL", color='orangered')
        ax[1].set_ylabel("FL [V]", fontweight='bold')
        ax[1].set_xlabel("Time [S]", fontweight='bold')
        ax[1].tick_params(axis='both', labelsize=10, length=5)
        ax[1].legend(loc='upper right')
        ax[1].grid(False)

        # Overlap 구간 표시 (붉은 영역)
        # [수정 3] 계산된 그래프용 좌표 리스트를 순회
        for (start, end) in final_overlapped_groups_graph:
            if start >= 0 and end < len(time_axis):
                t_start = time_axis[start]
                t_end = time_axis[end]
                for a in ax:
                    a.axvspan(t_start, t_end, color='red', alpha=0.3)

        fig.suptitle(f"Overlapped FSC/SSC Graph\nFile: {os.path.basename(target_file_path)}", fontweight='bold')
        plt.tight_layout()
        
        # 그래프 띄우기
        print("그래프를 출력합니다...")
        plt.show()

    except FileNotFoundError:
        print("오류: 파일을 찾을 수 없습니다. 경로를 확인해주세요.")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"오류 발생: {e}")

if __name__ == "__main__":
    main()
