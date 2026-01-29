import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde
from matplotlib.ticker import LogLocator, AutoMinorLocator

# --- 변수 설정 ---
fsc_delay_factor = 0
percentile = 50

overlap_count = []
fsc_groupMax_values = []
ssc_groupMax_values = []
error_results =[]

label_fontsize = 14
tick_fontsize = 12
#title_fontsize = 16

# 임계값 딕셔너리
fsc_thresholds = {
    '9um_0.33_20ul_1st' : (0.002, 0.1),    
    '9um_0.33_20ul_result' : (0.007, 0.021),
    
    '10um_0.32_20ul_1st' : (0.005, 0.03),
    '10um_0.32_20ul_result' : (0.007318, 0.014078),
     
    '10um_0.33_20ul_1st' : (0.002, 0.03),    
    '10um_0.33_20ul_result' : (0.005, 0.014),

    '10um_0.33_detect_1st' : (0.0025, 0.03),   ##
    '10um_0.33_detect_result' : (0.006, 0.025),  ##

    '10um_10M_detect_1st' : (0.0065, 0.5),   ##
    '10um_10M_detect_result' : (0.0065, 0.1),  ##
    
    '6um_0.32_20ul_1st' : (0.0035, 0.5),
    '6um_0.32_20ul_result' : (0.003866, 0.013560),
    
    '6um_0.33_20ul_1st' : (0.0025, 0.02),         
    '6um_0.33_20ul_result' : (0.0025, 0.015),

    '6um_0.33_detect_1st' : (0.0025, 0.02),  ##
    '6um_0.33_detect_result' : (0.0025, 0.012), ##

    '6um_10M_detect_1st' : (0.0065, 0.5),   ##
    '6um_10M_detect_result' : (0.0065, 0.1),  ##
    
    '3um_0.32_20ul_1st' : (0.0035, 0.02),      
    '3um_0.32_20ul_result' : (0.0035, 0.014538),
    
    '3um_0.33_20ul_1st' : (0.0008, 0.01), 
    '3um_0.33_20ul_result' : (0.0008, 0.004),

    '3um_0.33_detect_1st' : (0.0025, 0.01),   ##
    '3um_0.33_detect_result' : (0.0025, 0.0065),    ##

    '3um_10M_detect_1st' : (0.0008, 0.01),   ##
    '3um_10M_detect_result' : (0.0008, 0.004),  ##
    
    '3um_0.33_25ul_1st' : (0.001, 0.02),
    '3um_0.33_25ul_result' : (0.0009, 0.0021),

    '3um_0.33_15ul_1st' : (0.001, 0.02),
    '3um_0.33_15ul_result' : (0.0012, 0.0030),
    
    '3um_0.33_10ul_1st' : (0.0015, 0.02),
    '3um_0.33_10ul_result' : (0.0018, 0.0036),

    '1um_0.33_detect_1st' : (0.0008, 0.01),   ##
    '1um_0.33_detect_result' : (0.0008, 0.004),    ##
    
    '1um' : (0, 0) 
}

ssc_thresholds = {
    '9um_0.33_20ul_1st' : (0.002, 0.5),    
    '9um_0.33_20ul_result' : (0.019, 0.12),
    
    '10um_0.32_20ul_1st' : (0.1, 0.5),
    '10um_0.32_20ul_result' : (0.201572, 0.303726),
    
    '10um_0.33_20ul_1st' : (0.1, 0.5),         
    '10um_0.33_20ul_result' : (0.251, 0.371),

    '10um_0.33_detect_1st' : (0.005, 0.5),   ##
    '10um_0.33_detect_result' : (0.005, 0.2),  ##

    '10um_10M_detect_1st' : (0.0125, 0.5),   ##
    '10um_10M_detect_result' : (0.0125, 0.4),  ##
    
    '6um_0.32_20ul_1st' : (0.007, 0.5),
    '6um_0.32_20ul_result' : (0.007, 0.06),
    
    '6um_0.33_20ul_1st' : (0.006, 0.5),     
    '6um_0.33_20ul_result' : (0.012, 0.096),

    '6um_0.33_detect_1st' : (0.004, 0.1),   ##
    '6um_0.33_detect_result' : (0.005, 0.085),  ##

    '6um_10M_detect_1st' : (0.0045, 0.2),   ##
    '6um_10M_detect_result' : (0.0045, 0.1),  ##
    
    '3um_0.32_20ul_1st' : (0.001, 0.02),
    '3um_0.32_20ul_result' : (0.001, 0.004541), 
    
    '3um_0.33_20ul_1st' : (0.0015, 0.02),           
    '3um_0.33_20ul_result' : (0.0021, 0.004),

    '3um_0.33_detect_1st' : (0.002, 0.01),   ##
    '3um_0.33_detect_result' : (0.0023, 0.004),  ##

    '3um_10M_detect_1st' : (0.0008, 0.01),   ##
    '3um_10M_detect_result' : (0.0008, 0.0045),  ##
    
    '3um_0.33_25ul_1st' : (0.0002, 0.02),
    '3um_0.33_25ul_result' : (0.0002, 0.0013),

    '3um_0.33_15ul_1st' : (0.0005, 0.02),
    '3um_0.33_15ul_result' : (0.0004, 0.0016),
    
    '3um_0.33_10ul_1st' : (0.0005, 0.02),
    '3um_0.33_10ul_result' : (0.0006, 0.0019),

    '1um_0.33_detect_1st' : (0.0008, 0.01),   ##
    '1um_0.33_detect_result' : (0.0008, 0.004),    ##
    
    '1um' : (0, 0) 
}

# Key 설정
particle_size = '9um_0.33_20ul_1st'
result_key = particle_size.replace('_1st', '_result')

# 1차 필터링 임계값
fsc_1st_min, fsc_1st_max = fsc_thresholds[particle_size]
ssc_1st_min, ssc_1st_max = ssc_thresholds[particle_size]

# 2차 필터링 임계값
fsc_res_min, fsc_res_max = fsc_thresholds[result_key]
ssc_res_min, ssc_res_max = ssc_thresholds[result_key]

# --- 경로 설정 ---
input_folder = r"C:\Users\HOBEOM\OneDrive\바탕 화면\실험\260116\9um\300 0.33 20ul 20k 40ms\1\excel"
results_folder = os.path.join(input_folder,"results")
os.makedirs(results_folder, exist_ok = True)
overlap_graph_folder = os.path.join(input_folder, "overlap graph")
os.makedirs(overlap_graph_folder, exist_ok=True)

all_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".xlsx")]
all_files.sort()

# --- 그룹화 함수 ---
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

def filter_groups(TFparameter, min_length = 0): 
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

# [수정됨] 겹치는 시간 구간 대신, 매칭된 '그룹 쌍(Pair)'을 반환하도록 변경
def overlap_check(fsc_groups, ssc_groups): 
    matched_pairs = []
    for f in fsc_groups:
        for s in ssc_groups:
            # 교차 검증 (겹치는지 확인)
            if f[1] >= s[0] and s[1] >= f[0]:
                # 겹친다면, 해당 그룹 튜플 자체를 쌍으로 저장
                matched_pairs.append((f, s))
    return matched_pairs
    
# --- 파일별 반복 구간 ---
for fname in all_files:
    file_path = os.path.join(input_folder, fname)
    try:
        df = pd.read_excel(file_path, header = None)
        fsc = df.loc[16:200015, 2].to_numpy(dtype=float)
        ssc = df.loc[16:200015, 1].to_numpy(dtype=float)
        horizontal_scale = float(df.loc[5,1])
        time_axis = np.linspace(0, horizontal_scale * len(fsc), len(fsc))

        # --- fsc delay 보정 ---
        delay = int(fsc_delay_factor)
        if delay > 0:
            if delay < len(fsc):
                fsc = np.concatenate([fsc[delay:], np.full(delay, np.nan)])
            else:
                fsc = np.full_like(fsc, np.nan)

        # --- 그룹화 최소 거리 설정 ---
        if horizontal_scale == 0.04:
            min_distance = 4
        else:
            min_distance = 100

        # ==========================================================
        # 1차 처리: '_1st' 임계값으로 데이터 추출 및 Overlap 감지
        # ==========================================================
        
        fsc_mask = (fsc >= fsc_1st_min) & (fsc <= fsc_1st_max)
        ssc_mask = (ssc >= ssc_1st_min) & (ssc <= ssc_1st_max)

        fsc_extract = extract_groups(fsc_mask)
        ssc_extract = extract_groups(ssc_mask)

        fsc_filter = filter_groups(fsc_extract, min_length = 1)
        fsc_groups = merge_groups(fsc_filter, min_distance)
        ssc_groups = merge_groups(ssc_extract, min_distance)

        # [수정됨] Overlap 확인 (매칭된 그룹 쌍 리스트 반환)
        # matched_pairs 구조: [ ((f_start, f_end), (s_start, s_end)), ... ]
        matched_pairs = overlap_check(fsc_groups, ssc_groups)
        
        # ==========================================================
        # 2차 처리: 독립적인 그룹 범위에서 Max값 추출 및 필터링
        # ==========================================================
        
        final_fsc_values = []
        final_ssc_values = []
        final_overlapped_groups_graph = [] # 그래프 표시용 좌표 (Union 범위)

        for f_group, s_group in matched_pairs:
            # [핵심 수정] 각자의 그룹 좌표를 독립적으로 사용
            f_start, f_end = f_group
            s_start, s_end = s_group
            
            # 각자의 전체 구간 슬라이싱 (잘리는 부분 없음)
            fsc_slice = fsc[f_start : f_end + 1]
            ssc_slice = ssc[s_start : s_end + 1]
            
            # 각 구간 내에서의 유효성 검사 (Max값 찾기용)
            # 주의: 각 슬라이스 내에서 1st 조건에 맞는 픽셀만 고려
            fsc_mask_slice = (fsc_slice >= fsc_1st_min) & (fsc_slice <= fsc_1st_max)
            ssc_mask_slice = (ssc_slice >= ssc_1st_min) & (ssc_slice <= ssc_1st_max)
            
            if np.any(fsc_mask_slice) and np.any(ssc_mask_slice):
                # 각각의 독립된 구간에서 Max 추출
                current_fsc_max = np.max(fsc_slice[fsc_mask_slice])
                current_ssc_max = np.max(ssc_slice[ssc_mask_slice])
                
                # 2차 필터링 (Result 조건 확인)
                is_fsc_valid = (current_fsc_max >= fsc_res_min) and (current_fsc_max <= fsc_res_max)
                is_ssc_valid = (current_ssc_max >= ssc_res_min) and (current_ssc_max <= ssc_res_max)
                
                if is_fsc_valid and is_ssc_valid:
                    final_fsc_values.append(current_fsc_max)
                    final_ssc_values.append(current_ssc_max)
                    
                    # 그래프용: 시각적 편의를 위해 두 구간의 '합집합' 범위 계산
                    # (가장 빠른 시작점 ~ 가장 늦은 끝점)
                    draw_start = min(f_start, s_start)
                    draw_end = max(f_end, s_end)
                    final_overlapped_groups_graph.append((draw_start, draw_end))

        current_overlap_count = len(final_overlapped_groups_graph)
        
        # --- overlap graph 그래프 그리기 ---
        fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex = True)

        ax[0].plot(time_axis, fsc, label="FSC", color='skyblue')
        ax[0].tick_params(axis='both', labelsize=10, length=5)
        ax[0].set_ylabel("FSC [V]", fontweight='bold')
        ax[0].grid(False)

        ax[1].plot(time_axis, ssc, label="SSC", color='orangered')
        ax[1].tick_params(axis='both', labelsize=10, length=5)
        ax[1].set_ylabel("SSC [V]", fontweight='bold')
        ax[1].set_xlabel("Time [S]", fontweight='bold')
        ax[1].grid(False)

        # [수정됨] 최종 통과된 쌍들의 합집합 구간을 표시
        for (start, end) in final_overlapped_groups_graph:
            if start >= 0 and end < len(time_axis): 
                t_start = time_axis[start]
                t_end = time_axis[end]
                for a in ax:
                    a.axvspan(t_start, t_end, color='red', alpha=0.3)

        fig.suptitle(f"Overlapped FSC/SSC Graph (Filtered)")
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        save_path = os.path.join(overlap_graph_folder, fname.replace('.xlsx', '_overlap_graph.png'))
        plt.savefig(save_path, dpi = 300)
        plt.close(fig)

        # --- 추출 값 저장 ---
        fsc_groupMax_values.append(final_fsc_values)
        ssc_groupMax_values.append(final_ssc_values)
        overlap_count.append(current_overlap_count)
        
        print(f"처리 완료: {fname} (1차 감지: {len(matched_pairs)} -> 2차 필터링 후: {current_overlap_count})")

    except Exception as e:
        error_results.append({'Filename' : fname, 'Error' : str(e)})
        fsc_groupMax_values.append([])
        ssc_groupMax_values.append([])
        overlap_count.append(0)
        print(f"파일 처리 오류 : {fname} - {e}")

# --- 결과 저장 (이하 코드는 동일) ---
fsc_df = pd.DataFrame.from_dict({f: v for f, v in zip(all_files, fsc_groupMax_values)}, orient='index').transpose()
fsc_df.to_excel(os.path.join(results_folder, 'fsc_group_overlap.xlsx'), index=False)
fsc_flat = [value for sublist in fsc_groupMax_values for value in sublist]
fsc_result_df = pd.DataFrame(fsc_flat, columns=['fsc_values'])
fsc_result_df.to_excel(os.path.join(results_folder,'fsc_group_overlap_result.xlsx'), index=False)

ssc_df = pd.DataFrame.from_dict({f: v for f, v in zip(all_files, ssc_groupMax_values)}, orient='index').transpose()
ssc_df.to_excel(os.path.join(results_folder, 'ssc_group_overlap.xlsx'), index=False)
ssc_flat = [value for sublist in ssc_groupMax_values for value in sublist]
ssc_result_df = pd.DataFrame(ssc_flat, columns=['ssc_values'])
ssc_result_df.to_excel(os.path.join(results_folder, 'ssc_group_overlap_result.xlsx'), index=False)

count_df = pd.DataFrame({'Filename': all_files, 'Overlap_Count': overlap_count})
count_df.to_excel(os.path.join(results_folder, 'group_overlap_counts.xlsx'), index=False)
print("그룹 max 추출 및 overlap 개수 엑셀에 저장됨")

# --- 밀도 기반 scatter plot 및 히스토그램 작성 ---
if not fsc_flat or not ssc_flat:
    print("처리된 데이터가 없어 Scatter Plot을 생성할 수 없습니다.")
else:
    fsc_values_plot = np.array(fsc_flat)
    ssc_values_plot = np.array(ssc_flat)

    min_len = min(len(fsc_values_plot), len(ssc_values_plot))
    fsc_values_plot = fsc_values_plot[:min_len]
    ssc_values_plot = ssc_values_plot[:min_len]

    if min_len == 0:
        print("유효한 (FSC, SSC) 쌍 데이터가 없어 Scatter Plot을 생성할 수 없습니다.")
    else:
        xy = np.vstack([fsc_values_plot, ssc_values_plot])
        kde = gaussian_kde(xy)
        kde_values = kde(xy)

        threshold = np.percentile(kde_values, 100 - percentile)
        mask = kde_values >= threshold

        fsc_focus = fsc_values_plot[mask]
        ssc_focus = ssc_values_plot[mask]

        plt.figure(figsize = (6,6))
        sc = plt.scatter(fsc_values_plot, ssc_values_plot, c=kde_values, s=2, cmap='viridis', alpha=0.7)
        
        ax = plt.gca() 
        # [수정] 오타 수정: tick_fonsize -> tick_fontsize
        ax.tick_params(axis='both', labelsize=tick_fontsize, length=5)
        
        plt.xlabel("FSC [V]", fontweight='bold', fontsize = label_fontsize) 
        plt.xlim(0.0, 0.03)
        # 10M
        #plt.xlim(0.0, 0.2)

        plt.ylabel("SSC [V]", fontweight='bold', fontsize = label_fontsize) 
        plt.ylim(0.0001, 10000)
        plt.yscale('log')

        # [수정] 오타 수정: fonsize -> fontsize
        #plt.title(f"FSC/SSC Scatter Plot", fontweight='bold', fontsize = title_fontsize)
        plt.tight_layout()

        scatter_path = os.path.join(results_folder, f"{particle_size}_fsc_ssc_overlap_scatter.png")
        plt.savefig(scatter_path, dpi=300)
        plt.close()
        print("KDE scatter plot 저장 완료")

        # --- 히스토그램 작성 ---
        mean_fsc = fsc_values_plot.mean()
        mean_ssc = ssc_values_plot.mean()
        std_fsc = fsc_values_plot.std(ddof=1)
        std_ssc = ssc_values_plot.std(ddof=1)
        cv_fsc = std_fsc / mean_fsc
        cv_ssc = std_ssc / mean_ssc

        fsc_x_min = 0
        fsc_x_max = 0.03
        # 10M
        #fsc_x_max = 0.2
        fsc_tick_interval = 0.04
        fsc_bins_per_interval = 10
        fsc_bins = fsc_tick_interval/fsc_bins_per_interval
        fsc_bins_array = np.arange(fsc_x_min, fsc_x_max + fsc_bins, fsc_bins)
        fsc_ticks_array = np.arange(fsc_x_min, fsc_x_max + fsc_tick_interval, fsc_tick_interval)
        
        plt.figure(figsize = (6,6))
        plt.hist(fsc_values_plot, bins = fsc_bins_array, color = 'skyblue', edgecolor = 'black', alpha = 0.7, label = None)
        
        ax = plt.gca()
        ax.tick_params(axis='both', labelsize=tick_fontsize, length=5)
        
        #plt.title(f"FSC Histogram", fontweight='bold', fontsize = title_fontsize)
        plt.xlabel('FSC [V]', fontweight='bold', fontsize = label_fontsize)
        plt.ylabel('Count [N]', fontweight='bold', fontsize = label_fontsize)
        plt.xlim(fsc_x_min, fsc_x_max)
        plt.xticks(fsc_ticks_array)
        
        plt.grid(False)
        plt.tight_layout()

        output_path = os.path.join(results_folder, f"{particle_size}_fsc_overlap_histogram.png")
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"그래프 저장 완료 : {output_path}")
        print(f"✅ FSC Mean: {mean_fsc:.5f}")
        print(f"✅ 변동계수(CV): {cv_fsc:.2%}")

        ssc_x_min = 0
        ssc_x_min = 0
        if '3um' in particle_size:
            ssc_x_max = 0.01
            ssc_tick_interval = 0.002
        elif '6um' in particle_size:
            ssc_x_max = 0.3
            ssc_tick_interval = 0.06
        elif '10um' in particle_size:
            ssc_x_max = 0.5
            ssc_tick_interval = 0.1
        else:
            ssc_x_max = 0.1
            ssc_tick_interval = 0.02
        ssc_bins_per_interval = 10
        ssc_bins = ssc_tick_interval/ssc_bins_per_interval
        ssc_bins_array = np.arange(ssc_x_min, ssc_x_max + ssc_bins, ssc_bins)
        ssc_ticks_array = np.arange(ssc_x_min, ssc_x_max + 0.0001, ssc_tick_interval)
        
        plt.figure(figsize = (6,6))
        plt.hist(ssc_values_plot, bins = ssc_bins_array, color = 'orangered', edgecolor = 'black', alpha = 0.7, label = None)
        
        ax = plt.gca()
        # [수정] 문법 오류 및 오타 수정: fontsize(정의안됨) -> tick_fontsize, 위치 인자 제거
        ax.tick_params(axis='both', labelsize=tick_fontsize, length=5)
        
        #plt.title(f"SSC Histogram", fontweight='bold', fontsize = title_fontsize)
        plt.xlabel('SSC [V]', fontweight='bold', fontsize = label_fontsize)
        plt.ylabel('Count [N]', fontweight='bold', fontsize = label_fontsize)
        plt.xlim(ssc_x_min, ssc_x_max)
        plt.xticks(ssc_ticks_array)
        
        plt.grid(False)
        plt.tight_layout()

        output_path = os.path.join(results_folder, f"{particle_size}_ssc_overlap_histogram.png")
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"그래프 저장 완료 : {output_path}")
        print(f"✅ SSC Mean: {mean_ssc:.5f}")
        print(f"✅ 변동계수(CV): {cv_ssc:.2%}")

        # --- seaborn plot 작성 ---
        sns.set_style("white")
        g = sns.jointplot(x=fsc_values_plot, y=ssc_values_plot, kind="kde",
                            color="darkorchid", alpha=0, height=6, ratio=5)
        
        sns.kdeplot(x=fsc_values_plot, ax=g.ax_marg_x, color="darkorchid",fill=True, alpha=0.8, linewidth=0.5)
        sns.kdeplot(y=ssc_values_plot, ax=g.ax_marg_y, color="darkorchid",fill=True, alpha=0.8, linewidth=0.5)
        sc = g.ax_joint.scatter(fsc_values_plot, ssc_values_plot,
                                c=kde_values, cmap='viridis', s=2, alpha=0.7)
        
        g.set_axis_labels("FSC [V]", "SSC [V]", fontweight='bold', fontsize = label_fontsize)
        g.fig.suptitle(None)
        
        g.ax_joint.set_xlim(0.0, 0.03)
        # 10M
        #g.ax_joint.set_xlim(0.0, 0.2)
        g.ax_joint.set_ylim(0.00001, 10000)
        g.ax_joint.set_yscale('log')
        
        g.fig.tight_layout()
        
        jointplot_path = os.path.join(results_folder, f"{particle_size}_fsc_ssc_joint.png")
        plt.savefig(jointplot_path, dpi=300)
        plt.close()
        print("seaborn jointPlot 저장 완료")
