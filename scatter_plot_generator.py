import os
import glob
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.ticker import LogLocator, ScalarFormatter

# =============================================================================
# 1. 설정 (경로 및 스타일)
# =============================================================================

# [입력] 결과 엑셀 파일들이 위치한 폴더 경로
input_folder = r"C:\Users\HOBEOM\OneDrive\바탕 화면\실험 데이터 정리\실험 데이터\31.3kSs 정리 파일\6um 20ul\2차 필터링 결과"

# [출력] 그래프 저장 폴더
output_folder = os.path.join(input_folder, "plots")
os.makedirs(output_folder, exist_ok=True)

# 그래프 스타일 설정
label_fontsize = 14
tick_fontsize = 12
title_fontsize = 16

# [수정] X축, Y축 범위
# Y축(Log) 최대값은 0보다 커야 하므로 10으로 설정 (데이터에 맞게 조절 가능)
X_LIMIT = (0.0, 0.03)      # FSC
Y_LIMIT = (0.0001, 10)     # SSC/FL (Log Scale)

# =============================================================================
# 2. 함수 정의
# =============================================================================

def draw_plots(fsc_data, ssc_data, file_suffix):
    """
    FSC, SSC 데이터를 받아 Scatter Plot과 Joint Plot을 생성하고 저장하는 함수
    """
    
    # 1. 데이터 개수 맞추기
    n_points = min(len(fsc_data), len(ssc_data))
    if n_points == 0:
        print(f"[{file_suffix}] 데이터가 없어 그래프를 그리지 않습니다.")
        return

    fsc = fsc_data[:n_points]
    ssc = ssc_data[:n_points]
    
    # 2. 로그 스케일 에러 방지 (0 이하 값 제거)
    valid_mask = (fsc > 0) & (ssc > 0)
    fsc = fsc[valid_mask]
    ssc = ssc[valid_mask]
    
    if len(fsc) == 0:
        print(f"[{file_suffix}] 유효한 데이터(>0)가 없습니다.")
        return

    # 3. KDE 계산
    try:
        xy = np.vstack([fsc, ssc])
        kde = gaussian_kde(xy)
        kde_values = kde(xy)
    except Exception as e:
        print(f"[{file_suffix}] KDE 계산 실패: {e}")
        kde_values = np.ones_like(fsc)

    # -------------------------------------------------------
    # [핵심] X축 10^-2 고정 포맷터 생성
    # -------------------------------------------------------
    # useMathText=True: 1x10^-2 형태를 예쁘게(수식 형태) 표시
    sci_formatter = ScalarFormatter(useMathText=True)
    sci_formatter.set_powerlimits((-2, -2))  # 강제로 10^-2 승수로 고정

    # -------------------------------------------------------
    # 2-1. Scatter Plot
    # -------------------------------------------------------
    plt.figure(figsize=(6, 6))
    plt.scatter(fsc, ssc, c=kde_values, s=2, cmap='viridis', alpha=0.7)
    
    ax = plt.gca()
    ax.tick_params(axis='both', labelsize=tick_fontsize, length=5)
    plt.setp(ax.get_xticklabels(), fontweight="bold")
    plt.setp(ax.get_yticklabels(), fontweight="bold")
    
    # [적용] X축 포맷터 설정
    ax.xaxis.set_major_formatter(sci_formatter)

    plt.xlabel("FSC [V]", fontweight='bold', fontsize=label_fontsize)
    plt.xlim(X_LIMIT)
    
    plt.ylabel("FL [V]", fontweight='bold', fontsize=label_fontsize)
    plt.ylim(Y_LIMIT)
    plt.yscale('log')
    
    plt.tight_layout()
    
    save_name_scatter = f"result_{file_suffix}_scatter.png"
    plt.savefig(os.path.join(output_folder, save_name_scatter), dpi=300)
    plt.close()
    print(f"  -> Scatter Plot 저장: {save_name_scatter}")

    # -------------------------------------------------------
    # 2-2. Seaborn Joint Plot
    # -------------------------------------------------------
    sns.set_style("white")
    try:
        g = sns.jointplot(x=fsc, y=ssc, kind="kde",
                          color="darkorchid", alpha=0, height=6, ratio=5)
        
        # Marginal Plot
        sns.kdeplot(x=fsc, ax=g.ax_marg_x, color="darkorchid", fill=True, alpha=0.8, linewidth=0.5)
        sns.kdeplot(y=ssc, ax=g.ax_marg_y, color="darkorchid", fill=True, alpha=0.8, linewidth=0.5)
        
        # Joint Scatter
        g.ax_joint.scatter(fsc, ssc, c=kde_values, cmap='viridis', s=2, alpha=0.7)
        
        # 라벨 설정
        g.set_axis_labels("FSC [V]", "FL [V]", fontweight='bold', fontsize=label_fontsize)
        
        # 축 눈금 스타일
        g.ax_joint.tick_params(axis='both', which='both', labelsize=tick_fontsize, length=5)
        plt.setp(g.ax_joint.get_xticklabels(), fontweight="bold")
        plt.setp(g.ax_joint.get_yticklabels(), fontweight="bold")
        
        # [적용] X축 포맷터 설정 (JointPlot에서는 g.ax_joint.xaxis에 적용)
        # JointPlot은 객체를 새로 생성해야 포맷터가 꼬이지 않으므로 다시 생성
        joint_formatter = ScalarFormatter(useMathText=True)
        joint_formatter.set_powerlimits((-2, -2))
        g.ax_joint.xaxis.set_major_formatter(joint_formatter)

        # 축 범위 및 로그 스케일
        g.ax_joint.set_xlim(X_LIMIT)
        g.ax_joint.set_ylim(Y_LIMIT)
        g.ax_joint.set_yscale('log')
        
        # Y축 로그 눈금 보정
        g.ax_joint.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
        g.ax_joint.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * .1, numticks=10))
        
        g.fig.tight_layout()
        
        save_name_joint = f"result_{file_suffix}_joint.png"
        plt.savefig(os.path.join(output_folder, save_name_joint), dpi=300)
        plt.close()
        print(f"  -> Joint Plot 저장: {save_name_joint}")

    except Exception as e:
        print(f"[{file_suffix}] Joint Plot 생성 중 오류: {e}")
        plt.close()


# =============================================================================
# 3. 메인 실행 로직
# =============================================================================

fsc_files = glob.glob(os.path.join(input_folder, "fsc_group_overlap_result_*.xlsx"))
fsc_files.sort()

print(f"분석 대상 경로: {input_folder}")
print(f"발견된 FSC 결과 파일: {len(fsc_files)}개")

for fsc_path in fsc_files:
    filename = os.path.basename(fsc_path)
    file_suffix = filename.replace("fsc_group_overlap_result_", "").replace(".xlsx", "")
    
    ssc_filename = f"ssc_group_overlap_result_{file_suffix}.xlsx"
    ssc_path = os.path.join(input_folder, ssc_filename)
    
    if os.path.exists(ssc_path):
        print(f"\n[처리 중] ID: {file_suffix}")
        try:
            df_fsc = pd.read_excel(fsc_path)
            df_ssc = pd.read_excel(ssc_path)
            
            if 'fsc_values' in df_fsc.columns and 'ssc_values' in df_ssc.columns:
                fsc_vals = df_fsc['fsc_values'].dropna().values
                ssc_vals = df_ssc['ssc_values'].dropna().values
                draw_plots(fsc_vals, ssc_vals, file_suffix)
            else:
                print(f"  [Error] 컬럼 누락")
        except Exception as e:
            print(f"  [Error] 파일 읽기 실패: {e}")
    else:
        print(f"[Skip] 매칭되는 SSC 파일 없음: {ssc_filename}")

print("\n모든 작업이 완료되었습니다.")
