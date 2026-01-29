import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

# --- 경로 설정 ---
input_folder = r"C:\Users\HOBEOM\OneDrive\바탕 화면\실험 데이터 정리\실험 데이터\31.3kSs 정리 파일\final"
output_folder = os.path.join(input_folder, "histograms_output_sci")
os.makedirs(output_folder, exist_ok=True)

# --- 스타일 설정 ---
label_fontsize = 14
tick_fontsize = 12

# --- 파일 목록 로드 ---
all_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".xlsx")]
all_files.sort()

print(f"대상 경로: {input_folder}")
print(f"총 {len(all_files)}개의 파일을 발견했습니다.")

# --- 히스토그램 그리기 함수 ---
def draw_histogram(data, file_name, channel_type):
    plt.figure(figsize=(6, 6))
    
    # 변수 초기화
    x_max = 0.15
    color = 'gray'
    x_label = 'Value'
    
    # ==========================================================
    # 1. 채널별 설정 (색상, X축 범위)
    # ==========================================================
    if channel_type == 'FSC':
        color = 'skyblue'
        x_label = 'FSC Max [V]'
        #x_max = 0.005 # FSC 범위 설정

        if '10um' in file_name:
            x_max = 0.015 #0.015
        elif '6um' in file_name:
            x_max = 0.015 #0.015
        elif '3um' in file_name:
            x_max = 0.005 # 3um일 때 범위
        else:
            x_max = 0.1 # 기본값
        
    elif channel_type == 'SSC': 
        color = 'orangered'
        x_label = 'FL Max [V]' # SSC 라벨 (FL로 표기 요청 반영)

        # 입자 크기에 따른 SSC X축 범위 자동 설정
        if '10um' in file_name:
            x_max = 0.5
        elif '6um' in file_name:
            x_max = 0.1
        elif '3um' in file_name:
            x_max = 0.004 # 3um일 때 범위
        else:
            x_max = 0.1 # 기본값

    # Bin 생성
    bins_array = np.linspace(0, x_max, 50)

    # ==========================================================
    # 2. 히스토그램 그리기
    # ==========================================================
    plt.hist(data, bins=bins_array, color=color, edgecolor='black', alpha=0.7)
    
    # 축 스타일 설정
    ax = plt.gca()
    ax.tick_params(axis='both', labelsize=tick_fontsize)
    plt.setp(ax.get_xticklabels(), fontweight="bold")
    plt.setp(ax.get_yticklabels(), fontweight="bold")
    
    # ==========================================================
    # 3. [핵심 수정] FSC, SSC 모두 X축 10^-2 과학적 표기법 적용
    # ==========================================================
    formatter = ScalarFormatter(useMathText=True)
    # powerlimits를 (-2, -2)로 설정하여 강제로 10^-2로 묶어냄
    formatter.set_powerlimits((-2, -2)) 
    ax.xaxis.set_major_formatter(formatter)

    # 라벨 및 범위 설정
    plt.xlabel(x_label, fontweight='bold', fontsize=label_fontsize)
    plt.ylabel('Count [N]', fontweight='bold', fontsize=label_fontsize)
    plt.xlim(0, x_max)
    
    plt.tight_layout()
    
    # 저장
    save_name = file_name.replace('.xlsx', f'_{channel_type}_histogram.png')
    save_path = os.path.join(output_folder, save_name)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"저장 완료: {save_name}")

# --- 메인 루프 ---
for fname in all_files:
    file_path = os.path.join(input_folder, fname)
    try:
        df = pd.read_excel(file_path)
        
        # FSC 데이터 확인 및 그리기
        if 'fsc_values' in df.columns:
            data = df['fsc_values'].dropna().values
            if len(data) > 0:
                draw_histogram(data, fname, 'FSC')
                
        # SSC 데이터 확인 및 그리기
        if 'ssc_values' in df.columns:
            data = df['ssc_values'].dropna().values
            if len(data) > 0:
                draw_histogram(data, fname, 'SSC')
                
    except Exception as e:
        print(f"[Error] {fname} 처리 중 오류 발생: {e}")

print("모든 작업이 완료되었습니다.")
