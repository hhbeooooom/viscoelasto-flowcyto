import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

# --- 경로 설정 ---
# [중요] 3um, 6um, 10um 엑셀 파일들이 모두 모여있는 폴더 경로를 입력하세요.
input_folder = r"C:\Users\HOBEOM\OneDrive\바탕 화면\실험 데이터 정리\실험 데이터\box plot 수정"
output_folder = os.path.join(input_folder, "Combined_BoxPlot_Final_v2")

# --- 출력 폴더 생성 ---
os.makedirs(output_folder, exist_ok=True)
print(f"결과 저장 폴더: '{output_folder}'")

# --- 데이터 수집을 위한 딕셔너리 구조 초기화 ---
# [수정] 키 값을 '3', '6', '10' (숫자 형태의 문자열)으로 변경
fsc_data_storage = {'3': [], '6': [], '9': []}
ssc_data_storage = {'3': [], '6': [], '9': []}

# --- 파일 로드 및 데이터 분류 ---
file_list = glob.glob(os.path.join(input_folder, "*.xlsx"))
file_list.sort()

print(f"총 {len(file_list)}개의 파일을 찾았습니다. 데이터 로드 및 분류 중...")

for file_path in file_list:
    try:
        file_name = os.path.basename(file_path)
        
        # 1. 입자 크기 판별 (파일명에 포함된 문자열 확인 -> 그룹 키 매핑)
        # [수정] 파일명에는 'um'이 있지만, 저장할 그룹 키는 숫자만 사용 ('3', '6', '10')
        size_label = None
        if '3um' in file_name:
            size_label = '3'
        elif '6um' in file_name:
            size_label = '6'
        elif '9um' in file_name:
            size_label = '9'
            
        # 입자 크기가 명시되지 않은 파일은 건너뜀
        if size_label is None:
            continue

        # 2. 엑셀 파일 읽기
        df = pd.read_excel(file_path)
        
        # 3. FSC/SSC 데이터 분류 및 저장
        if 'fsc' in file_name.lower() and 'fsc_values' in df.columns:
            data = df['fsc_values'].dropna().values
            if len(data) > 0:
                fsc_data_storage[size_label].extend(data) 
                
        elif 'ssc' in file_name.lower() and 'ssc_values' in df.columns:
            data = df['ssc_values'].dropna().values
            if len(data) > 0:
                ssc_data_storage[size_label].extend(data)

    except Exception as e:
        print(f"[Error] '{file_name}' 처리 중 오류 발생: {e}")

# --- 통합 Box Plot 그리기 함수 ---
def draw_combined_boxplot(data_storage, save_filename, color_code, is_log_scale=False):
    # 1. [수정] 고정된 순서 라벨 변경 ('3um' -> '3')
    ordered_labels = ['3', '6', '9']
    plot_values = []
    final_labels = []

    for label in ordered_labels:
        data = data_storage[label]
        
        if len(data) > 0:
            plot_values.append(data)
            final_labels.append(label)
        else:
            # 데이터가 없어도 X축 자리를 유지하기 위해 빈 리스트 추가
            plot_values.append([])
            final_labels.append(label)

    # 데이터가 하나도 없으면 중단
    if all(len(x) == 0 for x in plot_values):
        print(f"[{save_filename}] 그릴 데이터가 없습니다.")
        return

    plt.figure(figsize=(6, 5))
    
    # 2. Box Plot 생성
    bplot = plt.boxplot(plot_values, labels=final_labels, patch_artist=True, 
                        vert=True, showfliers=True)
    
    # 3. 디자인 적용
    for patch in bplot['boxes']:
        patch.set_facecolor(color_code)
        patch.set_alpha(0.7)
    
    # 이상치 스타일 설정
    for flier in bplot['fliers']:
        flier.set(marker='o', color='#e7298a', alpha=0.5, markersize=1)

    # 4. 타이틀 및 축 라벨 제거 (기존 유지)
    
    # 5. X축 눈금 폰트 설정
    plt.xticks(fontsize=14, fontweight='bold')
    plt.yticks(fontsize=12, fontweight='bold')
    
    # 6. SSC 전용 설정 (Log Scale & Range)
    if is_log_scale:
        plt.yscale('log')
        plt.ylim(0.0001, 10) 
    
    # 그리드
    plt.grid(True, axis='y', linestyle='--', alpha=0.6)
    
    # 저장
    plt.tight_layout()
    save_path = os.path.join(output_folder, save_filename)
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print(f"그래프 저장 완료: {save_path}")

# --- 실행 및 저장 ---
print("\n--- 그래프 생성 시작 ---")

# 1. FSC 그래프
draw_combined_boxplot(fsc_data_storage, 
                      "Combined_FSC_BoxPlot_NumLabel.png", 
                      'lightblue', 
                      is_log_scale=False)

# 2. SSC 그래프
draw_combined_boxplot(ssc_data_storage, 
                      "Combined_SSC_BoxPlot_NumLabel_Log.png", 
                      'navajowhite', 
                      is_log_scale=True)

print("\n모든 작업이 완료되었습니다.")
