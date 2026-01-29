import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
# from scipy import stats # 더 이상 필요하지 않으므로 제거

# --- [수정 1] 경로 설정 ---
# 엑셀 파일이 있는 '입력' 폴더 경로
input_folder = r"C:\Users\HOBEOM\OneDrive\바탕 화면\실험 데이터 정리\실험 데이터\31.3kSs 정리 파일\9um 20ul\overlap 결과"
# 그래프와 통계 요약 엑셀을 저장할 '출력' 폴더 경로
output_folder = r"C:\Users\HOBEOM\OneDrive\바탕 화면\실험 데이터 정리\실험 데이터\31.3kSs 정리 파일\9um 20ul\신뢰구간 파악"

# --- [추가 2] 통계 요약 리스트 초기화 ---
statistics_results = []

# --- 출력 폴더 생성 ---
try:
    os.makedirs(output_folder, exist_ok=True)
    print(f"결과 저장 폴더: '{output_folder}'")
except Exception as e:
    print(f"출력 폴더 생성 오류: {e}")
    exit()

# --- 지정된 폴더 내의 모든 엑셀 파일 목록 가져오기 ---
file_list = glob.glob(os.path.join(input_folder, "*.xlsx"))

if not file_list:
    print(f"오류: '{input_folder}'에서 엑셀 파일을 찾을 수 없습니다.")
    exit()

print(f"\n총 {len(file_list)}개의 엑셀 파일을 처리합니다...")

# --- 각 파일에 대해 반복 실행 ---
for file_path in file_list:
    base_name = os.path.basename(file_path)
    file_name_without_ext = os.path.splitext(base_name)[0]
    
    print(f"\n--- {base_name} 처리 중 ---")

    try:
        # 1. 엑셀 파일을 읽어옵니다.
        df = pd.read_excel(file_path, header=None)

        # 2. 데이터를 선택하고 숫자 형태로 변환합니다.
        data = pd.to_numeric(df.iloc[1:, 0], errors='coerce').dropna()
        
        if data.empty:
            print(f"'{base_name}' 파일에 유효한 숫자 데이터가 없습니다. 건너뜁니다.")
            continue 

        # --- 파일명에 따른 신호 타입 자동 감지 ---
        if "ssc" in base_name.lower():
            signal_type = "SSC"
            plot_color = 'orangered' 
        elif "fsc" in base_name.lower():
            signal_type = "FSC"
            plot_color = 'skyblue'   
        else:
            signal_type = "Data"
            plot_color = 'gray'

        # 3. [수정] IQR 기반 통계치 계산
        mean = np.mean(data)
        median = np.median(data) 
        n = len(data)
        
        if n < 2:
             print(f"'{base_name}' 파일의 데이터가 2개 미만이라 통계 계산이 불가능합니다. 건너뜁니다.")
             continue
        
        # --- [NEW] IQR 계산 ---
        Q1 = np.quantile(data, 0.25)
        Q3 = np.quantile(data, 0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - (1.5 * IQR)
        upper_bound = Q3 + (1.5 * IQR)
        
        
        print("--- 통계 결과 (IQR 방식) ---")
        print(f"데이터 개수: {n}")
        print(f"평균 (Mean): {mean:.6f}")
        print(f"중앙값 (Median): {median:.6f}") 
        print(f"---")
        print(f"Q1 (25%): {Q1:.6f}")
        print(f"Q3 (75%): {Q3:.6f}")
        print(f"IQR (Q3-Q1): {IQR:.6f}")
        print(f"이상치 하한 (Q1 - 1.5*IQR): {lower_bound:.6f}")
        print(f"이상치 상한 (Q3 + 1.5*IQR): {upper_bound:.6f}")

        
        # --- [수정] 엑셀에 저장할 리스트에 Q1, Q3 추가 ---
        statistics_results.append({
            'Filename': base_name,
            'Signal_Type': signal_type,
            'Data_Count (n)': n,
            'Mean': mean,
            'Median': median, 
            'Q1': Q1,  # ❗️ [추가] Q1
            'Q3': Q3,  # ❗️ [추가] Q3
            'IQR_Lower_Bound': lower_bound, # 이상치 하한
            'IQR_Upper_Bound': upper_bound  # 이상치 상한
        })

        # 4. Box Plot 생성 ---
        plt.figure(figsize=(7, 7)) 
        
        box_plot_dict = plt.boxplot(
            data, 
            vert=True,          
            patch_artist=True,  
            tick_labels=[f'{signal_type} Data'], # [경고 수정]
            whis=1.5            
        )
        
        # Box 색상 설정
        for patch in box_plot_dict['boxes']:
            patch.set_facecolor(plot_color)
            
        # 이상치(fliers) 스타일 변경
        for flier in box_plot_dict['fliers']:
            flier.set(marker='o', color='#e7298a', alpha=0.3, markersize=4)

        plt.title(f'{signal_type} Box Plot', fontweight='bold')
        plt.ylabel(f'{signal_type} Signal [V]', fontweight='bold')
        plt.grid(True, axis='y') 

        # 5. 플롯을 지정된 '출력 폴더'에 '파일별 이름'으로 저장
        output_filename = f"{file_name_without_ext}_boxplot.png" 
        save_path = os.path.join(output_folder, output_filename)
        
        plt.savefig(save_path, dpi=300)
        plt.close() 
        
        print(f"Box Plot이 '{save_path}'(으)로 저장되었습니다.")
        
    except Exception as e:
        print(f"'{base_name}' 처리 중 오류가 발생했습니다: {e}")

# --- [수정] 모든 파일 처리 후, Q1/Q3가 포함된 엑셀 파일 저장 ---
if statistics_results:
    print("\n--- 통계 요약 엑셀 파일 저장 중 (IQR) ---")
    try:
        summary_df = pd.DataFrame(statistics_results)
        
        # [수정] 엑셀 열 순서에 Q1, Q3 추가
        summary_df = summary_df[[
            'Filename', 'Signal_Type', 
            'Data_Count (n)', 
            'Mean', 
            'Median', 
            'Q1',  # ❗️ [추가]
            'Q3',  # ❗️ [추가]
            'IQR_Lower_Bound', 
            'IQR_Upper_Bound'
        ]]
        
        summary_file_path = os.path.join(output_folder, "statistics_summary_IQR.xlsx") 
        
        summary_df.to_excel(summary_file_path, index=False)
        print(f"통계 요약 파일이 '{summary_file_path}'에 성공적으로 저장되었습니다.")
        
    except Exception as e:
        print(f"통계 요약 엑셀 저장 중 오류 발생: {e}")
else:
    print("\n통계 요약본을 저장할 데이터가 없습니다.")

print("\n--- 모든 작업 완료 ---")
