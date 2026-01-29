import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from tkinter import filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import os
import re
import threading
import time

class FlowCytoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Viscoelasto-FlowCyto | Nano-BioMEMS")
        self.root.geometry("1280x900")
        self.root.configure(bg="#f0f0f0")

        # --- 상태 변수 ---
        self.current_plot_index = 0
        self.is_analysis_mode = False
        self.zoomed_panel = None
        self.current_toolbar = None
        self.is_processing = False 

        # Matplotlib 객체들을 저장할 리스트
        self.figures = []
        self.axes = []
        self.canvases = []
        
        # --- 스타일 설정 ---
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TButton", padding=6, relief="flat", background="#ccc")
        style.configure("Active.TButton", background="#0052cc", foreground="white")

        # --- 전체 레이아웃 (Grid) ---
        self.root.columnconfigure(0, weight=4)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=0)
        self.root.rowconfigure(1, weight=0)
        self.root.rowconfigure(2, weight=1)

        self._init_top_menu()
        self._init_plot_buttons()
        self._init_graph_panel()
        self._init_right_panel()

        # --- 임계값 설정 (2차 필터링 로직용) ---
        self.fsc_thresholds = {
            '10um_detect_1st' : (0.0025, 0.02),
            '10um_detect_result' : (0.006, 0.01),
            '6um_detect_1st' : (0.0025, 0.02),
            '6um_detect_result' : (0.0025, 0.012),
            '3um_detect_1st' : (0.0025, 0.01),
            '3um_detect_result' : (0.0025, 0.0065),
            '1um_detect_1st' : (0.0008, 0.01),
            '1um_detect_result' : (0.0008, 0.004),
        }

        self.ssc_thresholds = {
            '10um_detect_1st' : (0.015, 0.5),
            '10um_detect_result' : (0.25, 0.38),
            '6um_detect_1st' : (0.004, 0.1),
            '6um_detect_result' : (0.005, 0.085),
            '3um_detect_1st' : (0.002, 0.01),
            '3um_detect_result' : (0.0023, 0.004),
            '1um_detect_1st' : (0.0008, 0.01),
            '1um_detect_result' : (0.0008, 0.004),
        }

    def _init_top_menu(self):
        """상단 메인 탭"""
        top_frame = tk.Frame(self.root, bg="#333333", height=50)
        top_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        
        lbl_title = tk.Label(top_frame, text="Viscoelasto-FlowCyto", font=("Arial", 16, "bold"), bg="#333333", fg="white")
        lbl_title.pack(side="left", padx=20)

        self.btn_graph_mode = tk.Button(top_frame, text="Graph Pannel", command=self.set_graph_mode, 
                                        bg="#0052cc", fg="white", relief="flat", padx=10)
        self.btn_graph_mode.pack(side="left", padx=5)

        self.btn_analysis_mode = tk.Button(top_frame, text="Analysis Pannel", command=self.set_analysis_mode, 
                                           bg="#555555", fg="white", relief="flat", padx=10)
        self.btn_analysis_mode.pack(side="left", padx=5)

        self.btn_classify = tk.Button(top_frame, text="Data Classify", command=lambda: self.show_right_panel("classify"),
                                      bg="#555555", fg="white", relief="flat", padx=10)
        self.btn_classify.pack(side="right", padx=5)

        self.btn_daq = tk.Button(top_frame, text="DAQ Settings", command=lambda: self.show_right_panel("daq"),
                                 bg="#0052cc", fg="white", relief="flat", padx=10)
        self.btn_daq.pack(side="right", padx=5)

    def _init_plot_buttons(self):
        """그래프 종류 선택 버튼"""
        btn_frame = tk.Frame(self.root, bg="#e0e0e0", pady=5)
        btn_frame.grid(row=1, column=0, sticky="ew")

        plot_types = [
            "Voltage Signal (FL)", "Voltage Signal (FSC)", 
            "Scatter Plot (FL)", "Scatter Plot (FSC)", 
            "Histogram (FL)", "Histogram (FSC)"
        ]

        for p_type in plot_types:
            btn = tk.Button(btn_frame, text=p_type, command=lambda t=p_type: self.plot_graph(t),
                            bg="white", relief="raised")
            btn.pack(side="left", padx=5, fill="x", expand=True)

    def _init_graph_panel(self):
        """4분할 그래프 영역 생성"""
        self.graph_frame = tk.Frame(self.root, bg="white")
        self.graph_frame.grid(row=2, column=0, sticky="nsew", padx=10, pady=10)
        
        self.reset_graph_grid()

        for i in range(4):
            fig = Figure(figsize=(4, 3), dpi=100, tight_layout=True)
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, f"Panel {i+1}", ha='center', va='center')
            
            self.figures.append(fig)
            self.axes.append(ax)

            canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
            canvas_widget = canvas.get_tk_widget()
            
            row = i // 2
            col = i % 2
            canvas_widget.grid(row=row, column=col, sticky="nsew", padx=2, pady=2)
            
            self.canvases.append(canvas)
            canvas.mpl_connect("button_press_event", lambda event, idx=i: self.on_plot_click(event, idx))

    def reset_graph_grid(self):
        for r in range(2):
            self.graph_frame.rowconfigure(r, weight=1)
            for c in range(2):
                self.graph_frame.columnconfigure(c, weight=1)

    def _init_right_panel(self):
        """우측 설정 패널"""
        self.right_frame_container = tk.Frame(self.root, bg="#f0f0f0", width=300)
        self.right_frame_container.grid(row=1, column=1, rowspan=2, sticky="nsew", padx=5, pady=5)
        self.right_frame_container.pack_propagate(False)

        # -- DAQ Settings --
        self.daq_frame = tk.LabelFrame(self.right_frame_container, text="Data Acquisition Settings", 
                                       font=("Arial", 12, "bold"), bg="white", padx=10, pady=10)
        
        tk.Label(self.daq_frame, text="Particle Size [μm]", bg="white").pack(anchor="w", pady=(5,0))
        self.combo_size = ttk.Combobox(self.daq_frame, values=["3", "6", "10", "13"], state="readonly")
        self.combo_size.current(0)
        self.combo_size.pack(fill="x", pady=5)

        tk.Label(self.daq_frame, text="Flow Rate [μL/min]", bg="white").pack(anchor="w", pady=(5,0))
        self.entry_flow = tk.Entry(self.daq_frame)
        self.entry_flow.insert(0, "20")
        self.entry_flow.pack(fill="x", pady=5)

        tk.Label(self.daq_frame, text="Time [s]", bg="white").pack(anchor="w", pady=(5,0))
        self.entry_time = tk.Entry(self.daq_frame)
        self.entry_time.insert(0, "0.64")
        self.entry_time.pack(fill="x", pady=5)
        self.entry_time.bind("<KeyRelease>", self.calculate_frequency)

        tk.Label(self.daq_frame, text="Count Point [ ]", bg="white").pack(anchor="w", pady=(5,0))
        self.entry_count = tk.Entry(self.daq_frame)
        self.entry_count.insert(0, "20000")
        self.entry_count.pack(fill="x", pady=5)
        self.entry_count.bind("<KeyRelease>", self.calculate_frequency)

        tk.Label(self.daq_frame, text="Sampling Frequency [Sa/s]", bg="white", fg="blue").pack(anchor="w", pady=(15,0))
        self.lbl_freq = tk.Label(self.daq_frame, text="0", font=("Arial", 14, "bold"), bg="#e6f2ff", relief="sunken")
        self.lbl_freq.pack(fill="x", pady=5)
        
        self.calculate_frequency()

        # -- Data Classify --
        self.classify_frame = tk.LabelFrame(self.right_frame_container, text="Data Classify", 
                                            font=("Arial", 12, "bold"), bg="white", padx=10, pady=10)
        
        # Data Path
        tk.Label(self.classify_frame, text="Data Path (Input Folder)", bg="white").pack(anchor="w", pady=(5,0))
        path_frame = tk.Frame(self.classify_frame, bg="white")
        path_frame.pack(fill="x", pady=5)
        
        self.entry_data_path = tk.Entry(path_frame)
        self.entry_data_path.pack(side="left", fill="x", expand=True)
        self.btn_browse = tk.Button(path_frame, text="Browse", command=self.select_data_path, bg="#ddd", width=8)
        self.btn_browse.pack(side="right", padx=(5,0))

        # Classify Buttons
        self.btn_csv_xlsx = tk.Button(self.classify_frame, text="Csv to Xlsx", height=2, 
                                      command=self.start_csv_to_xlsx_thread, bg="#e1e1e1")
        self.btn_csv_xlsx.pack(fill="x", pady=5)

        self.btn_peak_ext = tk.Button(self.classify_frame, text="Peak extract", height=2, 
                                      command=self.start_peak_extract_thread, bg="#e1e1e1")
        self.btn_peak_ext.pack(fill="x", pady=5)

        self.btn_peak_h = tk.Button(self.classify_frame, text="Peak Height", height=2, 
                                    command=lambda: self.start_dummy_thread("Peak Height"), bg="#e1e1e1")
        self.btn_peak_h.pack(fill="x", pady=5)

        self.btn_peak_a = tk.Button(self.classify_frame, text="Peak Area", height=2, 
                                    command=lambda: self.start_dummy_thread("Peak Area"), bg="#e1e1e1")
        self.btn_peak_a.pack(fill="x", pady=5)

        # 상태 표시 라벨
        tk.Label(self.classify_frame, text="Process Status:", bg="white", font=("Arial", 10)).pack(anchor="w", pady=(15,0))
        self.lbl_status = tk.Label(self.classify_frame, text="Ready", bg="#f9f9f9", fg="blue", 
                                   relief="sunken", anchor="w", padx=5)
        self.lbl_status.pack(fill="x", pady=5, ipady=5)

        self.daq_frame.pack(fill="both", expand=True)

    # --- 스레딩 및 상태 업데이트 로직 ---

    def update_status(self, text, color="blue"):
        self.root.after(0, lambda: self.lbl_status.config(text=text, fg=color))

    def start_csv_to_xlsx_thread(self):
        if self.is_processing:
            messagebox.showwarning("Busy", "현재 다른 작업이 진행 중입니다.")
            return
        
        input_folder = self.entry_data_path.get()
        if not input_folder or not os.path.exists(input_folder):
            messagebox.showerror("Error", "올바른 데이터 경로(Data Path)를 입력해주세요.")
            return

        try:
            user_time_val = float(self.entry_time.get())
            user_count_val = float(self.entry_count.get().replace(",", ""))
        except ValueError:
            messagebox.showerror("Error", "DAQ Settings의 Time과 Count Point 값을 확인해주세요.")
            return

        self.is_processing = True
        self.update_status("Starting [Csv to Xlsx]...", "orange")
        
        t = threading.Thread(target=self.run_csv_to_xlsx_logic, args=(input_folder, user_time_val, user_count_val))
        t.daemon = True
        t.start()

    def start_peak_extract_thread(self):
        if self.is_processing:
            messagebox.showwarning("Busy", "현재 다른 작업이 진행 중입니다.")
            return
        
        input_folder = self.entry_data_path.get()
        if not input_folder or not os.path.exists(input_folder):
            messagebox.showerror("Error", "올바른 데이터 경로(Data Path)를 입력해주세요.")
            return

        # excel 폴더 경로 자동 보정 (Csv to Xlsx 실행 결과가 'excel' 폴더 내부에 있다면)
        excel_subfolder = os.path.join(input_folder, "excel")
        if os.path.exists(excel_subfolder):
            target_folder = excel_subfolder
        else:
            target_folder = input_folder

        # 사용자 입력값(입자 크기, 유량) 가져오기
        particle_size = self.combo_size.get()
        flow_rate = self.entry_flow.get()

        self.is_processing = True
        self.update_status("Starting [Peak extract]...", "orange")
        
        t = threading.Thread(target=self.run_peak_extract_logic, args=(target_folder, particle_size, flow_rate))
        t.daemon = True
        t.start()

    def start_dummy_thread(self, method_name):
        if self.is_processing:
            messagebox.showwarning("Busy", "현재 다른 작업이 진행 중입니다.")
            return
        
        self.is_processing = True
        self.update_status(f"Starting [{method_name}]...", "orange")
        t = threading.Thread(target=self.dummy_logic, args=(method_name,))
        t.daemon = True
        t.start()

    def dummy_logic(self, method_name):
        try:
            for i in range(1, 6):
                time.sleep(0.5)
                self.update_status(f"[{method_name}] Processing... ({i}/5)", "green")
            
            self.update_status(f"[{method_name}] Complete!", "blue")
            self.root.after(0, lambda: messagebox.showinfo("Info", f"{method_name} 완료되었습니다."))
        finally:
            self.is_processing = False

    # --- 신호 처리 헬퍼 함수 (2차 필터링 코드) ---
    def extract_groups(self, TFparameter): 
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

    def filter_groups(self, TFparameter, min_length=0): 
        return [(start, end) for start, end in TFparameter if (end - start + 1) >= min_length]

    def merge_groups(self, groups, min_distance): 
        if not groups:
            return []
        merged = [groups[0]]
        for g in groups[1:]:
            if g[0] - merged[-1][1] <= min_distance:
                merged[-1] = (merged[-1][0], g[1])
            else:
                merged.append(g)
        return merged

    def overlap_check(self, fsc_groups, ssc_groups): 
        matched_pairs = []
        for f in fsc_groups:
            for s in ssc_groups:
                if f[1] >= s[0] and s[1] >= f[0]:
                    matched_pairs.append((f, s))
        return matched_pairs

    # --- 실제 로직 구현 ---

    def run_csv_to_xlsx_logic(self, input_folder, user_time_val, user_count_val):
        """[백그라운드 스레드] CSV to XLSX 변환"""
        try:
            xlsx_folder_name = "excel"
            output_folder = os.path.join(input_folder, xlsx_folder_name)
            os.makedirs(output_folder, exist_ok=True)
            
            plots_dir = os.path.join(output_folder, "plots")
            os.makedirs(plots_dir, exist_ok=True)

            SSC_COL = 1
            FSC_COL = 2

            csv_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".csv")]
            total_files = len(csv_files)
            
            if total_files == 0:
                self.root.after(0, lambda: messagebox.showwarning("Warning", "선택한 폴더에 CSV 파일이 없습니다."))
                self.update_status("No CSV files found.", "red")
                return

            success_count = 0
            
            for idx, fname in enumerate(csv_files):
                progress_text = f"[Csv to Xlsx] Processing... ({idx+1}/{total_files})"
                self.update_status(progress_text, "green")

                csv_path = os.path.join(input_folder, fname)
                root_name, _ = os.path.splitext(fname)
                xlsx_path = os.path.join(output_folder, f"{root_name}.xlsx")

                try:
                    try:
                        meta_df = pd.read_csv(csv_path, header=None, nrows=16)
                        sample_interval = float(meta_df.iloc[6, 1])
                        record_length = int(meta_df.iloc[8, 1])
                    except Exception:
                        sample_interval = user_time_val / user_count_val if user_count_val > 0 else 0.000001
                        record_length = int(user_count_val)

                    df = pd.read_csv(csv_path, header=None, skiprows=16)
                    
                    npoints = len(df)
                    time_axis = np.arange(0, npoints) * sample_interval
                    horizontal_scale = sample_interval

                    if SSC_COL < df.shape[1]:
                        raw_ssc = pd.to_numeric(df[SSC_COL], errors='coerce').fillna(0)
                        df[SSC_COL] = raw_ssc - raw_ssc.mean()
                    
                    if FSC_COL < df.shape[1]:
                        raw_fsc = pd.to_numeric(df[FSC_COL], errors='coerce').fillna(0)
                        df[FSC_COL] = raw_fsc - raw_fsc.mean()

                    header_data = pd.DataFrame([[""] * df.shape[1]] * 15)
                    header_data.iloc[0, 0] = "Model"
                    header_data.iloc[0, 1] = "DSO-X 2002A"
                    header_data.iloc[4, 0] = "Horizontal Scale"
                    header_data.iloc[4, 1] = horizontal_scale 

                    final_df = pd.concat([header_data, df], ignore_index=True)
                    final_df.to_excel(xlsx_path, index=False, header=False, engine="openpyxl")
                    
                    if npoints > 0:
                        if SSC_COL < df.shape[1]:
                            fig = Figure(figsize=(10, 4))
                            ax = fig.add_subplot(111)
                            ax.plot(time_axis, df[SSC_COL], label="SSC", color='orangered', linewidth=0.8)
                            ax.set_title(f"{root_name} - SSC Raw")
                            ax.set_xlabel("Time [s]")
                            ax.set_ylabel("Voltage [V]")
                            ax.grid(True, alpha=0.3)
                            fig.tight_layout()
                            fig.savefig(os.path.join(plots_dir, f"{root_name}_SSC.png"), dpi=100)
                            del fig 

                        if FSC_COL < df.shape[1]:
                            fig = Figure(figsize=(10, 4))
                            ax = fig.add_subplot(111)
                            ax.plot(time_axis, df[FSC_COL], label="FSC", color='skyblue', linewidth=0.8)
                            ax.set_title(f"{root_name} - FSC Raw")
                            ax.set_xlabel("Time [s]")
                            ax.set_ylabel("Voltage [V]")
                            ax.grid(True, alpha=0.3)
                            fig.tight_layout()
                            fig.savefig(os.path.join(plots_dir, f"{root_name}_FSC.png"), dpi=100)
                            del fig

                    success_count += 1
                    
                except Exception as e:
                    print(f"Failed to process {fname}: {e}")

            self.update_status(f"[Csv to Xlsx] Done! ({success_count}/{total_files})", "blue")
            self.root.after(0, lambda: messagebox.showinfo("Complete", f"변환 완료!\n성공: {success_count} / 전체: {total_files}"))

        except Exception as e:
            self.update_status(f"Error: {str(e)}", "red")
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
        
        finally:
            self.is_processing = False

    def run_peak_extract_logic(self, input_folder, particle_size, flow_rate):
        """[백그라운드 스레드] Peak Extract 로직 (2차 필터링 포함)"""
        try:
            # 1. 저장 경로 생성
            base_results_path = r"C:\Users\HOBEOM\OneDrive\바탕 화면\실험 데이터 정리\데이터분석\viscoelasto_FlowCyto\results"
            
            # 폴더 구조: results -> {Size}um -> {Flow}ul
            size_folder = f"{particle_size}um"
            flow_folder = f"{flow_rate}ul"
            results_folder = os.path.join(base_results_path, size_folder, flow_folder)
            os.makedirs(results_folder, exist_ok=True)

            # 2. 임계값 키 설정
            # 예: 10um 선택 시 -> '10um_detect_1st' 키 사용
            key_base = f"{particle_size}um_detect"
            key_1st = f"{key_base}_1st"
            key_result = f"{key_base}_result"

            # 키가 존재하는지 확인하고, 없다면 기본값 사용하거나 경고
            if key_1st not in self.fsc_thresholds or key_result not in self.fsc_thresholds:
                # Fallback: 키가 없으면 10um 기준으로 시도 (또는 에러 처리)
                print(f"Warning: Key {key_1st} not found. Using 10um default.")
                key_1st = '10um_detect_1st'
                key_result = '10um_detect_result'

            fsc_1st_min, fsc_1st_max = self.fsc_thresholds[key_1st]
            ssc_1st_min, ssc_1st_max = self.ssc_thresholds[key_1st]

            fsc_res_min, fsc_res_max = self.fsc_thresholds[key_result]
            ssc_res_min, ssc_res_max = self.ssc_thresholds[key_result]

            # 3. 파일 목록 가져오기
            all_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".xlsx")]
            all_files.sort()
            total_files = len(all_files)

            if total_files == 0:
                self.root.after(0, lambda: messagebox.showwarning("Warning", "선택한 폴더에 엑셀(.xlsx) 파일이 없습니다."))
                self.update_status("No Xlsx files found.", "red")
                return

            # 결과 저장용 리스트
            overlap_count = []
            fsc_groupMax_values = []
            ssc_groupMax_values = []
            error_results = []
            
            fsc_delay_factor = 0 # 2차 필터링 코드와 동일하게 설정

            # 4. 파일 처리 루프
            for idx, fname in enumerate(all_files):
                progress_text = f"[Peak Extract] Processing... ({idx+1}/{total_files})"
                self.update_status(progress_text, "green")
                
                file_path = os.path.join(input_folder, fname)
                try:
                    df = pd.read_excel(file_path, header=None)
                    
                    # 데이터 로드 (행 인덱스 16부터 데이터 시작 가정)
                    # 데이터 길이 안전장치: 전체 길이 확인
                    max_rows = len(df)
                    end_idx = min(200015, max_rows)
                    
                    fsc = df.loc[16:end_idx, 2].to_numpy(dtype=float)
                    ssc = df.loc[16:end_idx, 1].to_numpy(dtype=float)
                    horizontal_scale = float(df.loc[5,1])
                    time_axis = np.linspace(0, horizontal_scale * len(fsc), len(fsc))

                    # FSC Delay 보정
                    delay = int(fsc_delay_factor)
                    if delay > 0:
                        if delay < len(fsc):
                            fsc = np.concatenate([fsc[delay:], np.full(delay, np.nan)])
                        else:
                            fsc = np.full_like(fsc, np.nan)

                    # 그룹화 최소 거리 설정
                    if horizontal_scale == 0.04:
                        min_distance = 4
                    else:
                        min_distance = 100

                    # --- 1차 처리 (1st Threshold) ---
                    fsc_mask = (fsc >= fsc_1st_min) & (fsc <= fsc_1st_max)
                    ssc_mask = (ssc >= ssc_1st_min) & (ssc <= ssc_1st_max)

                    fsc_extract = self.extract_groups(fsc_mask)
                    ssc_extract = self.extract_groups(ssc_mask)

                    fsc_filter = self.filter_groups(fsc_extract, min_length=1)
                    fsc_groups = self.merge_groups(fsc_filter, min_distance)
                    ssc_groups = self.merge_groups(ssc_extract, min_distance)

                    matched_pairs = self.overlap_check(fsc_groups, ssc_groups)

                    # --- 2차 처리 (Result Threshold) ---
                    final_fsc_values = []
                    final_ssc_values = []
                    final_overlapped_groups_graph = []

                    for f_group, s_group in matched_pairs:
                        f_start, f_end = f_group
                        s_start, s_end = s_group
                        
                        fsc_slice = fsc[f_start : f_end + 1]
                        ssc_slice = ssc[s_start : s_end + 1]
                        
                        # 슬라이스 내에서 1차 조건 만족 픽셀 확인
                        fsc_mask_slice = (fsc_slice >= fsc_1st_min) & (fsc_slice <= fsc_1st_max)
                        ssc_mask_slice = (ssc_slice >= ssc_1st_min) & (ssc_slice <= ssc_1st_max)
                        
                        if np.any(fsc_mask_slice) and np.any(ssc_mask_slice):
                            # 독립 구간 Max 추출
                            # 빈 슬라이스인 경우 예외처리
                            try:
                                current_fsc_max = np.max(fsc_slice[fsc_mask_slice])
                                current_ssc_max = np.max(ssc_slice[ssc_mask_slice])
                            except ValueError:
                                continue

                            # 2차 필터링
                            is_fsc_valid = (current_fsc_max >= fsc_res_min) and (current_fsc_max <= fsc_res_max)
                            is_ssc_valid = (current_ssc_max >= ssc_res_min) and (current_ssc_max <= ssc_res_max)
                            
                            if is_fsc_valid and is_ssc_valid:
                                final_fsc_values.append(current_fsc_max)
                                final_ssc_values.append(current_ssc_max)
                                
                                draw_start = min(f_start, s_start)
                                draw_end = max(f_end, s_end)
                                final_overlapped_groups_graph.append((draw_start, draw_end))

                    current_overlap_count = len(final_overlapped_groups_graph)

                    # --- Overlap Graph 저장 (요청된 폴더 내) ---
                    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

                    ax[0].plot(time_axis, fsc, label="FSC", color='skyblue')
                    ax[0].tick_params(axis='both', labelsize=10, length=5)
                    ax[0].set_ylabel("FSC [V]", fontweight='bold')
                    ax[0].grid(False)

                    ax[1].plot(time_axis, ssc, label="SSC", color='orangered')
                    ax[1].tick_params(axis='both', labelsize=10, length=5)
                    ax[1].set_ylabel("SSC [V]", fontweight='bold')
                    ax[1].set_xlabel("Time [S]", fontweight='bold')
                    ax[1].grid(False)

                    # 합집합 구간 표시
                    for (start, end) in final_overlapped_groups_graph:
                        if start >= 0 and end < len(time_axis): 
                            t_start = time_axis[start]
                            t_end = time_axis[end]
                            for a in ax:
                                a.axvspan(t_start, t_end, color='red', alpha=0.3)

                    fig.suptitle(f"Overlapped FSC/SSC Graph (Filtered)")
                    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                    
                    graph_save_name = fname.replace('.xlsx', '_overlap_graph.png')
                    plt.savefig(os.path.join(results_folder, graph_save_name), dpi=100)
                    plt.close(fig)

                    # --- 결과 수집 ---
                    fsc_groupMax_values.append(final_fsc_values)
                    ssc_groupMax_values.append(final_ssc_values)
                    overlap_count.append(current_overlap_count)

                except Exception as e:
                    error_results.append({'Filename' : fname, 'Error' : str(e)})
                    fsc_groupMax_values.append([])
                    ssc_groupMax_values.append([])
                    overlap_count.append(0)
                    print(f"Error processing {fname}: {e}")

            # 5. 최종 엑셀 저장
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

            self.update_status(f"[Peak Extract] Done! Saved to {results_folder}", "blue")
            self.root.after(0, lambda: messagebox.showinfo("Complete", f"Peak Extract 완료!\n저장 경로:\n{results_folder}"))

        except Exception as e:
            self.update_status(f"Error: {str(e)}", "red")
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
        
        finally:
            self.is_processing = False

    # --- 기타 GUI 핸들러 (기존 동일) ---

    def select_data_path(self):
        folder_selected = filedialog.askdirectory()
        if folder_selected:
            self.entry_data_path.delete(0, tk.END)
            self.entry_data_path.insert(0, folder_selected)

    def show_right_panel(self, panel_type):
        self.daq_frame.pack_forget()
        self.classify_frame.pack_forget()

        if panel_type == "daq":
            self.daq_frame.pack(fill="both", expand=True)
            self.btn_daq.config(bg="#0052cc")
            self.btn_classify.config(bg="#555555")
        else:
            self.classify_frame.pack(fill="both", expand=True)
            self.btn_daq.config(bg="#555555")
            self.btn_classify.config(bg="#0052cc")

    def set_graph_mode(self):
        self.is_analysis_mode = False
        self.btn_graph_mode.config(bg="#0052cc")
        self.btn_analysis_mode.config(bg="#555555")
        self.reset_zoom()

    def set_analysis_mode(self):
        self.is_analysis_mode = True
        self.btn_graph_mode.config(bg="#555555")
        self.btn_analysis_mode.config(bg="#0052cc")
        messagebox.showinfo("Mode Changed", "Analysis Mode: 그래프를 클릭하면 확대됩니다.\n(툴바 사용 시에는 화면이 전환되지 않습니다)")

    def calculate_frequency(self, event=None):
        try:
            time_val = float(self.entry_time.get())
            count_val = float(self.entry_count.get())
            if time_val > 0:
                freq = count_val / time_val
                self.lbl_freq.config(text=f"{freq:,.2f}")
            else:
                self.lbl_freq.config(text="Infinite")
        except ValueError:
            self.lbl_freq.config(text="Error")

    def plot_graph(self, plot_type):
        idx = self.current_plot_index
        ax = self.axes[idx]
        ax.clear()

        if "Voltage" in plot_type:
            x = np.linspace(0, 10, 100)
            y = np.sin(x) + np.random.normal(0, 0.1, 100)
            ax.plot(x, y, color='tab:blue')
            ax.set_xlabel("Time [s]")
            ax.set_ylabel("Voltage [V]")
        elif "Scatter" in plot_type:
            x = np.random.rand(100)
            y = np.random.rand(100)
            ax.scatter(x, y, alpha=0.5, color='tab:orange')
            ax.set_xlabel("FSC Channel")
            ax.set_ylabel("SSC/FL Channel")
        elif "Histogram" in plot_type:
            data = np.random.randn(1000)
            ax.hist(data, bins=30, color='tab:green', alpha=0.7)
            ax.set_xlabel("Signal Value")
            ax.set_ylabel("Count")

        ax.set_title(plot_type, fontsize=10, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.5)
        
        self.figures[idx].tight_layout()
        self.canvases[idx].draw()

        self.current_plot_index = (self.current_plot_index + 1) % 4

    def on_plot_click(self, event, panel_idx):
        if not self.is_analysis_mode:
            return
        if self.current_toolbar is not None and self.current_toolbar.mode != "":
            return

        if self.zoomed_panel is None:
            self.zoom_panel(panel_idx)
        else:
            self.reset_zoom()

    def zoom_panel(self, idx):
        self.zoomed_panel = idx
        for canvas in self.canvases:
            canvas.get_tk_widget().grid_forget()
        widget = self.canvases[idx].get_tk_widget()
        widget.pack(side="top", fill="both", expand=True)
        self.show_toolbar(idx)

    def reset_zoom(self):
        if self.zoomed_panel is None:
            return
        self.hide_toolbar()
        for canvas in self.canvases:
            canvas.get_tk_widget().pack_forget()
        for i, canvas in enumerate(self.canvases):
            widget = canvas.get_tk_widget()
            row = i // 2
            col = i % 2
            widget.grid(row=row, column=col, sticky="nsew", padx=2, pady=2)
        self.zoomed_panel = None

    def show_toolbar(self, idx):
        self.hide_toolbar()
        self.toolbar_frame = tk.Frame(self.graph_frame, bg="#e0e0e0")
        self.toolbar_frame.pack(side="bottom", fill="x")
        canvas = self.canvases[idx]
        toolbar = NavigationToolbar2Tk(canvas, self.toolbar_frame)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")
        self.current_toolbar = toolbar

    def hide_toolbar(self):
        if self.current_toolbar:
            self.current_toolbar.destroy()
            self.current_toolbar = None
        if hasattr(self, 'toolbar_frame') and self.toolbar_frame:
            self.toolbar_frame.destroy()
            self.toolbar_frame = None

if __name__ == "__main__":
    root = tk.Tk()
    app = FlowCytoApp(root)
    root.mainloop()
