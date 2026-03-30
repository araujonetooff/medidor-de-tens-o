import tkinter as tk
from tkinter import ttk, messagebox, Toplevel, filedialog
import cv2
import PIL.Image, PIL.ImageTk
import datetime
import numpy as np
import serial
import serial.tools.list_ports
import time
import math
import json
import os
import threading
import csv
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURAÇÕES GERAIS E FÍSICAS
# =============================================================================
BAUD_RATE = 9600
PASSOS_POR_VOLTA = 2048  # Padrão do 28BYJ-48
PASSO_ROSCA = 0.37  # SEU DADO REAL (0.37 mm por volta)
K_MOLA = 0.40  # Ajuste conforme medição real da mola
VAO_L = 28.0
DIAMETRO_PUNCAO_PADRAO = 2.6
CONFIG_FILE = "hiview_config.json"

# DADOS DO MOTOR
TORQUE_MOTOR_NM = 0.0343
EFICIENCIA_FUSO = 0.30  # Margem de segurança para atrito

RESOLUCOES = {
    "640x480 (VGA)": (640, 480),
    "800x600 (SVGA)": (800, 600),
    "1280x720 (HD)": (1280, 720),
    "1280x960 (SXGA)": (1280, 960),
    "1920x1080 (FHD)": (1920, 1080)
}


# =============================================================================
# CLASSE: RASTREADOR DE OBJETOS (AUTO-TRACKING)
# =============================================================================
class ObjectTracker:
    def __init__(self):
        self.template = None
        self.bbox = None
        self.is_tracking = False
        self.start_y = 0
        self.smooth_x = 0.0
        self.smooth_y = 0.0
        self.pixel_delta = 0.0

    def start(self, frame, bbox):
        x, y, w, h = bbox
        h_img, w_img = frame.shape[:2]
        x = max(0, min(x, w_img - 1))
        y = max(0, min(y, h_img - 1))
        w = min(w, w_img - x)
        h = min(h, h_img - y)

        if w < 10 or h < 10:
            print("ERRO: Área muito pequena.")
            return

        crop = frame[y:y + h, x:x + w]
        self.template = cv2.GaussianBlur(crop, (5, 5), 0)
        self.bbox = (x, y, w, h)
        self.smooth_x = float(x)
        self.smooth_y = float(y)
        self.start_y = y + (h / 2)
        self.is_tracking = True
        self.pixel_delta = 0.0
        print(f"Tracker FIXADO em: {self.bbox}")

    def update(self, frame):
        if not self.is_tracking: return False
        x, y, w, h = self.bbox
        h_img, w_img = frame.shape[:2]
        margin = 40
        y1 = max(0, y - margin)
        y2 = min(h_img, y + h + margin)
        x1 = max(0, x - margin)
        x2 = min(w_img, x + w + margin)
        search_area = frame[y1:y2, x1:x2]

        try:
            search_area_blur = cv2.GaussianBlur(search_area, (5, 5), 0)
            res = cv2.matchTemplate(search_area_blur, self.template, cv2.TM_CCOEFF_NORMED)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

            if max_val < 0.4: return True

            raw_x = x1 + max_loc[0]
            raw_y = y1 + max_loc[1]
            dist = math.sqrt((raw_x - self.smooth_x) ** 2 + (raw_y - self.smooth_y) ** 2)
            if dist > 30: return True

            alpha = 0.25
            self.smooth_x = (self.smooth_x * (1 - alpha)) + (raw_x * alpha)
            self.smooth_y = (self.smooth_y * (1 - alpha)) + (raw_y * alpha)
            final_x = int(round(self.smooth_x))
            final_y = int(round(self.smooth_y))
            self.bbox = (final_x, final_y, w, h)
            center_y = final_y + (h / 2)
            self.pixel_delta = abs(center_y - self.start_y)
            return True
        except Exception as e:
            print(f"Erro no Tracker: {e}")
            return False

    def draw(self, frame, state_color):
        if self.bbox:
            x, y, w, h = self.bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), state_color, 1)
            if self.is_tracking:
                cx = int(x + w / 2)
                cy = int(y + h / 2)
                cv2.line(frame, (cx - 5, cy), (cx + 5, cy), state_color, 1)
                cv2.line(frame, (cx, cy - 5), (cx, cy + 5), state_color, 1)
            else:
                cv2.putText(frame, "Ajustar", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, state_color, 1)
        return frame


# =============================================================================
# THREAD DE VÍDEO
# =============================================================================
class VideoThread:
    def __init__(self, camera_index=0, width=1280, height=960):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.start_camera()

    def start_camera(self):
        if self.cap is not None: self.cap.release()
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened(): self.cap = cv2.VideoCapture(self.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        actual_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if actual_w > 0: self.width = int(actual_w); self.height = int(actual_h)
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self.update, daemon=True)
            self.thread.start()

    def update(self):
        while self.running:
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    with self.lock: self.frame = frame
            else:
                time.sleep(0.1)

    def get_frame(self):
        with self.lock: return self.frame.copy() if self.frame is not None else None

    def change_source(self, index, width, height):
        self.camera_index = index
        self.width = width
        self.height = height
        self.start_camera()

    def stop(self):
        self.running = False
        if self.cap: self.cap.release()


# =============================================================================
# GUI COMPONENTS
# =============================================================================
class CollapsibleSection(tk.Frame):
    def __init__(self, parent, title="", expanded=False, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        self.expanded = expanded
        self.icon_var = tk.StringVar()
        self.title_text = title
        self.update_icon()
        self.btn_toggle = tk.Button(self, textvariable=self.icon_var, command=self.toggle, bg="#80CBC4", fg="#004D40",
                                    font=("Segoe UI", 10, "bold"), relief="flat", anchor="w", padx=10)
        self.btn_toggle.pack(fill="x", pady=1)
        self.content_frame = tk.Frame(self, bg="#f0f0f0")
        if self.expanded: self.content_frame.pack(fill="x", expand=True, padx=5, pady=5)

    def update_icon(self):
        arrow = "▼" if self.expanded else "▶"
        self.icon_var.set(f"{arrow}  {self.title_text}")

    def toggle(self):
        self.expanded = not self.expanded
        self.update_icon()
        if self.expanded:
            self.content_frame.pack(fill="x", expand=True, padx=5, pady=5)
        else:
            self.content_frame.pack_forget()
        try:
            self.master.master.master.update_scroll_region()
        except:
            pass


class ScrollableFrame(tk.Frame):
    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)
        self.canvas = tk.Canvas(self, borderwidth=0, background="#f0f0f0")
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollable_window = tk.Frame(self.canvas, bg="#f0f0f0")
        self.scrollable_window.bind("<Configure>",
                                    lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas_frame = self.canvas.create_window((0, 0), window=self.scrollable_window, anchor="nw")
        self.canvas.bind('<Configure>', self.on_canvas_configure)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

    def on_canvas_configure(self, event):
        self.canvas.itemconfig(self.canvas_frame, width=event.width)

    def update_scroll_region(self):
        self.scrollable_window.update_idletasks()
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))


# =============================================================================
# APLICATIVO PRINCIPAL
# =============================================================================
class App:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        self.window.geometry("1280x760")
        self.window.protocol("WM_DELETE_WINDOW", self.on_close)

        # Propriedades
        self.mat_props = {
            "modo": "puncao",
            "tipo_amostra": "retangular",
            "base": 10.0,
            "altura": 3.0,
            "diametro_amostra": 3.0,
            "diametro_puncao": DIAMETRO_PUNCAO_PADRAO,
            "modulo_elasticidade": 2.0  # Valor Padrão (GPa)
        }

        self.config = self.load_config()

        # CÁLCULO DA FORÇA MÁXIMA TEÓRICA DO MOTO
        passo_metros = PASSO_ROSCA / 1000.0
        self.forca_max_teorica = (2 * math.pi * TORQUE_MOTOR_NM * EFICIENCIA_FUSO) / passo_metros

        self.arduino = None
        self.passos_lidos_comando_atual = 0
        self.ultimo_comando_direcao = 'U'

        self.rotations = 0.0
        self.distance = 0.0
        self.visual_distance = 0.0
        self.force = 0.0
        self.stress = 0.0
        self.strain = 0.0
        self.strain_motor = 0.0  #variável para strain do motor
        self.stress_hooke = 0.0

        self.is_recording = False
        self.video_writer = None
        self.coletando_dados = False
        self.janela_grafico = None

        self.tracker_state = 0
        self.tracker = ObjectTracker()
        self.roi_start = None
        self.roi_current = None
        self.drag_start_pos = None

        self.current_cam_index = 0
        self.current_res_name = "1280x960 (SXGA)"
        w, h = RESOLUCOES[self.current_res_name]
        self.video_thread = VideoThread(camera_index=self.current_cam_index, width=w, height=h)

        self.scale_px_mm = self.config.get("scale_px_mm", 35.5)
        self.limit_max_dist = self.config.get("limit_max_dist", None)

        self.show_grid = tk.BooleanVar(value=False)
        self.calibration_active = False
        self.var_flip_h = tk.BooleanVar()
        self.var_flip_v = tk.BooleanVar()
        self.var_gray = tk.BooleanVar()
        self.var_binary = tk.BooleanVar()
        self.var_invert = tk.BooleanVar()

        self.connect_arduino()
        self.limpar_dados()

        # Layout
        self.main_container = tk.PanedWindow(window, orient=tk.HORIZONTAL)
        self.main_container.pack(fill=tk.BOTH, expand=True)
        self.sidebar_container = tk.Frame(self.main_container, width=380, bg="#f0f0f0")
        self.main_container.add(self.sidebar_container, stretch="never")
        self.sidebar = ScrollableFrame(self.sidebar_container)
        self.sidebar.pack(fill="both", expand=True)
        self.video_frame_area = tk.Frame(self.main_container, bg="#202020")
        self.main_container.add(self.video_frame_area, stretch="always")
        self.lbl_video = tk.Label(self.video_frame_area, bg="#202020")
        self.lbl_video.pack(expand=True, fill="both")

        self.lbl_video.bind("<Button-1>", self.on_mouse_down)
        self.lbl_video.bind("<B1-Motion>", self.on_mouse_drag)
        self.lbl_video.bind("<ButtonRelease-1>", self.on_mouse_up)

        self.create_sidebar_content()
        self.delay = 33
        self.update_gui_loop()
        self.window.mainloop()

    def load_config(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    data = json.load(f)
                    if "mat_props" in data: self.mat_props = data["mat_props"]
                    return data
            except:
                pass
        return {}

    def save_config(self):
        data = {
            "scale_px_mm": self.scale_px_mm,
            "limit_max_dist": self.limit_max_dist,
            "mat_props": self.mat_props,
            "last_date": datetime.datetime.now().strftime("%Y-%m-%d")
        }
        with open(CONFIG_FILE, "w") as f: json.dump(data, f)

    def connect_arduino(self):
        ports = list(serial.tools.list_ports.comports())
        self.arduino = None
        for p in ports:
            try:
                self.arduino = serial.Serial(p.device, BAUD_RATE, timeout=0.1)
                time.sleep(2)
                print(f"Conectado em {p.device}")
                return
            except:
                pass
        print("Arduino Off.")

    def create_sidebar_content(self):
        parent = self.sidebar.scrollable_window

        # DISPOSITIVO
        sec_cam = CollapsibleSection(parent, title="Dispositivo / Câmera", expanded=True)
        sec_cam.pack(fill="x", pady=2)
        frm_cam = sec_cam.content_frame
        tk.Label(frm_cam, text="Selecionar Câmera (Index):").pack(anchor="w", padx=2)
        camera_indices = [str(i) for i in range(4)]
        self.cb_cam = ttk.Combobox(frm_cam, values=camera_indices, state="readonly", width=10)
        self.cb_cam.set(str(self.current_cam_index))
        self.cb_cam.pack(fill="x", padx=5, pady=(0, 5))
        self.cb_cam.bind("<<ComboboxSelected>>", self.mudar_camera)
        tk.Label(frm_cam, text="Selecionar Resolução:").pack(anchor="w", padx=2)
        self.cb_res = ttk.Combobox(frm_cam, values=list(RESOLUCOES.keys()), state="readonly")
        self.cb_res.set(self.current_res_name)
        self.cb_res.pack(fill="x", padx=5, pady=(0, 5))
        self.cb_res.bind("<<ComboboxSelected>>", self.mudar_resolucao)

        # MONITORAMENTO
        frame_display = tk.Frame(parent, bg="black", bd=2, relief="sunken")
        frame_display.pack(fill="x", padx=5, pady=10)
        tk.Label(frame_display, text="MONITORAMENTO", fg="gray", bg="black", font=("Arial", 7)).pack(pady=1)
        self.lbl_rotacao = tk.Label(frame_display, text="ROT: 0.00", font=("Consolas", 12), fg="#00FF00", bg="black")
        self.lbl_rotacao.pack(anchor="e", padx=5)
        self.lbl_distancia = tk.Label(frame_display, text="DIST(Motor): 0.00 mm", font=("Consolas", 12), fg="#00FFFF",
                                      bg="black")
        self.lbl_distancia.pack(anchor="e", padx=5)
        self.lbl_dist_visual = tk.Label(frame_display, text="FLECHA(Cam): 0.00 mm", font=("Consolas", 12), fg="#FFA500",
                                        bg="black")
        self.lbl_dist_visual.pack(anchor="e", padx=5)
        self.lbl_forca = tk.Label(frame_display, text="F. RESTANTE: 0.00 N", font=("Consolas", 12, "bold"),
                                  fg="#FF5555", bg="black")
        self.lbl_forca.pack(anchor="e", padx=5, pady=(5, 0))
        self.lbl_tensao = tk.Label(frame_display, text="TENSÃO (E): 0.00 MPa", font=("Consolas", 12, "bold"),
                                   fg="white", bg="black")
        self.lbl_tensao.pack(anchor="e", padx=5)

        # TABELA
        sec_table = CollapsibleSection(parent, title="Tabela de Dados", expanded=True)
        sec_table.pack(fill="x", pady=2)
        frm_table = sec_table.content_frame
        cols = ("Def%", "Flecha", "PosMotor", "F_Rest")
        self.tree = ttk.Treeview(frm_table, columns=cols, show='headings', height=6)
        self.tree.heading("Def%", text="Def(mm/mm)")
        self.tree.column("Def%", width=50, anchor="center")
        self.tree.heading("Flecha", text="Fle(mm)")
        self.tree.column("Flecha", width=55, anchor="center")
        self.tree.heading("PosMotor", text="Mot(mm)")
        self.tree.column("PosMotor", width=65, anchor="center")
        self.tree.heading("F_Rest", text="F.Rest(N)")
        self.tree.column("F_Rest", width=55, anchor="center")
        vsb = ttk.Scrollbar(frm_table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        # GRÁFICO E DADOS
        sec_result = CollapsibleSection(parent, title="Gráfico e Dados", expanded=True)
        sec_result.pack(fill="x", pady=2)
        frm_res = sec_result.content_frame
        tk.Button(frm_res, text="Ver Gráfico (Tensão x Deformação)", command=self.abrir_grafico_plot,
                  bg="#E0F7FA").pack(
            fill="x", pady=2)
        tk.Button(frm_res, text="Configurar Material (E)", command=self.abrir_janela_propriedades,
                  bg="#F0F4C3").pack(fill="x", pady=2)
        tk.Button(frm_res, text="Salvar Dados (.csv)", command=self.salvar_dados_csv, bg="#FFF9C4").pack(fill="x",
                                                                                                           pady=2)
        tk.Button(frm_res, text="Salvar Gráfico (.png)", command=self.salvar_grafico_imagem, bg="#C8E6C9").pack(
            fill="x", pady=2)
        tk.Button(frm_res, text="🗑 Limpar Dados", command=self.limpar_dados, bg="#FFCCBC").pack(fill="x", pady=2)

        # CONTROLE MANUAL
        sec_manual = CollapsibleSection(parent, title="Controle Manual", expanded=True)
        sec_manual.pack(fill="x", pady=2)
        frm_man = sec_manual.content_frame

        # –– NOVOS BOTÕES DE INICIAR / PARAR ENSAIO ––
        tk.Label(frm_man, text="Controle do Ensaio (Dados):", font=("Arial", 8, "bold")).pack(anchor="w", pady=(5, 2))
        f_ensaio = tk.Frame(frm_man)
        f_ensaio.pack(fill="x", pady=2)
        self.btn_iniciar = tk.Button(f_ensaio, text="▶ INICIAR", command=self.iniciar_ensaio, bg="#C5E1A5", width=15)
        self.btn_iniciar.pack(side="left", padx=2, expand=True)
        self.btn_parar = tk.Button(f_ensaio, text="⏹ PARAR", command=self.parar_ensaio, bg="#EF9A9A", width=15,
                                   state="disabled")
        self.btn_parar.pack(side="left", padx=2, expand=True)

        tk.Label(frm_man, text="Movimento do Motor:", font=("Arial", 8, "bold")).pack(anchor="w", pady=(10, 2))
        f_inp = tk.Frame(frm_man)
        f_inp.pack(fill="x", pady=2)
        tk.Label(f_inp, text="Voltas:").pack(side="left")
        self.entry_voltas = tk.Entry(f_inp, width=8)
        self.entry_voltas.insert(0, "1")
        self.entry_voltas.pack(side="left", padx=5)

        f_btn = tk.Frame(frm_man)
        f_btn.pack(fill="x", pady=2)
        tk.Button(f_btn, text="▲ Subir", command=self.comando_subir, bg="#BBDEFB").pack(side="left", expand=True,
                                                                                        fill="x")
        tk.Button(f_btn, text="STOP", command=self.comando_parar, bg="#D32F2F", fg="white").pack(side="left",
                                                                                                 expand=True, fill="x")
        tk.Button(f_btn, text="▼ Descer", command=self.comando_descer, bg="#BBDEFB").pack(side="left", expand=True,
                                                                                          fill="x")

        tk.Label(frm_man, text="Segurança e Reset:", font=("Arial", 8, "bold")).pack(anchor="w", pady=(10, 2))

        f_row1 = tk.Frame(frm_man)
        f_row1.pack(fill="x", pady=2)
        tk.Button(f_row1, text="⌖ Definir Zero", command=self.definir_zero, bg="#FFF9C4", width=15).pack(side="left",
                                                                                                         padx=2,
                                                                                                         expand=True)
        tk.Button(f_row1, text="HOME (Recuar)", command=self.comando_home, bg="#FFCC80", width=15).pack(side="left",
                                                                                                          padx=2,
                                                                                                          expand=True)

        f_row2 = tk.Frame(frm_man)
        f_row2.pack(fill="x", pady=2)
        tk.Button(f_row2, text="Definir Limite", command=self.definir_limite_popup, bg="#FFAB91", width=15).pack(
            side="left", padx=2, expand=True)
        tk.Button(f_row2, text="Apagar Lim", command=self.apagar_limites, bg="#BCAAA4", width=15).pack(side="left",
                                                                                                         padx=2,
                                                                                                         expand=True)

        # MEDIÇÃO AUTOMÁTICA
        sec_auto = CollapsibleSection(parent, title="Medição Visual ", expanded=True)
        sec_auto.pack(fill="x", pady=2)
        frm_auto = sec_auto.content_frame
        tk.Button(frm_auto, text="1. Selecionar Área", command=self.ativar_selecao_roi, bg="#BBDEFB").pack(fill="x",
                                                                                                           pady=2)
        self.btn_fix_tracker = tk.Button(frm_auto, text="2. Fixar Tracker", command=self.fixar_tracker, bg="#C5E1A5",
                                         state="disabled")
        self.btn_fix_tracker.pack(fill="x", pady=2)
        tk.Button(frm_auto, text="Redefinir Tracker", command=self.redefinir_tracker, bg="#FFCDD2").pack(fill="x",
                                                                                                         pady=2)

        # CALIBRAÇÃO
        sec_calib = CollapsibleSection(parent, title="Calibração", expanded=False)
        sec_calib.pack(fill="x", pady=2)
        frm_calib = sec_calib.content_frame
        tk.Checkbutton(frm_calib, text="Mostrar Régua Adaptativa", variable=self.show_grid).pack(anchor="w")
        tk.Button(frm_calib, text="🛠 Calibrar (px/mm)", command=self.abrir_gerenciador_calibracao, bg="#E1BEE7").pack(
            fill="x", pady=5)
        self.lbl_escala_atual = tk.Label(frm_calib, text=f"Escala: {self.scale_px_mm:.2f} px/mm", fg="blue")
        self.lbl_escala_atual.pack()

        # MÍDIA
        sec_media = CollapsibleSection(parent, title="Mídia", expanded=False)
        sec_media.pack(fill="x", pady=2)
        frm_med = sec_media.content_frame
        tk.Button(frm_med, text="Foto", command=self.take_photo, height=2).pack(fill="x", pady=2)
        self.btn_video = tk.Button(frm_med, text="Gravar Vídeo", command=self.toggle_video, height=2)
        self.btn_video.pack(fill="x", pady=2)

        # FILTROS
        sec_view = CollapsibleSection(parent, title="Imagem", expanded=False)
        sec_view.pack(fill="x", pady=2)
        frm_view = sec_view.content_frame
        tk.Checkbutton(frm_view, text="Espelhar Horizontal", variable=self.var_flip_h).pack(anchor="w")
        tk.Checkbutton(frm_view, text="Espelhar Vertical", variable=self.var_flip_v).pack(anchor="w")
        tk.Checkbutton(frm_view, text="Inverter Cores", variable=self.var_invert).pack(anchor="w")
        tk.Checkbutton(frm_view, text="Binário", variable=self.var_binary).pack(anchor="w")

    def mudar_camera(self, event=None):
        try:
            index = int(self.cb_cam.get())
            if index != self.current_cam_index:
                self.current_cam_index = index
                w, h = RESOLUCOES[self.current_res_name]
                self.video_thread.change_source(index, w, h)
                self.redefinir_tracker()
        except:
            pass

    def mudar_resolucao(self, event=None):
        selection = self.cb_res.get()
        if selection in RESOLUCOES:
            self.current_res_name = selection
            w, h = RESOLUCOES[selection]
            self.video_thread.change_source(self.current_cam_index, w, h)
            if self.tracker.is_tracking: self.redefinir_tracker()

    # --- INÍCIO E FIM DO ENSAIO ---
    def iniciar_ensaio(self):
        self.limpar_dados()
        self.abrir_grafico_plot()
        self.coletando_dados = True
        self.btn_iniciar.config(state="disabled")
        self.btn_parar.config(state="normal")
        print("Ensaio Iniciado - Coletando Dados")

    def parar_ensaio(self):
        self.coletando_dados = False
        self.btn_iniciar.config(state="normal")
        self.btn_parar.config(state="disabled")
        print("Ensaio Parado - Aquisição de Dados Congelada")

    # --- CONTROLE DE MOTOR E SEGURANÇA ---
    def comando_subir(self):
        try:
            v = float(self.entry_voltas.get())
        except:
            v = 1.0

        dist_estimada = self.distance + (v * PASSO_ROSCA)
        if self.limit_max_dist is not None and dist_estimada > self.limit_max_dist:
            messagebox.showwarning("Limite Atingido", f"Movimento bloqueado!\nLimite: {self.limit_max_dist:.2f} mm.")
            return

        if self.arduino:
            self.passos_lidos_comando_atual = 0
            self.ultimo_comando_direcao = 'U'
            self.arduino.write(f"U{v}\n".encode())

    def comando_descer(self):
        try:
            v = float(self.entry_voltas.get())
        except:
            v = 1.0
        if self.arduino:
            self.passos_lidos_comando_atual = 0
            self.ultimo_comando_direcao = 'H'
            self.arduino.write(f"H{v}\n".encode())

    def comando_parar(self):
        if self.arduino:
            for _ in range(3): self.arduino.write(b'S\n'); time.sleep(0.05)

    def comando_home(self):
        if self.rotations > 0.01:
            voltas_para_voltar = self.rotations
            if self.arduino:
                self.arduino.write(f"A{voltas_para_voltar}\n".encode())
        else:
            try:
                v = float(self.entry_voltas.get())
            except:
                v = 1.0
            if self.arduino: self.arduino.write(f"H{v}\n".encode())

    # --- DEFINIÇÃO DE LIMITES ---
    def definir_zero(self):
        self.rotations = 0.0
        self.distance = 0.0
        self.force = 0.0
        self.stress = 0.0
        self.strain = 0.0
        self.strain_motor = 0.0
        self.visual_distance = 0.0
        self.passos_lidos_comando_atual = 0
        if self.tracker.is_tracking and self.tracker.bbox:
            _, y, _, h = self.tracker.bbox
            self.tracker.start_y = y + (h / 2)
            self.tracker.pixel_delta = 0.0
        self.limpar_dados()
        self.atualizar_labels()
        messagebox.showinfo("Zero", "Telemetria Zerada (Posição = 0).")

    def definir_limite_popup(self):
        def salvar():
            try:
                self.limit_max_dist = float(ent.get())
                self.save_config()
                win.destroy()
                messagebox.showinfo("Sucesso", f"Limite definido: {self.limit_max_dist:.2f} mm")
            except:
                pass

        win = Toplevel(self.window)
        win.title("Definir Limite")
        tk.Label(win, text="Máx (mm):").pack()
        ent = tk.Entry(win)
        val = str(self.limit_max_dist) if self.limit_max_dist is not None else "0"
        ent.insert(0, val)
        ent.pack()
        tk.Button(win, text="Salvar", command=salvar).pack()

    def apagar_limites(self):
        self.limit_max_dist = None
        self.save_config()
        messagebox.showinfo("Limites", "Limites APAGADOS.\nMovimento livre.")

    def processar_serial_arduino(self):
        if self.arduino and self.arduino.in_waiting > 0:
            try:
                line = self.arduino.readline().decode('utf-8', errors='ignore').strip()
                if line and (line.startswith("P:") or line.startswith("FIM:")):
                    partes = line.split(":")
                    if len(partes) > 1:
                        passos = int(partes[1])
                        delta = passos - self.passos_lidos_comando_atual
                        self.passos_lidos_comando_atual = passos
                        voltas = delta / PASSOS_POR_VOLTA
                        if self.ultimo_comando_direcao == 'H':
                            self.rotations -= voltas
                        else:
                            self.rotations += voltas
                        self.calcular_fisica()
                        if line.startswith("FIM:"): self.passos_lidos_comando_atual = 0
            except:
                pass

    # --- CONFIGURAÇÕES DO MATERIAL ---
    def abrir_janela_propriedades(self):
        win = Toplevel(self.window)
        win.title("Propriedades")
        tk.Label(win, text="Cálculo:").pack()
        var_modo = tk.StringVar(value=self.mat_props["modo"])
        tk.Radiobutton(win, text="Punção", variable=var_modo, value="puncao").pack()
        tk.Radiobutton(win, text="Flexão", variable=var_modo, value="flexao").pack()

        tk.Label(win, text="Geometria:").pack()
        var_tipo = tk.StringVar(value=self.mat_props["tipo_amostra"])
        frm_t = tk.Frame(win)
        frm_t.pack()
        tk.Radiobutton(frm_t, text="Retangular", variable=var_tipo, value="retangular").pack(side="left")
        tk.Radiobutton(frm_t, text="Circular", variable=var_tipo, value="circular").pack(side="left")

        frm_inp = tk.Frame(win)
        frm_inp.pack()
        tk.Label(frm_inp, text="Base (b):").grid(row=0, column=0)
        e_b = tk.Entry(frm_inp, width=8)
        e_b.grid(row=0, column=1)
        e_b.insert(0, str(self.mat_props["base"]))
        tk.Label(frm_inp, text="Altura (h):").grid(row=1, column=0)
        e_h = tk.Entry(frm_inp, width=8)
        e_h.grid(row=1, column=1)
        e_h.insert(0, str(self.mat_props["altura"]))
        tk.Label(frm_inp, text="Diam. Amostra:").grid(row=2, column=0)
        e_d = tk.Entry(frm_inp, width=8)
        e_d.grid(row=2, column=1)
        e_d.insert(0, str(self.mat_props["diametro_amostra"]))
        tk.Label(frm_inp, text="Diam. Punção:").grid(row=3, column=0)
        e_dp = tk.Entry(frm_inp, width=8)
        e_dp.grid(row=3, column=1)
        e_dp.insert(0, str(self.mat_props["diametro_puncao"]))

        tk.Label(frm_inp, text="Módulo E (GPa):").grid(row=4, column=0)
        e_mod = tk.Entry(frm_inp, width=8)
        e_mod.grid(row=4, column=1)
        e_mod.insert(0, str(self.mat_props.get("modulo_elasticidade", 2.0)))

        def confirmar():
            try:
                def get_val(entry):
                    return float(entry.get().replace(',', '.'))

                self.mat_props["modo"] = var_modo.get()
                self.mat_props["tipo_amostra"] = var_tipo.get()
                self.mat_props["base"] = get_val(e_b)
                self.mat_props["altura"] = get_val(e_h)
                self.mat_props["diametro_amostra"] = get_val(e_d)
                self.mat_props["diametro_puncao"] = get_val(e_dp)
                self.mat_props["modulo_elasticidade"] = get_val(e_mod)
                self.save_config()
                win.destroy()
            except ValueError:
                messagebox.showerror("Erro", "Valor inválido!\nUse números (ex: 3.5 ou 3,5).")
            except Exception as e:
                messagebox.showerror("Erro", str(e))

        tk.Button(win, text="OK", command=confirmar).pack(pady=10)

    # --------------------------------------------------------------------------------
    # GRÁFICO: TENSÃO X DEFORMAÇÃO
    # --------------------------------------------------------------------------------
    def abrir_grafico_plot(self):
        if self.janela_grafico is not None and tk.Toplevel.winfo_exists(self.janela_grafico):
            self.janela_grafico.lift()
            return

        self.janela_grafico = Toplevel(self.window)
        self.janela_grafico.title("Gráfico: Tensão vs. Deformação")

        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)

        self.ax.set_xlabel("Deformação Específica (mm/mm)")
        self.ax.set_ylabel("Tensão (MPa)")
        self.ax.set_title("Curva Tensão vs Deformação")

        self.ax.grid(True, linestyle='--', alpha=0.6)

        # Linha Tracejada Azul: Comparativo (Deformação Teórica pelo Motor)
        self.line_ref, = self.ax.plot([], [], 'b--', linewidth=1.5, label="Teórico (Motor)")

        # Linha Principal: Medição Real Óptica
        self.line_plot, = self.ax.plot([], [], 'k-', linewidth=2, label="Medido (Tracker)")

        self.ax.legend()

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=self.janela_grafico)
        self.canvas_plot.draw()
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def atualizar_grafico(self):
        if self.janela_grafico is not None and tk.Toplevel.winfo_exists(self.janela_grafico):
            if len(self.dados_x) > 0:
                # Eixo Y sempre é Tensão
                y_tensao = self.dados_y

                # Eixos X (Deformação Visual e Deformação Motor)
                x_medido = self.dados_x
                x_teorico = self.dados_strain_motor[:len(y_tensao)]

                self.line_plot.set_data(x_medido, y_tensao)
                self.line_ref.set_data(x_teorico, y_tensao)

                max_x = max(max(x_medido) if x_medido else 0, max(x_teorico) if x_teorico else 0)
                max_y = max(y_tensao) if y_tensao else 0

                if max_x == 0: max_x = 0.01
                if max_y == 0: max_y = 0.01

                self.ax.set_xlim(0, max_x * 1.1)
                self.ax.set_ylim(0, max_y * 1.1)

            self.canvas_plot.draw_idle()

    def salvar_grafico_imagem(self):
        if self.janela_grafico is None or not tk.Toplevel.winfo_exists(self.janela_grafico):
            messagebox.showwarning("Erro", "O gráfico não está aberto.")
            return
        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("Imagens PNG", "*.png"), ("Todos", "*.*")],
            initialfile=f"grafico_tensao_def_{datetime.datetime.now().strftime('%H%M%S')}.png",
            title="Salvar Gráfico"
        )
        if filename:
            try:
                self.fig.savefig(filename, dpi=300)
                messagebox.showinfo("Sucesso", f"Gráfico salvo com sucesso!")
            except Exception as e:
                messagebox.showerror("Erro", str(e))

    def salvar_dados_csv(self):
        if not self.dados_x:
            messagebox.showwarning("Aviso", "Não há dados coletados para salvar.")
            return

        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("Planilha CSV", "*.csv"), ("Todos", "*.*")],
            initialfile=f"dados_ensaio_{datetime.datetime.now().strftime('%H%M%S')}.csv",
            title="Salvar Tabela de Dados"
        )
        if filename:
            try:
                with open(filename, mode='w', newline='') as file:
                    writer = csv.writer(file, delimiter=';')
                    writer.writerow(
                        ["Index", "Def_Medida_Tracker", "Def_Teorica_Motor", "Flecha_Visual_mm", "Pos_Motor_mm",
                         "Forca_Restante_N", "Tensao_MPa"])
                    for i in range(len(self.dados_x)):
                        def_tracker = self.dados_x[i] if i < len(self.dados_x) else 0
                        def_motor = self.dados_strain_motor[i] if i < len(self.dados_strain_motor) else 0
                        flecha = self.dados_deflection[i] if i < len(self.dados_deflection) else 0
                        pos_mot = self.dados_motor_pos[i] if i < len(self.dados_motor_pos) else 0
                        forca = self.dados_force[i] if i < len(self.dados_force) else 0
                        tensao = self.dados_y[i] if i < len(self.dados_y) else 0

                        writer.writerow([
                            i,
                            str(def_tracker).replace('.', ','),
                            str(def_motor).replace('.', ','),
                            str(flecha).replace('.', ','),
                            str(pos_mot).replace('.', ','),
                            str(forca).replace('.', ','),
                            str(tensao).replace('.', ',')
                        ])
                messagebox.showinfo("Sucesso", f"Dados salvos com sucesso!")
            except Exception as e:
                messagebox.showerror("Erro", f"Erro ao salvar arquivo: {e}")

    def calcular_fisica(self):
        posicao_puncao_mm = self.rotations * PASSO_ROSCA
        self.distance = posicao_puncao_mm
        flecha = self.visual_distance
        forca_contra_mola = posicao_puncao_mm * K_MOLA

        forca_liquida = self.forca_max_teorica - forca_contra_mola
        if forca_liquida < 0: forca_liquida = 0.0
        self.force = forca_liquida

        L = VAO_L
        modo = self.mat_props["modo"]
        tipo = self.mat_props["tipo_amostra"]

        # --- CÁLCULO DA DEFORMAÇÃO (monitorada) ---
        if modo == "puncao":
            h = self.mat_props["altura"]
            self.strain = (flecha / h) if h > 0 else flecha
            self.strain_motor = (self.distance / h) if h > 0 else self.distance
        else:  # Flexão
            if tipo == "retangular":
                h = self.mat_props["altura"]
                self.strain = (6 * flecha * h) / (L ** 2)
                self.strain_motor = (6 * self.distance * h) / (L ** 2)
            elif tipo == "circular":
                d = self.mat_props["diametro_amostra"]
                self.strain = (6 * flecha * d) / (L ** 2)
                self.strain_motor = (6 * self.distance * d) / (L ** 2)

        # --- CÁLCULO DA TENSÃO ---
        modulo_mpa = self.mat_props.get("modulo_elasticidade", 2.0) * 1000.0
        self.stress_hooke = modulo_mpa * self.strain
        self.stress = self.stress_hooke

        self.atualizar_labels()

    def atualizar_labels(self):
        self.lbl_rotacao.config(text=f"ROT: {self.rotations:.2f}")
        self.lbl_distancia.config(text=f"DIST: {self.distance:.2f} mm")
        self.lbl_dist_visual.config(text=f"FLECHA: {self.visual_distance:.2f} mm")
        self.lbl_forca.config(text=f"F. RESTANTE: {self.force:.2f} N")
        self.lbl_tensao.config(text=f"TENSÃO (E): {self.stress:.2f} MPa")

    def limpar_dados(self):
        self.dados_x = []  # Deformação Visual (Eixo X principal)
        self.dados_y = []  # Tensão (Eixo Y)
        self.dados_force = []
        self.dados_deflection = []
        self.dados_motor_pos = []
        self.dados_strain_motor = []  # Deformação pelo Motor (Eixo X Secundário)
        if hasattr(self, 'tree'):
            for item in self.tree.get_children(): self.tree.delete(item)
        self.atualizar_grafico()

    def ativar_selecao_roi(self):
        self.tracker_state = 1
        self.tracker.is_tracking = False
        self.tracker.bbox = None
        self.visual_distance = 0.0
        self.atualizar_labels()
        self.btn_fix_tracker.config(state="disabled")
        messagebox.showinfo("Tracker", "Desenhe o retângulo.")

    def fixar_tracker(self):
        if self.tracker.bbox:
            frame = self.video_thread.get_frame()
            if frame is not None:
                self.tracker.start(frame, self.tracker.bbox)
                self.tracker_state = 3
                self.btn_fix_tracker.config(state="disabled")

    def redefinir_tracker(self):
        self.tracker_state = 0
        self.tracker.is_tracking = False
        self.btn_fix_tracker.config(state="disabled")

    def update_gui_loop(self):
        self.processar_serial_arduino()
        frame = self.video_thread.get_frame()
        if frame is not None:
            if self.tracker_state == 3:
                if self.tracker.update(frame):
                    if self.scale_px_mm > 0: self.visual_distance = self.tracker.pixel_delta / self.scale_px_mm; self.calcular_fisica()
            frame = self.process_frame(frame)
            if self.tracker_state == 1 and self.roi_start and self.roi_current:
                cv2.rectangle(frame, self.roi_start, self.roi_current, (0, 255, 255), 2)
            elif self.tracker_state == 2:
                self.tracker.draw(frame, (255, 255, 0))
            elif self.tracker_state == 3:
                self.tracker.draw(frame, (0, 0, 255))

            if self.is_recording and self.video_writer: self.video_writer.write(frame)
            w_c = self.video_frame_area.winfo_width()
            h_c = self.video_frame_area.winfo_height()
            if w_c > 10:
                h, w = frame.shape[:2]
                r = min(w_c / w, h_c / h)
                new_w = int(w * r)
                new_h = int(h * r)
                if new_w > 0 and new_h > 0:
                    img = PIL.ImageTk.PhotoImage(
                        image=PIL.Image.fromarray(cv2.cvtColor(cv2.resize(frame, (new_w, new_h)), cv2.COLOR_BGR2RGB)))
                    self.lbl_video.configure(image=img)
                    self.lbl_video.imgtk = img

            # SALVA OS DADOS APENAS SE "INICIAR ENSAIO" FOI CLICADO
            if self.coletando_dados:
                self.dados_x.append(self.strain)
                self.dados_y.append(self.stress)
                self.dados_deflection.append(self.visual_distance)
                self.dados_force.append(self.force)
                self.dados_motor_pos.append(self.distance)
                self.dados_strain_motor.append(self.strain_motor)

                self.atualizar_grafico()
                self.tree.insert('', 'end',
                                 values=(f"{self.strain:.4f}", f"{self.visual_distance:.2f}", f"{self.distance:.2f}",
                                         f"{self.force:.2f}"))
                self.tree.yview_moveto(1)
        self.window.after(self.delay, self.update_gui_loop)

    def get_real_coords(self, event):
        frame = self.video_thread.get_frame()
        if frame is None: return 0, 0
        h_img, w_img = frame.shape[:2]
        w_widget = self.video_frame_area.winfo_width()
        h_widget = self.video_frame_area.winfo_height()
        if w_widget == 0: return 0, 0
        scale = min(w_widget / w_img, h_widget / h_img)
        display_w = int(w_img * scale)
        display_h = int(h_img * scale)
        offset_x = (w_widget - display_w) // 2
        offset_y = (h_widget - display_h) // 2
        x_click = max(offset_x, min(event.x, offset_x + display_w))
        y_click = max(offset_y, min(event.y, offset_y + display_h))
        return int((x_click - offset_x) / scale), int((y_click - offset_y) / scale)

    def on_mouse_down(self, event):
        rx, ry = self.get_real_coords(event)
        if self.tracker_state == 1:
            self.roi_start = (rx, ry)
        elif self.tracker_state == 2 and self.tracker.bbox:
            x, y, w, h = self.tracker.bbox
            if x <= rx <= x + w and y <= ry <= y + h: self.drag_start_pos = (rx, ry)

    def on_mouse_drag(self, event):
        rx, ry = self.get_real_coords(event)
        if self.tracker_state == 1:
            self.roi_current = (rx, ry)
        elif self.tracker_state == 2 and self.drag_start_pos:
            dx = rx - self.drag_start_pos[0]
            dy = ry - self.drag_start_pos[1]
            x, y, w, h = self.tracker.bbox
            self.tracker.bbox = (x + dx, y + dy, w, h)
            self.drag_start_pos = (rx, ry)

    def on_mouse_up(self, event):
        if self.tracker_state == 1:
            x1, y1 = self.roi_start
            x2, y2 = self.roi_current
            if abs(x2 - x1) > 5: self.tracker.bbox = (min(x1, x2), min(y1, y2), abs(x2 - x1),
                                                      abs(y2 - y1)); self.tracker_state = 2; self.btn_fix_tracker.config(
                state="normal")
            self.roi_start = None
        elif self.tracker_state == 2:
            self.drag_start_pos = None

    def process_frame(self, frame):
        if self.var_flip_h.get(): frame = cv2.flip(frame, 1)
        if self.var_flip_v.get(): frame = cv2.flip(frame, 0)
        if self.var_invert.get(): frame = cv2.bitwise_not(frame)
        if self.var_binary.get():
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, b = cv2.threshold(g, 127, 255, cv2.THRESH_BINARY)
            frame = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
        if self.show_grid.get(): self.draw_ruler(frame)
        if self.calibration_active:
            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2
            cv2.line(frame, (cx - 213, cy), (cx + 213, cy), (0, 255, 0), 2)
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 0), -1)
        px = self.scale_px_mm
        L = 5 if px > 20 else 10
        size = int(L * px)
        cv2.line(frame, (w - 40 - size, h - 20), (w - 40, h - 20), (255, 255, 255), 2)
        cv2.putText(frame, f"{L}mm", (w - 40 - size // 2 - 20, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                    1)
        cv2.putText(frame, f"FLECHA: {self.visual_distance:.2f}mm", (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 1)
        return frame

    def draw_ruler(self, frame):
        try:
            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2
            color = (0, 255, 0)
            cv2.line(frame, (cx, 0), (cx, h), color, 1)
            cv2.line(frame, (0, cy), (w, cy), color, 1)
            px = self.scale_px_mm
            if px <= 0: return

            max_x = int((w / 2) / px)
            for i in range(1, max_x):
                off = int(i * px)
                ln = 15 if i % 10 == 0 else (10 if i % 5 == 0 else 5)
                cv2.line(frame, (cx + off, cy), (cx + off, cy + ln), color, 1)
                cv2.line(frame, (cx - off, cy), (cx - off, cy + ln), color, 1)
                if i % 10 == 0: cv2.putText(frame, str(i), (cx + off - 4, cy + ln + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                            color, 1)

            max_y = int((h / 2) / px)
            for i in range(1, max_y):
                off = int(i * px)
                ln = 15 if i % 10 == 0 else (10 if i % 5 == 0 else 5)
                cv2.line(frame, (cx, cy + off), (cx + ln, cy + off), color, 1)
                cv2.line(frame, (cx, cy - off), (cx + ln, cy - off), color, 1)
                if i % 10 == 0: cv2.putText(frame, str(i), (cx + ln + 2, cy + off + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                            color, 1)
        except:
            pass

    def abrir_gerenciador_calibracao(self):
        win = Toplevel(self.window)
        win.title("Calibração")
        tk.Label(win, text=f"Atual: {self.scale_px_mm:.2f} px/mm").pack(pady=10)

        def iniciar(): win.destroy(); self.iniciar_ferramenta_calibracao()

        tk.Button(win, text="Nova Calibração", command=iniciar).pack()

    def iniciar_ferramenta_calibracao(self):
        self.calibration_active = True
        self.win_calib = Toplevel(self.window)
        tk.Label(self.win_calib, text="Valor Real (mm) da linha verde:").pack()
        self.ent_mm = tk.Entry(self.win_calib)
        self.ent_mm.pack()
        tk.Button(self.win_calib, text="OK", command=self.finalizar_calibracao).pack()

    def finalizar_calibracao(self):
        try:
            mm = float(self.ent_mm.get())
            if mm > 0: self.scale_px_mm = 426.0 / mm; self.save_config(); self.lbl_escala_atual.config(
                text=f"Escala: {self.scale_px_mm:.2f} px/mm")
        except:
            pass
        self.calibration_active = False
        self.win_calib.destroy()

    def take_photo(self):
        frame = self.video_thread.get_frame()
        if frame is not None: cv2.imwrite(f"foto_{datetime.datetime.now().strftime('%H%M%S')}.png",
                                          self.process_frame(frame))

    def toggle_video(self):
        if not self.is_recording:
            self.is_recording = True
            self.btn_video.config(text="⏹ PARAR GRAVAÇÃO", bg="#FFCDD2", fg="red")
            w, h = self.video_thread.width, self.video_thread.height
            self.video_writer = cv2.VideoWriter(f"ensaio_video_{datetime.datetime.now().strftime('%H%M%S')}.avi",
                                                cv2.VideoWriter_fourcc(*'MJPG'), 20.0, (w, h))
        else:
            self.is_recording = False
            self.btn_video.config(text="[ REC ] Gravar Vídeo", bg="#f0f0f0", fg="black")
            if self.video_writer: self.video_writer.release()

    def on_close(self):
        self.video_thread.stop()
        if self.arduino: self.arduino.close()
        self.window.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root, "HiView - Análise de Deformação Mecânica")