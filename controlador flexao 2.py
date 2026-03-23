import tkinter as tk
from tkinter import ttk, messagebox, Toplevel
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
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURAÇÕES CONSTANTES
# =============================================================================
BAUD_RATE = 9600
PASSOS_POR_VOLTA = 2048  # Para motor 28BYJ-48
PASSO_ROSCA = 0.37  # Passo da rosca em mm
K_MOLA = 0.40  # Constante elástica da mola (N/mm)
VAO_L = 28.0  # Vão do gabarito de ensaio (mm)
DIAMETRO_PUNCAO_PADRAO = 2.6  # Diâmetro do Punção em mm
CONFIG_FILE = "hiview_config.json"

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

        # Suavização
        self.smooth_x = 0.0
        self.smooth_y = 0.0
        self.pixel_delta = 0.0

    def start(self, frame, bbox):
        x, y, w, h = bbox
        h_img, w_img = frame.shape[:2]

        # Garantir que as coordenadas estão dentro da imagem
        x = max(0, min(x, w_img - 1))
        y = max(0, min(y, h_img - 1))
        w = min(w, w_img - x)
        h = min(h, h_img - y)

        if w < 10 or h < 10:
            print("ERRO: Área muito pequena. Selecione uma área maior.")
            return

        # Captura do template inicial
        # Blur para eliminar ruido de câmera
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

        # TRAVA 1: ÁREA DE BUSCA RESTRITA
        # Raio de 40 pixels para procura.
        # Impedir salto para longe da fixação.
        margin = 40

        y1 = max(0, y - margin)
        y2 = min(h_img, y + h + margin)
        x1 = max(0, x - margin)
        x2 = min(w_img, x + w + margin)

        search_area = frame[y1:y2, x1:x2]

        try:
            # Blur na área de busca-> evitar o ruído
            search_area_blur = cv2.GaussianBlur(search_area, (5, 5), 0)

            # Procura o template
            res = cv2.matchTemplate(search_area_blur, self.template, cv2.TM_CCOEFF_NORMED)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

            # TRAVA 2: CONFIANÇA MÍNIMA
            # Para semelhança menor que 40% assume que o objeto saiu da posição
            if max_val < 0.4:
                return True  # Mantém a posição antiga sem mexer

            # Calcula a nova posição absoluta
            raw_x = x1 + max_loc[0]
            raw_y = y1 + max_loc[1]

            # TRAVA 3: impedir salto de quadros
            # Calcula a distância que ele tentou se mover
            dist = math.sqrt((raw_x - self.smooth_x) ** 2 + (raw_y - self.smooth_y) ** 2)

            # Se o tracker tentar salta mais de 30 pixels em 1 frame0
            # Movimento ignorado.
            if dist > 30:
                print(f"Pulo detectado ({dist:.1f}px). Ignorando.")
                return True

            # Filtro Suave (Alpha 0.2)
            alpha = 0.2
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
        self.camera_index = index;
        self.width = width;
        self.height = height;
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
        self.btn_toggle = tk.Button(self, textvariable=self.icon_var, command=self.toggle,
                                    bg="#80CBC4", fg="#004D40", font=("Segoe UI", 10, "bold"),
                                    relief="flat", anchor="w", padx=10)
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
# APP PRINCIPAL
# =============================================================================
class App:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)
        self.window.geometry("1280x760")
        self.window.protocol("WM_DELETE_WINDOW", self.on_close)

        self.config = self.load_config()

        # Variáveis de Controle de Motor
        self.passos_lidos_comando_atual = 0
        self.ultimo_comando_direcao = 'U'

        # Variáveis de Estado Físico
        self.arduino = None
        self.rotations = 0.0
        self.distance = 0.0
        self.visual_distance = 0.0
        self.force = 0.0
        self.stress = 0.0
        self.strain = 0.0

        self.is_recording = False
        self.video_writer = None

        # Dados para o Gráfico
        self.dados_x = []
        self.dados_y = []
        self.coletando_dados = False
        self.janela_grafico = None

        # Propriedades do Material
        self.mat_props = {
            "modo": "puncao",  # "flexao" ou "puncao"
            "tipo_amostra": "retangular",
            "base": 10.0,
            "altura": 3.0,
            "diametro_amostra": 3.0,
            "diametro_puncao": DIAMETRO_PUNCAO_PADRAO  # 2.6 mm
        }

        # Tracker
        self.tracker_state = 0
        self.tracker = ObjectTracker()
        self.roi_start = None;
        self.roi_current = None;
        self.drag_start_pos = None

        # Vídeo
        self.current_cam_index = 0
        self.current_res_name = "1280x960 (SXGA)"
        w, h = RESOLUCOES[self.current_res_name]
        self.video_thread = VideoThread(camera_index=self.current_cam_index, width=w, height=h)

        # Configurações
        self.scale_px_mm = self.config.get("scale_px_mm", 35.5)
        self.limit_max_dist = self.config.get("limit_max_dist", 50.0)
        self.show_grid = tk.BooleanVar(value=False)
        self.calibration_active = False

        self.var_flip_h = tk.BooleanVar();
        self.var_flip_v = tk.BooleanVar()
        self.var_gray = tk.BooleanVar();
        self.var_binary = tk.BooleanVar();
        self.var_invert = tk.BooleanVar()

        self.connect_arduino()

        # Layout
        self.main_container = tk.PanedWindow(window, orient=tk.HORIZONTAL)
        self.main_container.pack(fill=tk.BOTH, expand=True)
        self.sidebar_container = tk.Frame(self.main_container, width=360, bg="#f0f0f0")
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
                    return json.load(f)
            except:
                pass
        return {}

    def save_config(self):
        data = {
            "scale_px_mm": self.scale_px_mm,
            "limit_max_dist": self.limit_max_dist,
            "last_date": datetime.datetime.now().strftime("%Y-%m-%d")
        }
        with open(CONFIG_FILE, "w") as f: json.dump(data, f)

    def connect_arduino(self):
        ports = list(serial.tools.list_ports.comports())
        print("Portas:", [p.device for p in ports])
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

        #SEÇÃO 0: DISPOSITIVO (CÂMERA E RESOLUÇÃO)
        sec_cam = CollapsibleSection(parent, title="Dispositivo / Câmera", expanded=True)
        sec_cam.pack(fill="x", pady=2)
        frm_cam = sec_cam.content_frame

        # 1. Seletor de Câmera (Index)
        tk.Label(frm_cam, text="Selecionar Câmera (Index):").pack(anchor="w", padx=2)
        # Lista de índices possíveis (0, 1, 2, 3...)
        camera_indices = [str(i) for i in range(4)]
        self.cb_cam = ttk.Combobox(frm_cam, values=camera_indices, state="readonly", width=10)
        self.cb_cam.set(str(self.current_cam_index))
        self.cb_cam.pack(fill="x", padx=5, pady=(0, 5))
        self.cb_cam.bind("<<ComboboxSelected>>", self.mudar_camera)

        # 2. Seletor de Resolução
        tk.Label(frm_cam, text="Selecionar Resolução:").pack(anchor="w", padx=2)
        self.cb_res = ttk.Combobox(frm_cam, values=list(RESOLUCOES.keys()), state="readonly")
        self.cb_res.set(self.current_res_name)
        self.cb_res.pack(fill="x", padx=5, pady=(0, 5))
        self.cb_res.bind("<<ComboboxSelected>>", self.mudar_resolucao)

        #SEÇÃO 1: MONITORAMENTO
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
        self.lbl_forca = tk.Label(frame_display, text="FORÇA: 0.00 N", font=("Consolas", 12, "bold"), fg="#FF5555",
                                  bg="black")
        self.lbl_forca.pack(anchor="e", padx=5, pady=(5, 0))
        self.lbl_tensao = tk.Label(frame_display, text="TENSÃO: 0.00 MPa", font=("Consolas", 12, "bold"), fg="white",
                                   bg="black")
        self.lbl_tensao.pack(anchor="e", padx=5)

        # SEÇÃO 2: GRÁFICO
        sec_result = CollapsibleSection(parent, title="Gráfico e Dados", expanded=True)
        sec_result.pack(fill="x", pady=2)
        frm_res = sec_result.content_frame
        tk.Button(frm_res, text="📈 Configurar Material / Gráfico", command=self.abrir_janela_propriedades,
                  bg="#E0F7FA").pack(fill="x", pady=2)
        tk.Button(frm_res, text="💾 Salvar Dados (.csv)", command=self.salvar_dados_csv, bg="#FFF9C4").pack(fill="x",
                                                                                                           pady=2)
        tk.Button(frm_res, text="🗑 Limpar Dados", command=self.limpar_dados, bg="#FFCCBC").pack(fill="x", pady=2)

        # SEÇÃO 3: CONTROLE MANUAL
        sec_manual = CollapsibleSection(parent, title="Controle Manual", expanded=True)
        sec_manual.pack(fill="x", pady=2)
        frm_man = sec_manual.content_frame

        f_inp = tk.Frame(frm_man);
        f_inp.pack(fill="x", pady=5)
        tk.Label(f_inp, text="Voltas:").pack(side="left")
        self.entry_voltas = tk.Entry(f_inp, width=8);
        self.entry_voltas.insert(0, "1");
        self.entry_voltas.pack(side="left", padx=5)

        f_btn = tk.Frame(frm_man);
        f_btn.pack(fill="x", pady=5)
        tk.Button(f_btn, text="▲ Subir", command=self.comando_subir, bg="#BBDEFB").pack(side="left", expand=True,
                                                                                        fill="x")
        tk.Button(f_btn, text="STOP", command=self.comando_parar, bg="#D32F2F", fg="white").pack(side="left",
                                                                                                 expand=True, fill="x")
        tk.Button(f_btn, text="▼ Descer", command=self.comando_descer, bg="#BBDEFB").pack(side="left", expand=True,
                                                                                          fill="x")

        tk.Label(frm_man, text="Segurança e Reset:", font=("Arial", 8, "bold")).pack(anchor="w", pady=(10, 2))
        f_row1 = tk.Frame(frm_man);
        f_row1.pack(fill="x", pady=2)

        tk.Button(f_row1, text="⌖ Definir Zero", command=self.definir_zero, bg="#FFF9C4", width=15).pack(side="left",
                                                                                                         padx=2,
                                                                                                         expand=True)
        tk.Button(f_row1, text="Definir Limite", command=self.definir_limite_popup, bg="#FFAB91", width=15).pack(
            side="left", padx=2, expand=True)
        tk.Button(frm_man, text="HOME (Recuar)", command=self.comando_home, bg="#FFCC80", height=2).pack(fill="x",
                                                                                                           pady=5)

        # SEÇÃO 4: MEDIÇÃO AUTOMÁTICA
        sec_auto = CollapsibleSection(parent, title="Medição Visual (Auto)", expanded=True)
        sec_auto.pack(fill="x", pady=2)
        frm_auto = sec_auto.content_frame
        tk.Button(frm_auto, text="1. Selecionar Área", command=self.ativar_selecao_roi, bg="#BBDEFB").pack(fill="x",
                                                                                                           pady=2)
        self.btn_fix_tracker = tk.Button(frm_auto, text="2. Fixar / Iniciar", command=self.fixar_tracker, bg="#C5E1A5",
                                         state="disabled")
        self.btn_fix_tracker.pack(fill="x", pady=2)
        tk.Button(frm_auto, text="Redefinir Tracker", command=self.redefinir_tracker, bg="#FFCDD2").pack(fill="x",
                                                                                                         pady=2)

        # SEÇÃO 5: CALIBRAÇÃO
        sec_calib = CollapsibleSection(parent, title="Calibração", expanded=False)
        sec_calib.pack(fill="x", pady=2)
        frm_calib = sec_calib.content_frame
        tk.Checkbutton(frm_calib, text="Mostrar Régua Adaptativa", variable=self.show_grid).pack(anchor="w")
        tk.Button(frm_calib, text="🛠 Calibrar (px/mm)", command=self.abrir_gerenciador_calibracao, bg="#E1BEE7").pack(
            fill="x", pady=5)
        self.lbl_escala_atual = tk.Label(frm_calib, text=f"Escala: {self.scale_px_mm:.2f} px/mm", fg="blue");
        self.lbl_escala_atual.pack()

        # SEÇÃO 6: MÍDIA
        sec_media = CollapsibleSection(parent, title="Mídia", expanded=False)
        sec_media.pack(fill="x", pady=2)
        frm_med = sec_media.content_frame
        tk.Button(frm_med, text="[ O ] Foto", command=self.take_photo, height=2).pack(fill="x", pady=2)
        self.btn_video = tk.Button(frm_med, text="[ REC ] Vídeo", command=self.toggle_video, height=2);
        self.btn_video.pack(fill="x", pady=2)

        # SEÇÃO 7: FILTROS
        sec_view = CollapsibleSection(parent, title="Imagem", expanded=False)
        sec_view.pack(fill="x", pady=2)
        frm_view = sec_view.content_frame
        tk.Checkbutton(frm_view, text="Espelhar Horizontal", variable=self.var_flip_h).pack(anchor="w")
        tk.Checkbutton(frm_view, text="Espelhar Vertical", variable=self.var_flip_v).pack(anchor="w")
        tk.Checkbutton(frm_view, text="Inverter Cores", variable=self.var_invert).pack(anchor="w")
        tk.Checkbutton(frm_view, text="Binário", variable=self.var_binary).pack(anchor="w")

    def mudar_resolucao(self, event=None):
        """Callback quando o usuário troca a resolução no Combobox"""
        selection = self.cb_res.get()
        if selection in RESOLUCOES:
            self.current_res_name = selection
            w, h = RESOLUCOES[selection]
            print(f"Mudando resolução para: {selection} ({w}x{h})")

            # Reinicia a thread de vídeo com a nova resolução
            self.video_thread.change_source(self.current_cam_index, w, h)

            # Reseta o tracker se estiver ativo para evitar erros de dimensão
            if self.tracker.is_tracking:
                self.redefinir_tracker()

    def mudar_camera(self, event=None):
        """Callback quando o usuário troca o índice da câmera"""
        try:
            # Pega o valor selecionado ("0", "1") e converte para inteiro
            index = int(self.cb_cam.get())
            if index != self.current_cam_index:
                print(f"Trocando para câmera index: {index}")
                self.current_cam_index = index

                # Pega a resolução atual para manter
                w, h = RESOLUCOES[self.current_res_name]

                # Reinicia a thread com a nova câmera
                self.video_thread.change_source(index, w, h)

                # Reseta o tracker para evitar erros
                self.redefinir_tracker()
        except ValueError:
            pass

    # COMUNICAÇÃO ARDUINO
    def comando_subir(self):
        try:
            v = float(self.entry_voltas.get())
        except:
            v = 1.0
        if self.arduino:
            self.passos_lidos_comando_atual = 0;
            self.ultimo_comando_direcao = 'U'
            self.arduino.write(f"U{v}\n".encode())

    def comando_descer(self):
        try:
            v = float(self.entry_voltas.get())
        except:
            v = 1.0
        if self.arduino:
            self.passos_lidos_comando_atual = 0;
            self.ultimo_comando_direcao = 'H'
            self.arduino.write(f"H{v}\n".encode())

    def comando_parar(self):
        if self.arduino: self.arduino.write(b'S\n')

    def comando_home(self):
        if self.arduino: self.arduino.write(b'H\n')
        self.definir_zero()

    # CONFIGURAÇÃO DE MATERIAL E GRÁFICO
    def abrir_janela_propriedades(self):
        win = Toplevel(self.window)
        win.title("Propriedades do Ensaio")
        win.geometry("400x420")

        tk.Label(win, text="1. Método de Cálculo da Tensão:", font=("Arial", 10, "bold")).pack(pady=(10, 5))

        var_modo = tk.StringVar(value=self.mat_props["modo"])
        frm_modo = tk.Frame(win);
        frm_modo.pack()
        tk.Radiobutton(frm_modo, text="Tensão no Punção (F/Area)", variable=var_modo, value="puncao").pack(anchor="w")
        tk.Radiobutton(frm_modo, text="Flexão 3 Pontos (Mecânica)", variable=var_modo, value="flexao").pack(anchor="w")

        tk.Label(win, text="2. Geometria da Amostra:", font=("Arial", 10, "bold")).pack(pady=(15, 5))
        var_tipo = tk.StringVar(value=self.mat_props["tipo_amostra"])
        frm_tipo = tk.Frame(win);
        frm_tipo.pack()
        tk.Radiobutton(frm_tipo, text="Retangular", variable=var_tipo, value="retangular").pack(side="left", padx=10)
        tk.Radiobutton(frm_tipo, text="Circular", variable=var_tipo, value="circular").pack(side="left", padx=10)

        frm_inputs = tk.Frame(win);
        frm_inputs.pack(pady=10)

        # Campos de entrada
        tk.Label(frm_inputs, text="Base (b) [mm]:").grid(row=0, column=0, sticky="e")
        ent_b = tk.Entry(frm_inputs, width=8);
        ent_b.grid(row=0, column=1);
        ent_b.insert(0, str(self.mat_props["base"]))

        tk.Label(frm_inputs, text="Altura (h) [mm]:").grid(row=1, column=0, sticky="e")
        ent_h = tk.Entry(frm_inputs, width=8);
        ent_h.grid(row=1, column=1);
        ent_h.insert(0, str(self.mat_props["altura"]))

        tk.Label(frm_inputs, text="Diâmetro Amostra [mm]:").grid(row=2, column=0, sticky="e")
        ent_d = tk.Entry(frm_inputs, width=8);
        ent_d.grid(row=2, column=1);
        ent_d.insert(0, str(self.mat_props["diametro_amostra"]))

        tk.Label(frm_inputs, text="-----------").grid(row=3, column=1)

        tk.Label(frm_inputs, text="Diâmetro Punção [mm]:").grid(row=4, column=0, sticky="e")
        ent_dp = tk.Entry(frm_inputs, width=8);
        ent_dp.grid(row=4, column=1);
        ent_dp.insert(0, str(self.mat_props["diametro_puncao"]))

        def confirmar():
            try:
                self.mat_props["modo"] = var_modo.get()
                self.mat_props["tipo_amostra"] = var_tipo.get()
                self.mat_props["base"] = float(ent_b.get())
                self.mat_props["altura"] = float(ent_h.get())
                self.mat_props["diametro_amostra"] = float(ent_d.get())
                self.mat_props["diametro_puncao"] = float(ent_dp.get())
                win.destroy()
                self.abrir_grafico_plot()
            except ValueError:
                messagebox.showerror("Erro", "Use apenas números.")

        tk.Button(win, text="Confirmar e Abrir Gráfico", command=confirmar, bg="#C5E1A5", height=2).pack(fill="x",
                                                                                                         padx=20,
                                                                                                         pady=10)

    def abrir_grafico_plot(self):
        if self.janela_grafico is not None and tk.Toplevel.winfo_exists(self.janela_grafico):
            self.janela_grafico.lift()
            return

        self.janela_grafico = Toplevel(self.window)
        self.janela_grafico.title("Curva Tensão x Deformação (Tempo Real)")
        self.janela_grafico.geometry("600x450")

        self.fig = Figure(figsize=(5, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)

        modo = self.mat_props["modo"]
        if modo == "puncao":
            lbl_title = "Tensão no Punção (Compressão/Endentação)"
        else:
            lbl_title = "Flexão 3 Pontos"

        self.ax.set_title(f"{lbl_title} - L={VAO_L}mm")
        self.ax.set_xlabel("Deformação (%) / Deslocamento")
        self.ax.set_ylabel("Tensão (MPa)")
        self.ax.grid(True, linestyle='--', alpha=0.6)

        self.ax.set_xlim(left=0)
        self.ax.set_ylim(bottom=0)

        self.line_plot, = self.ax.plot([], [], 'r-', linewidth=2, label="Amostra")
        self.ax.legend()

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=self.janela_grafico)
        self.canvas_plot.draw()
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def atualizar_grafico(self):
        if self.janela_grafico is not None and tk.Toplevel.winfo_exists(self.janela_grafico):
            self.line_plot.set_data(self.dados_x, self.dados_y)
            self.ax.relim()
            self.ax.autoscale_view()
            self.ax.set_xlim(left=0)
            self.ax.set_ylim(bottom=0)
            self.canvas_plot.draw_idle()

    # CÁLCULOS (REVISADOS)
    def calcular_fisica(self):
        self.distance = self.rotations * PASSO_ROSCA
        self.force = abs(self.distance * K_MOLA)
        flecha = self.visual_distance
        L = VAO_L
        modo = self.mat_props["modo"]
        tipo = self.mat_props["tipo_amostra"]

        # 1. CÁLCULO DA TENSÃO
        if modo == "puncao":
            # Tensão = Força / Área do Punção
            d_p = self.mat_props["diametro_puncao"]
            area_puncao = math.pi * ((d_p / 2) ** 2)
            if area_puncao > 0:
                self.stress = self.force / area_puncao

            # Deformação na perfuração é relativa, usamos % da flecha sobre espessura
            # Mostra apenas a flecha (mm) ou % ao definir altura
            h = self.mat_props["altura"]
            if h > 0:
                self.strain = (flecha / h) * 100
            else:
                self.strain = flecha

        else:  # Flexão 3 Pontos (Padrão)
            if tipo == "retangular":
                b = self.mat_props["base"];
                h = self.mat_props["altura"]
                if b > 0 and h > 0:
                    self.stress = (3 * self.force * L) / (2 * b * (h ** 2))
                    self.strain = (6 * flecha * h) / (L ** 2) * 100
            elif tipo == "circular":
                d = self.mat_props["diametro_amostra"]
                if d > 0:
                    self.stress = (8 * self.force * L) / (math.pi * (d ** 3))
                    self.strain = (6 * flecha * d) / (L ** 2) * 100

        self.atualizar_labels()

    def atualizar_labels(self):
        self.lbl_rotacao.config(text=f"ROT: {self.rotations:.2f}")
        self.lbl_distancia.config(text=f"DIST(Motor): {self.distance:.2f} mm")
        val_cam = getattr(self, 'visual_distance', 0.0)
        self.lbl_dist_visual.config(text=f"FLECHA(Cam): {val_cam:.2f} mm")
        self.lbl_forca.config(text=f"FORÇA: {self.force:.2f} N")
        self.lbl_tensao.config(text=f"TENSÃO: {self.stress:.2f} MPa")

    def salvar_dados_csv(self):
        if not self.dados_x:
            messagebox.showwarning("Vazio", "Nenhum dado para salvar.")
            return
        filename = f"ensaio_{datetime.datetime.now().strftime('%H%M%S')}.csv"
        try:
            import csv
            with open(filename, mode='w', newline='') as file:
                writer = csv.writer(file, delimiter=';')
                writer.writerow(["Index", "Deformacao_Percent", "Tensao_MPa", "Forca_N", "Flecha_mm"])
                for i in range(len(self.dados_x)):
                    writer.writerow([
                        i,
                        str(self.dados_x[i]).replace('.', ','),
                        str(self.dados_y[i]).replace('.', ','),
                        "-", "-"
                    ])
            messagebox.showinfo("Sucesso", f"Salvo: {filename}")
        except Exception as e:
            messagebox.showerror("Erro", str(e))

    def limpar_dados(self):
        self.dados_x = [];
        self.dados_y = []
        self.atualizar_grafico()

    def definir_zero(self):
        self.rotations = 0.0;
        self.distance = 0.0;
        self.force = 0.0
        self.stress = 0.0;
        self.strain = 0.0
        self.passos_lidos_comando_atual = 0
        self.visual_distance = 0.0
        if self.tracker.is_tracking and self.tracker.bbox:
            x, y, w, h = self.tracker.bbox
            self.tracker.start_y = y + (h / 2)
            self.tracker.pixel_delta = 0.0
        self.limpar_dados()
        self.atualizar_labels()
        messagebox.showinfo("Zero", "Sistema Zerado.")

    def definir_limite_popup(self):
        def salvar():
            try:
                v = float(ent.get());
                self.limit_max_dist = v;
                self.save_config()
                win.destroy();
                messagebox.showinfo("Salvo", f"Limite: {v} mm")
            except:
                pass

        win = Toplevel(self.window);
        win.title("Limite")
        tk.Label(win, text="Máx (mm):").pack(pady=5)
        ent = tk.Entry(win);
        ent.insert(0, str(self.limit_max_dist));
        ent.pack(pady=5)
        tk.Button(win, text="Salvar", command=salvar).pack(pady=5)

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

    #LÓGICA DO TRACKER E UPDATE
    def ativar_selecao_roi(self):
        self.tracker_state = 1;
        self.tracker.is_tracking = False;
        self.tracker.bbox = None
        self.visual_distance = 0.0;
        self.atualizar_labels()
        self.btn_fix_tracker.config(state="disabled")
        messagebox.showinfo("Tracker", "Desenhe o retângulo na amostra.")

    def fixar_tracker(self):
        if self.tracker.bbox:
            frame = self.video_thread.get_frame()
            # CORREÇÃO AQUI: Verifica explicitamente se não é None
            if frame is not None:
                self.tracker.start(frame, self.tracker.bbox)
                self.tracker_state = 3
                self.btn_fix_tracker.config(state="disabled")

    def redefinir_tracker(self):
        self.tracker_state = 0;
        self.tracker.is_tracking = False
        self.btn_fix_tracker.config(state="disabled")

    def update_gui_loop(self):
        self.processar_serial_arduino()
        frame = self.video_thread.get_frame()
        if frame is not None:
            if self.tracker_state == 3:
                if self.tracker.update(frame):
                    if self.scale_px_mm > 0:
                        self.visual_distance = self.tracker.pixel_delta / self.scale_px_mm
                        self.calcular_fisica()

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

            if w_c > 10 and h_c > 10:  # Proteção contra janela minimizada
                h, w = frame.shape[:2]
                r = min(w_c / w, h_c / h)
                new_w = int(w * r)
                new_h = int(h * r)
                frame_resized = cv2.resize(frame, (new_w, new_h))

            img = PIL.ImageTk.PhotoImage(image=PIL.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            self.lbl_video.configure(image=img);
            self.lbl_video.imgtk = img

            if self.coletando_dados:
                self.dados_x.append(self.strain)
                self.dados_y.append(self.stress)
                self.atualizar_grafico()

        self.window.after(self.delay, self.update_gui_loop)

    # INPUT E EVENTOS
    def get_real_coords(self, event):
        """
        Calcula a posição real do clique na imagem original
        """
        frame = self.video_thread.get_frame()
        if frame is None: return 0, 0

        # Tamanho real da imagem vindo da câmera
        h_img, w_img = frame.shape[:2]

        # Tamanho da área preta onde a imagem é exibida
        w_widget = self.video_frame_area.winfo_width()
        h_widget = self.video_frame_area.winfo_height()

        # Evita divisão por zero
        if w_img == 0 or h_img == 0 or w_widget == 0: return 0, 0

        # Calcula a escala
        scale = min(w_widget / w_img, h_widget / h_img)

        # Tamanho da imagem na tela
        display_w = int(w_img * scale)
        display_h = int(h_img * scale)

        # Calcula a sobra (bordas pretas)
        offset_x = (w_widget - display_w) // 2
        offset_y = (h_widget - display_h) // 2

        # Remove o offset e desfaz a escala
        x_click_widget = event.x
        y_click_widget = event.y

        # IMPORTANTE: Se o clique foi na borda preta, ajusta para a borda da imagem
        if x_click_widget < offset_x: x_click_widget = offset_x
        if x_click_widget > (offset_x + display_w): x_click_widget = (offset_x + display_w)
        if y_click_widget < offset_y: y_click_widget = offset_y
        if y_click_widget > (offset_y + display_h): y_click_widget = (offset_y + display_h)

        real_x = int((x_click_widget - offset_x) / scale)
        real_y = int((y_click_widget - offset_y) / scale)

        # Debug para verificar se está certo

        return real_x, real_y

    def on_mouse_down(self, event):
        rx, ry = self.get_real_coords(event)
        if self.tracker_state == 1:
            self.roi_start = (rx, ry)
        elif self.tracker_state == 2 and self.tracker.bbox:
            x, y, w, h = self.tracker.bbox
            if x <= rx <= x + w and y <= ry <= y + h: self.drag_start_pos = (rx, ry)

    def on_mouse_drag(self, event):
        rx, ry = self.get_real_coords(event)
        if self.tracker_state == 1 and self.roi_start:
            self.roi_current = (rx, ry)
        elif self.tracker_state == 2 and self.drag_start_pos:
            dx = rx - self.drag_start_pos[0];
            dy = ry - self.drag_start_pos[1]
            x, y, w, h = self.tracker.bbox
            self.tracker.bbox = (x + dx, y + dy, w, h);
            self.drag_start_pos = (rx, ry)

    def on_mouse_up(self, event):
        if self.tracker_state == 1 and self.roi_start:
            x1, y1 = self.roi_start;
            x2, y2 = self.roi_current
            x = min(x1, x2);
            y = min(y1, y2);
            w = abs(x2 - x1);
            h = abs(y2 - y1)
            if w > 5: self.tracker.bbox = (x, y, w, h); self.tracker_state = 2; self.btn_fix_tracker.config(
                state="normal")
            self.roi_start = None
        elif self.tracker_state == 2:
            self.drag_start_pos = None

    # AUXILIARES E FILTROS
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
            h, w = frame.shape[:2];
            cx, cy = w // 2, h // 2
            cv2.line(frame, (cx - 213, cy), (cx + 213, cy), (0, 255, 0), 2)

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 0), -1)
        px = self.scale_px_mm;
        L = 5 if px > 20 else 10;
        size = int(L * px)
        cv2.line(frame, (w - 40 - size, h - 20), (w - 40, h - 20), (255, 255, 255), 2)
        cv2.putText(frame, f"{L}mm", (w - 40 - (size // 2) - 20, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
        cv2.putText(frame, f"FLECHA: {self.visual_distance:.2f}mm | TENSAO: {self.stress:.1f} MPa", (20, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        return frame

    def draw_ruler(self, frame):
        """
        Desenha a régua adaptativa.
        - Traços apenas de um lado.
        - Ordem de tamanho (1mm, 5mm, 10mm).
        - Espessura de 1px.
        """
        try:
            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2

            # Cor verde vibrante, espessura fina (1px)
            color = (0, 255, 0)
            thickness = 1

            # LINHAS PRINCIPAIS
            cv2.line(frame, (cx, 0), (cx, h), color, thickness)  # Vertical
            cv2.line(frame, (0, cy), (w, cy), color, thickness)  # Horizontal

            # Escreve "0" no centro
            cv2.putText(frame, "0", (cx + 5, cy + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            px_mm = self.scale_px_mm
            if px_mm <= 0: return

            # EIXO X (HORIZONTAL) - Traços para BAIXO
            # Calcula quantos milímetros cabem do centro até a borda
            max_mm_x = int((w / 2) / px_mm)

            for i in range(1, max_mm_x):
                offset_px = int(i * px_mm)

                # Definição do comprimento do traço
                if i % 10 == 0:
                    length = 15  # Traço Grande (10mm)
                    draw_txt = True
                elif i % 5 == 0:
                    length = 10  # Traço Médio (5mm)
                    draw_txt = False
                else:
                    length = 5  # Traço Pequeno (1mm)
                    draw_txt = False

                # Lado Direito (+)
                pos_x_right = cx + offset_px
                # Linha (x, y_centro) até (x, y_centro + comprimento) -> Para baixo
                cv2.line(frame, (pos_x_right, cy), (pos_x_right, cy + length), color, thickness)
                if draw_txt:
                    cv2.putText(frame, str(i), (pos_x_right - 4, cy + length + 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

                # Lado Esquerdo (-)
                pos_x_left = cx - offset_px
                cv2.line(frame, (pos_x_left, cy), (pos_x_left, cy + length), color, thickness)
                if draw_txt:
                    cv2.putText(frame, str(i), (pos_x_left - 4, cy + length + 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

            # EIXO Y (VERTICAL) - Traços para a DIREITA
            max_mm_y = int((h / 2) / px_mm)

            for i in range(1, max_mm_y):
                offset_px = int(i * px_mm)

                # Ordem
                if i % 10 == 0:
                    length = 15;
                    draw_txt = True
                elif i % 5 == 0:
                    length = 10;
                    draw_txt = False
                else:
                    length = 5;
                    draw_txt = False

                # Parte de Baixo (+)
                pos_y_down = cy + offset_px
                # Linha (x_centro, y) até (x_centro + comprimento, y) -> Para direita
                cv2.line(frame, (cx, pos_y_down), (cx + length, pos_y_down), color, thickness)
                if draw_txt:
                    cv2.putText(frame, str(i), (cx + length + 2, pos_y_down + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

                # Parte de Cima (-)
                pos_y_up = cy - offset_px
                cv2.line(frame, (cx, pos_y_up), (cx + length, pos_y_up), color, thickness)
                if draw_txt:
                    cv2.putText(frame, str(i), (cx + length + 2, pos_y_up + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

        except Exception as e:
            pass

    def abrir_gerenciador_calibracao(self):
        win = Toplevel(self.window);
        win.title("Calibração")
        tk.Label(win, text=f"Atual: {self.scale_px_mm:.2f} px/mm").pack(pady=10)

        def iniciar(): win.destroy(); self.iniciar_ferramenta_calibracao()

        tk.Button(win, text="Nova Calibração", command=iniciar).pack()

    def iniciar_ferramenta_calibracao(self):
        self.calibration_active = True
        self.win_calib = Toplevel(self.window);
        tk.Label(self.win_calib, text="Linha verde (426px). Valor real (mm):").pack()
        self.ent_mm = tk.Entry(self.win_calib);
        self.ent_mm.pack()
        tk.Button(self.win_calib, text="OK", command=self.finalizar_calibracao).pack()

    def finalizar_calibracao(self):
        try:
            mm = float(self.ent_mm.get())
            if mm > 0:
                self.scale_px_mm = 426.0 / mm
                self.save_config();
                self.lbl_escala_atual.config(text=f"Escala: {self.scale_px_mm:.2f} px/mm")
        except:
            pass
        self.calibration_active = False;
        self.win_calib.destroy()

    def take_photo(self):
        frame = self.video_thread.get_frame()
        if frame is not None:
            cv2.imwrite(f"foto_{datetime.datetime.now().strftime('%H%M%S')}.png", self.process_frame(frame))

    def toggle_video(self):
        if not self.is_recording:
            self.is_recording = True;
            self.coletando_dados = True
            self.dados_x = [];
            self.dados_y = []
            self.btn_video.config(text="⏹ PARAR", bg="#FFCDD2", fg="red")
            w, h = self.video_thread.width, self.video_thread.height
            self.video_writer = cv2.VideoWriter(f"ensaio_{datetime.datetime.now().strftime('%H%M%S')}.avi",
                                                cv2.VideoWriter_fourcc(*'MJPG'), 20.0, (w, h))
        else:
            self.is_recording = False;
            self.coletando_dados = False
            self.btn_video.config(text="[ REC ] Vídeo", bg="#f0f0f0", fg="black")
            if self.video_writer: self.video_writer.release()
            if self.dados_x: self.salvar_dados_csv()

    # ENCERRAMENTO COM CORREÇÃO
    def on_close(self):
        self.video_thread.stop()
        if self.arduino: self.arduino.close()
        self.window.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root, "HiView - Ensaio Mecânico")