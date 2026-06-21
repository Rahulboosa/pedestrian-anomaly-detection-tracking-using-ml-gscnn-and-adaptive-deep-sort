# modern_anomaly_gui_theme_toggle.py
# Adds Light/Dark mode switch button at top right.
# Keeps your sleek UI, no metrics, with dynamic theme change.

from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tkinter as tk
import threading
import subprocess
import sys
import os
import cv2
import numpy as np

# -----------------------
# Global state
# -----------------------
selected_video_path = None
cap = None
playing = False
paused = False
process = None
detect_thread = None
running = True
current_theme = "dark"  # track active theme

# -----------------------
# Video + Core functions
# -----------------------
def select_video():
    global selected_video_path, cap, playing, paused
    path = filedialog.askopenfilename(
        title="Select a Video File",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")]
    )
    if not path:
        return
    selected_video_path = path
    if cap:
        cap.release()
    cap = cv2.VideoCapture(selected_video_path)
    playing = False
    paused = False
    ret, frame = cap.read()
    if ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        show_image(frame)
    reset_play_button()
    reset_detect_button()

def show_image(frame):
    if frame is None:
        return
    h_box = video_preview.winfo_height() or 480
    w_box = video_preview.winfo_width() or 960
    frame_h, frame_w = frame.shape[:2]
    scale = min(w_box / frame_w, h_box / frame_h)
    new_w, new_h = int(frame_w * scale), int(frame_h * scale)
    frame = cv2.resize(frame, (new_w, new_h))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

def toggle_play_pause():
    global playing, paused
    if not selected_video_path or not cap:
        return
    if not playing:
        playing = True
        paused = False
        btn_play.config(text="PAUSE")
        show_frame()
    else:
        playing = False
        paused = True
        reset_play_button()

def show_frame():
    global cap, playing
    if cap and playing:
        ret, frame = cap.read()
        if ret:
            show_image(frame)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            video_label.after(int(1000 / fps), show_frame)
        else:
            playing = False
            reset_play_button()
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

def run_project():
    global selected_video_path, process, detect_thread, running
    if not selected_video_path:
        messagebox.showwarning("Warning", "Please select a video first.")
        return
    running = True
    update_detect_button()
    show_processing_placeholder()

    def detect():
        global process
        script_name = "MLGSCNN using Adaptive_DeepSort.py"
        script_path = os.path.join(os.getcwd(), script_name)
        if not os.path.exists(script_path):
            reset_detect_button()
            messagebox.showerror("Missing Script", f"{script_name} not found.")
            return
        python_exe = sys.executable
        try:
            process = subprocess.Popen([python_exe, script_path, selected_video_path], cwd=os.getcwd())
            process.wait()
        except Exception as e:
            print("Error running detection:", e)
        finally:
            if running:
                try:
                    video_filename = os.path.basename(selected_video_path).split('.')[0]
                    parent_folder = os.path.dirname(os.path.dirname(selected_video_path))
                    output_path = os.path.join(parent_folder, "output_videos", f"{video_filename}_withwpo_output.mp4")
                    if os.path.exists(output_path):
                        root.after(100, lambda: show_output_video(output_path))
                    else:
                        reset_detect_button()
                        messagebox.showinfo("Done", "Detection complete, output not found.")
                except Exception as e:
                    print("Post-detect error:", e)
                    reset_detect_button()
    detect_thread = threading.Thread(target=detect, daemon=True)
    detect_thread.start()

def show_output_video(path):
    global cap, playing
    if cap:
        cap.release()
    cap = cv2.VideoCapture(path)
    ret, frame = cap.read()
    if ret:
        show_image(frame)
    playing = False
    reset_play_button()
    btn_play.config(state=tk.NORMAL)
    reset_detect_button()

def show_processing_placeholder():
    blank = np.ones((480, 960, 3), dtype='uint8') * 20
    cv2.putText(blank, "Processing...", (280, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
    show_image(blank)

def exit_app():
    global cap, process, running
    running = False
    if cap:
        cap.release()
    if process and process.poll() is None:
        process.terminate()
    root.destroy()
    os._exit(0)

# -----------------------
# Button states
# -----------------------
def reset_play_button():
    btn_play.config(text="PLAY")

def update_detect_button():
    btn_detect.config(text="DETECTING...", state=tk.DISABLED)

def reset_detect_button():
    btn_detect.config(text="DETECT", state=tk.NORMAL)

# -----------------------
# Theme system
# -----------------------
def apply_theme(mode):
    global current_theme
    current_theme = mode
    dark = (mode == "dark")

    bg_main = "#0f1724" if dark else "#f4f4f4"
    bg_panel = "#0b1220" if dark else "#e3e3e3"
    fg_text = "#E6EEF8" if dark else "#1a1a1a"
    accent = "#18424a" if dark else "#2d89ef"

    root.configure(bg=bg_main)
    top_bar.configure(bg=accent)
    content.configure(bg=bg_main)
    control_panel.configure(bg=bg_panel)
    preview_container.configure(bg=bg_main)
    video_card.configure(bg=bg_panel)
    video_preview.configure(bg="black" if dark else "#fff")
    footer.configure(bg=accent)

    title_label.configure(bg=accent, fg="white" if dark else "#fff")
    status_label.configure(bg=accent, fg="#d0d0d0" if dark else "#f0f0f0")
    logo_label.configure(bg=bg_panel, fg=fg_text)
    desc_label.configure(bg=bg_panel, fg="#9fb3c8" if dark else "#444")

    for b in [btn_input, btn_detect, btn_play, btn_exit]:
        b.configure(bg=accent, fg="#fff" if dark else "#fff", activebackground="#2b3946" if dark else "#3f9efc")

    toggle_btn.configure(
        bg="#1a5c3a" if dark else "#ccc",
        fg="#fff" if dark else "#000",
        text="☀ Light" if dark else "🌙 Dark"
    )

def toggle_theme():
    new_mode = "light" if current_theme == "dark" else "dark"
    apply_theme(new_mode)

# -----------------------
# UI Setup
# -----------------------
root = tk.Tk()
root.title("Pedestrian Anomaly detection using MLGSCNN and Adaptive deep sort")
root.geometry("1200x720")
root.minsize(1000, 600)

# Top bar
top_bar = tk.Frame(root, height=60)
top_bar.pack(side=tk.TOP, fill=tk.X)
title_label = tk.Label(top_bar, text="Pedestrian Anomaly detection using MLGSCNN and Adaptive deep sort",
                       font=("Segoe UI Semibold", 17))
title_label.pack(side=tk.LEFT, padx=20)
status_label = tk.Label(top_bar, text="Ready", font=("Segoe UI", 10))
status_label.pack(side=tk.RIGHT, padx=20)

# Theme toggle button
toggle_btn = tk.Button(top_bar, text="🌙 Dark", command=toggle_theme, bd=0, relief=tk.RIDGE, padx=10, pady=4)
toggle_btn.pack(side=tk.RIGHT, padx=12)

content = tk.Frame(root)
content.pack(expand=True, fill=tk.BOTH, padx=18, pady=12)

control_panel = tk.Frame(content, width=220)
control_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
control_panel.pack_propagate(False)

logo_label = tk.Label(control_panel, text="MLGSCNN", font=("Segoe UI Black", 16))
logo_label.pack(pady=(18, 6))
desc_label = tk.Label(control_panel, text="Anomaly Detection", font=("Segoe UI", 10))
desc_label.pack()

def mk_btn(master, text, cmd, fill):
    fr = tk.Frame(master, bg=fill, height=48)
    fr.pack(fill=tk.X, pady=10, padx=12)
    fr.pack_propagate(False)
    b = tk.Button(fr, text=text, command=cmd, bd=0, bg=fill, fg="white", font=("Segoe UI Semibold", 11))
    b.pack(fill=tk.BOTH, expand=True)
    return b

btn_input = mk_btn(control_panel, "INPUT", select_video, "#18424a")
btn_detect = mk_btn(control_panel, "DETECT", run_project, "#18424a")
btn_play = mk_btn(control_panel, "PLAY", toggle_play_pause, "#1a5c3a")
btn_exit = mk_btn(control_panel, "EXIT", exit_app, "#8b1e26")

preview_container = tk.Frame(content)
preview_container.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
video_card = tk.Frame(preview_container)
video_card.pack(expand=True, fill=tk.BOTH, padx=6, pady=6)
video_preview = tk.Frame(video_card)
video_preview.pack(expand=True, fill=tk.BOTH, padx=14, pady=14)
video_label = tk.Label(video_preview)
video_label.pack(expand=True)

footer = tk.Frame(root, height=40)
footer.pack(side=tk.BOTTOM, fill=tk.X)

apply_theme("dark")  # start dark

def startup_placeholder():
    blank = np.ones((480, 960, 3), dtype='uint8') * 28
    cv2.putText(blank, "No video selected", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 210, 220), 2)
    show_image(blank)

root.after(200, startup_placeholder)
root.protocol("WM_DELETE_WINDOW", exit_app)
root.mainloop()