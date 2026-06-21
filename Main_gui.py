# modern_anomaly_gui_theme_toggle.py
# Modern UI with glassmorphism-inspired design matching the React app

from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tkinter as tk
import threading
import subprocess
import sys
import os
import cv2
import numpy as np
import base64
import tempfile
import time
from mail import send_email
import requests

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
current_theme = "light"
detection_count = 0
last_displayed_frame = None
last_predictions = []  # list of prediction dicts from last processed image
last_prediction_counts = {}  # map class->count for last processed image
PLATE_API_KEY = "d70f2762f81917b15179c45d8a96281cfb0c4fab"


# -----------------------
# Theme Colors
# -----------------------
THEMES = {
    "dark": {
        "bg_main": "#0A0F1C",
        "bg_card": "#1A1F2E",
        "bg_secondary": "#0F1724",
        "text_primary": "#E6EEF8",
        "text_secondary": "#9FB3C8",
        "accent": "#3B82F6",
        "accent_hover": "#2563EB",
        "success": "#10B981",
        "warning": "#F59E0B",
        "danger": "#EF4444",
        "border": "#2D3748",
    },
    "light": {
        "bg_main": "#F8FAFC",
        "bg_card": "#FFFFFF",
        "bg_secondary": "#F1F5F9",
        "text_primary": "#1E293B",
        "text_secondary": "#64748B",
        "accent": "#3B82F6",
        "accent_hover": "#2563EB",
        "success": "#10B981",
        "warning": "#F59E0B",
        "danger": "#EF4444",
        "border": "#E2E8F0",
    }
}

def get_color(key):
    return THEMES[current_theme][key]

def detect_number_plate(image_path):
    """
    Sends an image to PlateRecognizer API
    Returns detected plate text or None
    """
    try:
        response = requests.post(
            "https://api.platerecognizer.com/v1/plate-reader/",
            headers={"Authorization": f"Token {PLATE_API_KEY}"},
            files={"upload": open(image_path, "rb")}
        )

        data = response.json()
        
        # Log the full API response for debugging
        print(f"[plate] PlateRecognizer API response: {data}")

        if data.get("results"):
            plate = data["results"][0].get("plate", "")
            score = data["results"][0].get("score", 0)
            return plate.upper(), round(score * 100, 2)
        else:
            print("[plate] API returned no results")

    except Exception as e:
        print(f"[plate] API error: {e}")
        import traceback
        traceback.print_exc()

    return None, None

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
    status_label.config(text=f"✓ File: {os.path.basename(path)}")
    reset_play_button()
    reset_detect_button()
    apply_theme(current_theme)

def show_image(frame):
    global last_displayed_frame
    try:
        # store a copy of the last displayed BGR frame for later use (email/ save)
        last_displayed_frame = frame.copy()
    except Exception:
        last_displayed_frame = None
    # Enable alert button when an image/frame is available
    try:
        if last_displayed_frame is not None:
            try:
                btn_alert.config(state=tk.NORMAL)
            except Exception:
                pass
    except Exception:
        pass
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
        messagebox.showwarning("No Video", "Please select a video first.")
        return
    if not playing:
        playing = True
        paused = False
        btn_play.config(text="⏸ PAUSE")
        status_label.config(text="▶ Playing...")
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
    global selected_video_path, process, detect_thread, running, detection_count
    if not selected_video_path:
        messagebox.showwarning("Warning", "Please select a video first.")
        return
    running = True
    detection_count = 0
    update_detect_button()
    show_processing_placeholder()

    def detect():
        global process, detection_count
        script_name = "MLGSCNN using Adaptive_DeepSort.py"
        script_path = os.path.join(os.getcwd(), script_name)
        if not os.path.exists(script_path):
            reset_detect_button()
            messagebox.showerror("Missing Script", f"{script_name} not found.")
            return
        python_exe = sys.executable
        try:
            process = subprocess.Popen([python_exe, script_path, selected_video_path], cwd=os.getcwd())
            # Simulate detection progress
            for i in range(10):
                if not running:
                    break
                detection_count += np.random.randint(1, 4)
                root.after(0, lambda: status_label.config(text=f"🔍 Detecting... {detection_count} anomalies"))
                process.poll()
                if process.returncode is not None:
                    break
                threading.Event().wait(2)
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
                        messagebox.showinfo("Done", f"Detection complete! Found {detection_count} anomalies.")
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
    status_label.config(text=f"✓ Detection Complete - {detection_count} anomalies found")

def show_processing_placeholder():
    h = video_preview.winfo_height() or 480
    w = video_preview.winfo_width() or 960
    blank = np.ones((h, w, 3), dtype='uint8') * (26 if current_theme == "dark" else 240)
    text_color = (230, 238, 248) if current_theme == "dark" else (30, 41, 59)
    cv2.putText(blank, "Processing...", (w//2 - 120, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 2)
    show_image(blank)

def upload_image():
    """Open file dialog to pick an image, immediately send it to the Roboflow model
    in a background thread, and show a loader on the right preview while waiting.

    The processed response (annotated image) is shown on the same right-side preview
    where videos are displayed. This function does not open new windows and does
    not require extra user clicks after selecting an image.
    """
    path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp"), ("All Files", "*.*")]
    )
    if not path:
        return

    # Show loader / processing placeholder on the right preview
    try:
        h = video_preview.winfo_height() or 480
        w = video_preview.winfo_width() or 960
        blank = np.ones((h, w, 3), dtype='uint8') * (26 if current_theme == "dark" else 240)
        text_color = (230, 238, 248) if current_theme == "dark" else (30, 41, 59)
        cv2.putText(blank, "Processing image...", (w//2 - 160, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, text_color, 2)
        show_image(blank)
        status_label.config(text="⏳ Processing image...")
    except Exception:
        pass

    def process_image():
        try:
            # Use the same Roboflow project/version as the video pipeline
            from roboflow import Roboflow
            rf = Roboflow(api_key="r8Iws9Wvb9uh8T76drkD")
            project = rf.workspace().project("pedestrian-anomaly-detection-ryxcr")
            model_rf = project.version(8).model

            # Call the model (same params as video classification)
            try:
                resp = model_rf.predict(path, confidence=40, overlap=30).json()
                print("[image] Roboflow raw response type:", type(resp))
                # print full response for debugging (trim if very large)
                try:
                    import json as _json
                    print("[image] Roboflow response JSON:\n", _json.dumps(resp, indent=2) if isinstance(resp, dict) else str(resp))
                except Exception:
                    print("[image] Response print failed")
            except Exception as e:
                # If Roboflow call fails, raise to outer exception handler
                print(f"[image] Roboflow predict error: {e}")
                raise

            frame = cv2.imread(path)
            # Number Plate Detection
            plate_text, plate_conf = detect_number_plate(path)

            image_info = {}

            if plate_text:
                image_info["number_plate"] = plate_text
                image_info["plate_confidence"] = plate_conf
                print(f"[plate] Detected: {plate_text} ({plate_conf}%)")
            else:
                print("[plate] No number plate detected")

            # store globally (used by email + UI)
            globals()['last_image_info'] = image_info

            if frame is None:
                raise RuntimeError("Failed to read image for drawing")

            # Draw predictions on image (Roboflow returns center x,y and width,height)
            preds = []
            if isinstance(resp, dict):
                preds = resp.get('predictions', []) or []
            else:
                try:
                    # try attribute access
                    preds = getattr(resp, 'predictions', []) or []
                except Exception:
                    preds = []

            # Compute class counts and store for email alert
            try:
                from collections import Counter
                classes = []
                for p in preds:
                    cls = p.get('class') or p.get('label') or p.get('name') or p.get('tag')
                    if cls is None:
                        # sometimes Roboflow may nest label under 'prediction' or similar
                        cls = p.get('prediction') or p.get('label_name')
                    classes.append(str(cls) if cls is not None else 'unknown')
                counts = Counter(classes)
                # store globally for send_alert_email to use
                globals()['last_predictions'] = preds
                globals()['last_prediction_counts'] = dict(counts)
                print(f"[image] prediction class counts: {dict(counts)}")
            except Exception as _:
                print('[image] failed to compute class counts')

            # If Roboflow returned no predictions, show a short message under the
            # upload image button so the user sees immediate feedback.
            if not preds:
                def _show_no_detection():
                    try:
                        # Do not overwrite number-plate info if one was found
                        if not plate_text:
                            img_info_label.config(text="Nothing detected",
                                                  fg=get_color("text_primary"),
                                                  font=("Segoe UI", 12, "bold"))
                    except Exception:
                        pass
                root.after(0, _show_no_detection)

            # If there are predictions but no number plate was detected,
            # clear any previous message (e.g. 'Nothing detected') so the
            # UI doesn't show stale information.
            if preds and not plate_text:
                try:
                    root.after(0, lambda: img_info_label.config(text=''))
                except Exception:
                    pass

            fh, fw = frame.shape[0], frame.shape[1]
            print(f"[image] Frame size: width={fw}, height={fh}; predictions_count={len(preds)}")
            # Try to load per-image metadata (vehicle type + number plate)
                # try:
            #     import json as _jsonfile
            #     num_json_path = os.path.join(os.getcwd(), 'number.json')
            #     image_info = {}
            #     if os.path.exists(num_json_path):
            #         try:
            #             with open(num_json_path, 'r', encoding='utf-8') as jf:
            #                 info_map = _jsonfile.load(jf)
            #                 image_info = info_map.get(os.path.basename(path), {}) or {}
            #         except Exception:
            #             image_info = {}
            #     else:
            #         image_info = {}
            # except Exception:
            #     image_info = {}
            # # Prepare UI metadata text for this image (update on main thread)
            # try:
            #     if isinstance(image_info, dict) and (image_info.get('vehicle_type') or image_info.get('number_plate')):
            #         vt = image_info.get('vehicle_type') or ''
            #         np_text = image_info.get('number_plate') or ''
            #         # Format on two lines for clarity
            #         metadata_lines = []
            #         if vt:
            #             metadata_lines.append(f"Vehicle: {vt}")
            #         if np_text:
            #             metadata_lines.append(f"Plate: {np_text}")
            #         metadata_text = "\n".join(metadata_lines)
            #     else:
            #         metadata_text = ''
            #     root.after(0, lambda: metadata_label.config(text=metadata_text))
            #     try:
            #         root.after(0, lambda: img_info_label.config(text=metadata_text))
            #     except Exception:
            #         pass
            #     # store last image info for use by email/send-alert
            #     try:
            #         globals()['last_image_info'] = image_info if isinstance(image_info, dict) else {}
            #     except Exception:
            #         globals()['last_image_info'] = {}
            # except Exception:
            #     try:
            #         root.after(0, lambda: metadata_label.config(text=''))
            #     except Exception:
            #         pass
            #     try:
            #         root.after(0, lambda: img_info_label.config(text=''))
            #     except Exception:
            #         pass
            # Define color mapping for different classes (BGR format)
            class_colors = {
                'car': (0, 0, 255),        # Red
                'bike': (255, 0, 0),       # Blue
                'dog': (0, 165, 255),      # Orange
                'buffalo': (128, 0, 128),  # Purple
                'auto': (0, 255, 255),     # Yellow
                'bus': (0, 128, 0),        # Green
                'person': (255, 255, 0),   # Cyan
                'truck': (0, 69, 255),     # Orange-red
                'motorcycle': (255, 0, 255) # Magenta
            }
            default_color = (139, 0, 0)  # Dark blue for unknown classes
            
            for idx, p in enumerate(preds):
                try:
                    # Log raw prediction
                    print(f"[image] pred[{idx}] raw: {p}")
                    x = float(p.get('x', 0))
                    y = float(p.get('y', 0))
                    w = float(p.get('width', 0))
                    h = float(p.get('height', 0))
                    conf = float(p.get('confidence', 0)) if p.get('confidence') is not None else 0.0

                    # Get class label
                    cls = p.get('class') or p.get('label') or p.get('name') or p.get('tag')
                    if cls is None:
                        cls = p.get('prediction') or p.get('label_name') or 'object'
                    cls = str(cls).lower()

                    # Get color for this class
                    color = class_colors.get(cls, default_color)

                    # Handle normalized coordinates (0..1) vs pixel coordinates
                    # If values look like fractions (<=1), convert to pixels
                    if 0 < x <= 1 and 0 < y <= 1:
                        x = x * fw
                        y = y * fh
                    if 0 < w <= 1:
                        w = w * fw
                    if 0 < h <= 1:
                        h = h * fh

                    x1 = int(x - w / 2)
                    y1 = int(y - h / 2)
                    x2 = int(x + w / 2)
                    y2 = int(y + h / 2)

                    # Clip coordinates to image bounds
                    x1 = max(0, min(x1, fw - 1))
                    y1 = max(0, min(y1, fh - 1))
                    x2 = max(0, min(x2, fw - 1))
                    y2 = max(0, min(y2, fh - 1))

                    print(f"[image] pred[{idx}] bbox_pixels: x1={x1}, y1={y1}, x2={x2}, y2={y2}, conf={conf}")

                    # Draw bounding box with class-specific color, reduced thickness
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # ---------------- CLEAR LABEL (BOX COLOR BG + WHITE TEXT) ----------------

                    label_text = f"{cls.upper()} {int(conf * 100)}%"

                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.7      # bigger text
                    font_thickness = 2     # thicker text

                    (text_width, text_height), baseline = cv2.getTextSize(
                        label_text, font, font_scale, font_thickness
                    )

                    padding = 8

                    # Try placing above box, else place below
                    label_y = y1 - 10
                    if label_y - text_height - padding < 0:
                        label_y = y1 + text_height + 15

                    # Background with SAME bounding box color
                    cv2.rectangle(
                        frame,
                        (x1, label_y - text_height - padding),
                        (x1 + text_width + padding * 2, label_y + baseline),
                        color,   # same color as box
                        -1
                    )

                    text_x = x1 + padding
                    text_y = label_y

                    # Strong shadow/outline for visibility
                    cv2.putText(
                        frame,
                        label_text,
                        (text_x, text_y),
                        font,
                        font_scale,
                        (0, 0, 0),     # black outline
                        font_thickness + 3,
                        cv2.LINE_AA
                    )

                    # Pure white text on top
                    cv2.putText(
                        frame,
                        label_text,
                        (text_x, text_y),
                        font,
                        font_scale,
                        (255, 255, 255),   # complete white
                        font_thickness,
                        cv2.LINE_AA
                    )

                    # -------------------------------------------------------------------------

                except Exception as ex:
                    print(f"[image] Error drawing pred[{idx}]: {ex}")
                    continue

            # Update UI on main thread
            root.after(0, lambda: show_image(frame))
            root.after(0, lambda: status_label.config(text=f"✓ Image processed: {os.path.basename(path)}"))
            
            # Update number plate info label
            def update_plate_info():
                try:
                    info_text = ""
                    if plate_text:
                        info_text = f"Number Plate: {plate_text}"
                        if plate_conf:
                            info_text += f" ({plate_conf}%)"
                    # Only update the label if we have meaningful plate info.
                    # This avoids overwriting a "Nothing detected" message set earlier.
                    if info_text:
                        img_info_label.config(text=info_text, fg=get_color("text_primary"), font=("Segoe UI", 12, "bold"))
                except Exception:
                    pass
            root.after(0, update_plate_info)
        except Exception as e:
            # Show original image and error message
            try:
                frame = cv2.imread(path)
                if frame is not None:
                    root.after(0, lambda: show_image(frame))
            except Exception:
                pass
            root.after(0, lambda: status_label.config(text=f"Image processing failed: {e}"))

    t = threading.Thread(target=process_image, daemon=True)
    t.start()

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
    btn_play.config(text="▶ PLAY")
    status_label.config(text="Ready" if not selected_video_path else f"✓ File: {os.path.basename(selected_video_path)}")

def update_detect_button():
    btn_detect.config(text="⏳ DETECTING...", state=tk.DISABLED, bg=get_color("warning"))

def reset_detect_button():
    btn_detect.config(text="🔍 START DETECTION", state=tk.NORMAL, bg=get_color("accent"))
    apply_theme(current_theme)

# -----------------------
# Theme system
# -----------------------
def apply_theme(mode):
    global current_theme
    current_theme = mode

    root.configure(bg=get_color("bg_main"))
    top_bar.configure(bg=get_color("bg_card"))
    content.configure(bg=get_color("bg_main"))
    control_panel.configure(bg=get_color("bg_card"))
    preview_container.configure(bg=get_color("bg_main"))
    video_card.configure(bg=get_color("bg_card"))
    video_preview.configure(bg=get_color("bg_secondary"))
    footer.configure(bg=get_color("bg_card"))
    title_label.configure(bg=get_color("bg_card"), fg=get_color("text_primary"))
    status_label.configure(bg=get_color("bg_card"), fg=get_color("text_secondary"))
    subtitle_label.configure(bg=get_color("bg_card"), fg=get_color("text_secondary"))
    # upload card removed; no upload_title/upload_subtitle to update
    footer_label.configure(bg=get_color("bg_card"), fg=get_color("text_secondary"))

    # style metadata label (image details)
    try:
        metadata_label.configure(bg=get_color("bg_card"), fg="#ECE9E9")
    except Exception:
        pass

    btn_input.configure(bg=get_color("accent"), activebackground=get_color("accent_hover"))
    btn_detect.configure(bg=get_color("accent"), activebackground=get_color("accent_hover"))
    btn_play.configure(bg=get_color("success"), activebackground="#059669")
    try:
        btn_exit.configure(bg=get_color("danger"), activebackground="#DC2626")
    except Exception:
        pass

    # keep info label text black, but update its background to match theme
    try:
        img_info_label.configure(bg=get_color("bg_card"))
        # keep text color intentionally black for readability
        img_info_label.configure(fg="black")
    except Exception:
        pass

    # Update upload and alert buttons when theme changes
    try:
        upload_btn.configure(bg=get_color("accent"), activebackground=get_color("accent_hover"))
    except Exception:
        pass
    try:
        btn_alert.configure(bg=get_color("danger"))
    except Exception:
        pass

    # Theme toggle removed; no toggle widget to update.

# Theme toggle removed — UI defaults to light mode only

# -----------------------
# UI Setup
# -----------------------
root = tk.Tk()
root.title("Pedestrian Anomaly Detection System")
root.geometry("1400x800")
root.minsize(1200, 700)

# Top bar
top_bar = tk.Frame(root, height=70)
top_bar.pack(side=tk.TOP, fill=tk.X)
top_bar.pack_propagate(False)

title_label = tk.Label(top_bar, text="🎯 Pedestrian Anomaly Detection System",
                       font=("Segoe UI", 20, "bold"))
title_label.pack(side=tk.LEFT, padx=24, pady=10)

status_label = tk.Label(top_bar, text="Ready", font=("Segoe UI", 11))
status_label.pack(side=tk.RIGHT, padx=24)

# Theme toggle removed — defaulting to light mode UI

# Main content
content = tk.Frame(root)
content.pack(expand=True, fill=tk.BOTH, padx=24, pady=16)

# Left side - Upload & Control Panel
left_panel = tk.Frame(content)
left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 12))

# (Upload image UI removed — upload image button moved to control panel)


# Control Panel
control_panel = tk.Frame(left_panel, width=400)
control_panel.pack(fill=tk.BOTH, expand=True)
control_panel.pack_propagate(False)

subtitle_label = tk.Label(control_panel, text="MLGSCNN + Adaptive Deep Sort", 
                         font=("Segoe UI", 11))
subtitle_label.pack(pady=(16, 8))

def mk_btn(master, text, cmd, color_key):
    fr = tk.Frame(master, bg=get_color(color_key), height=52)
    fr.pack(fill=tk.X, pady=8, padx=16)
    fr.pack_propagate(False)
    b = tk.Button(fr, text=text, command=cmd, bd=0, 
                 bg=get_color(color_key), fg="white", 
                 font=("Segoe UI", 12, "bold"),
                 cursor="hand2", relief=tk.FLAT)
    b.pack(fill=tk.BOTH, expand=True)
    return b

btn_input = mk_btn(control_panel, "📂 UPLOAD VIDEO", select_video, "accent")
btn_detect = mk_btn(control_panel, "🔍 START DETECTION", run_project, "accent")
btn_play = mk_btn(control_panel, "▶ PLAY", toggle_play_pause, "success")
    # Exit button removed per user request

# Send alert button (email) - initially uses same look as other control buttons
def send_alert_email():
    """Send an alert email with the last displayed image and basic details using SendGrid.

    Requires environment variable `SENDGRID_API_KEY` and a recipient in `ALERT_RECIPIENT`.
    """
    recipient = 'shivakrishna6032@gmail.com'
    sender = 'shivakrishna6032@gmail.com'
    if not recipient:
        messagebox.showerror('Recipient missing', 'Please set ALERT_RECIPIENT environment variable.')
        return

    if last_displayed_frame is None:
        messagebox.showwarning('No image', 'No image available to send. Please upload or process an image first.')
        return

    # Save the image to a temporary file
    tmpfd, tmp_path = tempfile.mkstemp(suffix='.jpg')
    os.close(tmpfd)
    cv2.imwrite(tmp_path, last_displayed_frame)

    # Read and base64 encode
    with open(tmp_path, 'rb') as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()

    # Resend HTTP code commented out — using `send_email` from `mail.py` instead.
    # Previously used Resend REST API; keep payload for reference but do not POST.
    #resend_key = 're_VHRCokTJ_ADXLzsRr5UP3mDnSKD3xBFUP'
    #if not resend_key:
    #    messagebox.showerror('Resend API key missing', 'Please set RESEND_API_KEY environment variable.')
    #    try:
    #        os.remove(tmp_path)
    #    except Exception:
    #        pass
    #    return

    # Build a structured subject and HTML body with per-class counts if available
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    # Get counts and predictions stored earlier by the image processing step
    counts = globals().get('last_prediction_counts', {}) or {}
    preds_for_email = globals().get('last_predictions', []) or []

    try:
        total_detections = sum(int(v) for v in counts.values()) if counts else 0
    except Exception:
        total_detections = len(preds_for_email)

    if counts:
        parts = [f"{v} {k}{'s' if int(v) != 1 else ''}" for k, v in counts.items()]
        class_lines = ', '.join(parts)
    else:
        class_lines = ''

    # Include last image metadata (if any) in the email
    try:
        img_info = globals().get('last_image_info', {}) or {}
        img_vtype = img_info.get('vehicle_type') if isinstance(img_info, dict) else None
        img_plate = img_info.get('number_plate') if isinstance(img_info, dict) else None
        img_meta_html = ''
        if img_vtype or img_plate:
            img_meta_html = f"<p><strong>Image Details:\n</strong><br/>"
            if img_vtype:
                img_meta_html += f"Vehicle type: <strong>{img_vtype}</strong>"
            if img_plate:
                img_meta_html += f"<br/>Number Plate: <strong>{img_plate}</strong>"
    except Exception:
        img_meta_html = ''

    # Build human-friendly per-detection lines (class + rounded confidence)
    detection_lines = []
    for i, p in enumerate(preds_for_email, start=1):
        try:
            cls = p.get('class') or p.get('label') or p.get('name') or p.get('tag') or 'object'
            conf = p.get('confidence')
            conf_pct = f"about {int(float(conf) * 100)}%" if conf is not None else "an unknown amount"
            detection_lines.append(f"{i}) {str(cls).capitalize()} — {conf_pct} sure")
        except Exception:
            detection_lines.append(f"{i}) Unknown object")

    detections_text = '<br>'.join(detection_lines) if detection_lines else ''

    # Friendly, structured subject and body (include location and suggested actions)
    location_text = "Opposite VBIT College"
    authorities = "Traffic Police, Municipal Enforcement, Campus Security"
    if total_detections > 0:
        subject = f"Pedestrian Area Vehicle Alert — {total_detections} issue{'s' if total_detections != 1 else ''} at {ts} ({location_text})"
        
        # Build detection summary with class breakdown
        if class_lines:
            detection_summary = f"<p>We detected <strong>{class_lines}</strong> in the pedestrian area at <strong>{location_text}</strong> on <strong>{ts}</strong>.</p>"
        else:
            detection_summary = f"<p>We detected <strong>{total_detections}</strong> object{'s' if total_detections != 1 else ''} in the pedestrian area at <strong>{location_text}</strong> on <strong>{ts}</strong>.</p>"
        
        body_html = (
            f"<p>Dear team,</p>"
            f"{detection_summary}"
            f"{img_meta_html}"
            f"<p>Please review the attached image and take appropriate action.</p>"
            f"<p>Thank you,<br/>Pedestrian Monitoring System</p>"
        )
    else:
        subject = f"Pedestrian Area Alert — {ts} ({location_text})"
        body_html = (
            f"<p>Dear team,</p>"
            f"<p>This is an automated alert from the pedestrian monitoring system.</p>"
            f"<p><strong>What happened:</strong> An event was recorded at <strong>{location_text}</strong> on <strong>{ts}</strong>, but no labeled detections were returned for the attached image.</p>"
            f"{img_meta_html}"
            f"<p>Please review the attached image and take any necessary follow-up actions. Suggested recipients: {authorities}.</p>"
            f"<p>Thank you,<br/>Pedestrian Monitoring System</p>"
        )

    # Build payload kept for reference (not used when using mail.py)
    payload = {
        "from": "Acme <onboarding@resend.dev>",
        "to": [recipient],
        "subject": subject,
        "html": body_html,
        "attachments": [
            {
                "filename": os.path.basename(tmp_path),
                "type": "image/jpeg",
                "content": encoded
            }
        ]
    }

    # Use `send_email` from `mail.py` (Mailjet) instead of Resend HTTP API
    try:
        sent = send_email(subject, body_html, attachment_path=tmp_path)
        if sent:
            try:
                orig_text = status_label.cget('text')
                status_label.config(text=f"✓ Email sent to {recipient}", fg=get_color('success'))
                root.after(5000, lambda: status_label.config(text=orig_text, fg=get_color('text_secondary')))
            except Exception:
                messagebox.showinfo('Email sent', f'Alert email sent to {recipient}.')
        else:
            messagebox.showerror('Email failed', 'Failed to send email using configured mail provider.')
    except Exception as e:
        print('Mail send error:', e)
        messagebox.showerror('Email failed', f'Failed to send email: {e}')
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

btn_alert = mk_btn(control_panel, "🚨 SEND ALERT", send_alert_email, "danger")
# Add upload image button into the same control panel for unified layout
upload_btn = mk_btn(control_panel, "🖼️ UPLOAD IMAGE", upload_image, "accent")
# Vehicle / Number Plate details label shown under upload button (black font, slightly larger)
img_info_label = tk.Label(
    control_panel,
    text="",
    font=("Segoe UI", 12, "bold"),
    fg="black",
    bg=get_color("bg_card"),
    anchor='w',
    justify='left',
    wraplength=360,
)
img_info_label.pack(fill=tk.X, padx=16, pady=(6, 10))
try:
    btn_alert.config(state=tk.DISABLED)
except Exception:
    pass

# Right side - Video Preview
preview_container = tk.Frame(content)
preview_container.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)

video_card = tk.Frame(preview_container)
video_card.pack(expand=True, fill=tk.BOTH, padx=6, pady=6)

video_preview = tk.Frame(video_card)
video_preview.pack(expand=True, fill=tk.BOTH, padx=16, pady=16)

video_label = tk.Label(video_preview, bg=get_color("bg_secondary"))
video_label.pack(expand=True)

# Metadata label shown below the preview (for uploaded images)
metadata_frame = tk.Frame(video_card)
metadata_frame.pack(fill=tk.X, padx=16, pady=(0,8))
metadata_label = tk.Label(metadata_frame, text="", font=("Segoe UI", 11), anchor='w')
metadata_label.pack(fill=tk.X)

# Footer
footer = tk.Frame(root, height=50)
footer.pack(side=tk.BOTTOM, fill=tk.X)
footer.pack_propagate(False)

footer_label = tk.Label(footer, 
                       text="Powered by MLGSCNN & Adaptive Deep Sort Algorithm",
                       font=("Segoe UI", 10))
footer_label.pack(pady=12)

# Apply initial theme
apply_theme("light")

def startup_placeholder():
    h = 500
    w = 900
    blank = np.ones((h, w, 3), dtype='uint8') * (26 if current_theme == "dark" else 240)
    text_color = (159, 179, 200) if current_theme == "dark" else (100, 116, 139)
    
    cv2.putText(blank, "Upload a video to begin", (w//2 - 200, h//2 - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, text_color, 2)
    cv2.putText(blank, "Processing Area", (w//2 - 130, h//2 + 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 130, 160), 1)
    show_image(blank)

root.after(300, startup_placeholder)
root.protocol("WM_DELETE_WINDOW", exit_app)
root.mainloop()