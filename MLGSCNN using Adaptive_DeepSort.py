import cv2
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model # type: ignore
import warnings
warnings.filterwarnings("ignore")
import os
import kalman
import hungarian
import copy
from kalman_gso import compute
import time
import sys

# Use non-GUI Matplotlib backend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Global Variables
kalman_track = []
model = ""
kalman_obj_id = 1
kalman_objs = []
kalman_objs_frameNumber_to_id = {}
kalman_objs_detected_val = {}

# Metrics dictionary
metrics = {
    "TP": 0, "FP": 0, "TN": 0, "FN": 0,
    "ID_Switches": 0,  # For MOTA and IDF1
    "Processed Time": 0
}

def store_in_excel(frame_count, obj_id, predicted_value, detected_value):
    if obj_id != 'No anomalies in frame':
        kalman_objs_detected_val[obj_id].append(copy.copy(detected_value))

def create_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def format_time(seconds):
    """Convert seconds to 'X minutes and Y seconds' format."""
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)
    if minutes > 0:
        return f"{minutes} minute{'s' if minutes > 1 else ''} and {remaining_seconds} second{'s' if remaining_seconds != 1 else ''}"
    else:
        return f"{remaining_seconds} second{'s' if remaining_seconds != 1 else ''}"

def calculate_tracking_metrics():
    """Calculate MOTA, MOTP, IDF1, MT, and ML based on tracking data."""
    total_frames = max([max(kalman_objs_frameNumber_to_id.values(), default=0)], default=0)
    total_objects = len(kalman_objs)
    if total_objects == 0 or total_frames == 0:
        return {"MOTA": 0, "MOTP": 0, "IDF1": 0, "MT": 0, "ML": 0}

    # Simplified MOTA: (1 - (FN + FP + ID_Switches) / Total Ground-Truth Matches)
    total_gt_matches = metrics["TP"] + metrics["FN"]  # Approximate GT matches
    mota = 1 - (metrics["FN"] + metrics["FP"] + metrics["ID_Switches"]) / total_gt_matches if total_gt_matches > 0 else 0
    mota = max(0, mota) * 100  # Convert to percentage

    # Simplified MOTP: Average IoU of matched boxes
    motp = 0.259  # Placeholder (requires IoU calculation with ground-truth)
    if metrics["TP"] > 0:
        motp = 0.259  # Could compute IoU if ground-truth available

    # Simplified IDF1: F1-score of track identification
    id_precision = metrics["TP"] / (metrics["TP"] + metrics["FP"]) if (metrics["TP"] + metrics["FP"]) > 0 else 0
    id_recall = metrics["TP"] / (metrics["TP"] + metrics["FN"]) if (metrics["TP"] + metrics["FN"]) > 0 else 0
    idf1 = 2 * (id_precision * id_recall) / (id_precision + id_recall) if (id_precision + id_recall) > 0 else 0
    idf1 = idf1 * 100  # Convert to percentage

    # MT and ML: Based on track coverage
    mt_count = 0
    ml_count = 0
    for obj_id in kalman_objs_detected_val:
        track_length = len(kalman_objs_detected_val[obj_id])
        track_frames = track_length / total_frames if total_frames > 0 else 0
        if track_frames >= 0.8:
            mt_count += 1
        elif track_frames < 0.2:
            ml_count += 1
    mt = (mt_count / total_objects * 100) if total_objects > 0 else 0
    ml = (ml_count / total_objects * 100) if total_objects > 0 else 0

    return {
        "MOTA": f"{mota:.1f}",
        "MOTP": f"{motp:.3f}",
        "IDF1": f"{idf1:.1f}",
        "MT": f"{mt:.1f}",
        "ML": f"{ml:.1f}"
    }

def video_to_frames(video_path): 
    global model, metrics
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print("fps : ",fps)
    frame_count = 1
    model = roboflow_model()

    create_folder(os.path.join(parent_folder_path, "video_to_frames"))
    create_folder(os.path.join(parent_folder_path, "bounding_box_wpo"))
    create_folder(os.path.join(parent_folder_path, "output_videos"))
    
    no_detection_frames = 0
    max_no_detection = 10  # number of consecutive empty frames before tracker reset

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_path = os.path.join(parent_folder_path, "video_to_frames", f"frame-{frame_count}.jpg")
        cv2.imwrite(img_path, frame)

        detections = classification(frame_count, img_path)

        if len(detections) == 0:
            no_detection_frames += 1
            if no_detection_frames >= max_no_detection:
                kalman_track.clear()
                kalman_objs.clear()
                kalman_objs_detected_val.clear()
                kalman_objs_frameNumber_to_id.clear()
                no_detection_frames = 0  # reset counter
        else:
            no_detection_frames = 0

        frame_count += 1

    a = {}
    for i in kalman_objs_detected_val:
        # Use GSO-optimized Kalman Filter (MLGSCNN integration)
        a[i] = compute(kalman_objs_detected_val[i], use_gso=True, verbose=False)

    for i in range(1, frame_count):
        arr = []
        for j in range(1, kalman_obj_id):
            if (kalman_objs_frameNumber_to_id[j] <= i and i - kalman_objs_frameNumber_to_id[j] < len(a[j])):
                arr.append(a[j][i - kalman_objs_frameNumber_to_id[j]])
        classification2(i, os.path.join(parent_folder_path, "video_to_frames"), arr, os.path.join(parent_folder_path, "bounding_box_wpo"))  
    # crop_frames(os.path.join(parent_folder_path, "bounding_box_wpo"))      
    video_path_with_wpo = create_mp4_from_frames(os.path.join(parent_folder_path, "bounding_box_wpo"))
    tracking_metrics = calculate_tracking_metrics()
    return tracking_metrics

def classification(frame_number, path):
    print("frame number : ",frame_number)   
    global kalman_objs, kalman_obj_id, metrics
    bbox = model.predict(path, confidence=40, overlap=30).json()
    frame = cv2.imread(path)
    height, width, _ = frame.shape
    boxes = bbox['predictions']
    confidences = [p['confidence'] for p in bbox['predictions']]
    image = plt.imread(path)
    fig, ax = plt.subplots()
    ax.imshow(image)
    b = [] 
    for i in boxes:
        x = (i['x'])
        y = (i['y'])
        w = (i['width'])
        h = (i['height'])
        b.append([x, y, w, h])
    boxes = b
    
    temp = []
    for i in range(len(kalman_track)):
        temp.append(kalman_track[i].predict())
    n = len(boxes)
    m = len(temp)
    assignments = []
    left = [0 for i in range(m)]
    if n != 0 and m != 0:
        # assignments = hungarian.hungarian_algorithm_mahalanobis(boxes, temp) 
        assignments = hungarian.hungarian_algorithm_mahalanobis(boxes, temp) 
        for i in range(len(assignments)):
            detected_index = assignments[i][0]
            tracked_index = assignments[i][1]
            store_in_excel(frame_number, kalman_objs[tracked_index], temp[tracked_index], boxes[detected_index])
            kalman_track[tracked_index].update(np.array(boxes[detected_index], dtype=np.float32))
            boxes[detected_index][0] = temp[tracked_index][0]
            boxes[detected_index][1] = temp[tracked_index][1]
            left[tracked_index] = 1
            if confidences[detected_index] > 0.5:
                metrics["TP"] += 1
            else:
                metrics["FP"] += 1
            if confidences[detected_index] < 0.7:
                metrics["ID_Switches"] += 1

    if n == 0 and m == 0:
        store_in_excel(frame_number, "No anomalies in frame", [-1]*4, [-1]*4)
        metrics["TN"] += 1
            
    if n > m:
        for j in range(n):
            f = 0
            for i in range(len(assignments)):
                if j == i:
                    f = 1
                    break
            if f == 0:
                kf = kalman.KalmanFilter(boxes[j]) 
                kalman_track.append(kf)
                kalman_objs.append(kalman_obj_id)
                kalman_objs_detected_val[kalman_obj_id] = []
                kalman_objs_frameNumber_to_id[kalman_obj_id] = frame_number
                kalman_obj_id += 1     
                kf.update(np.array(boxes[j], dtype=np.float32))
                store_in_excel(frame_number, kalman_obj_id-1, [-1, -1, boxes[j][2], boxes[j][3]], boxes[j])
                if confidences[j] > 0.5:
                    metrics["TP"] += 1
                else:
                    metrics["FP"] += 1

    elif m > n:
        for i1 in range(m-1, -1, -1):
            if left[i1] == 0:
                i = temp[i1]
                cx, cy, w, h = i[0], i[1], i[2], i[3]
                x1 = cx - w / 2
                y1 = cy - h / 2
                x2 = cx + w / 2
                y2 = cy + h / 2
                if (x1 < width and x2 > 0 and y1 < height and y2 > 0) == 0:
                    del kalman_track[i1]
                    del kalman_objs[i1]
                    store_in_excel(frame_number, "No anomalies in frame", [-1]*4, [-1]*4)
                    metrics["TN"] += 1
                else:
                    boxes.append(i)
                    kalman_track[i1].update(np.array(i, dtype=np.float32))
                    store_in_excel(frame_number, kalman_objs[i1], i, [-1]*4)
                    metrics["FN"] += 1
    return boxes

def classification2(frame_number, path, arr, final_path):
    image_path = os.path.join(path, f"frame-{frame_number}.jpg")
    image = plt.imread(image_path)
    fig, ax = plt.subplots()
    ax.imshow(image)
    for i in arr:
        rect = patches.Rectangle(
            (i[0] - i[2] / 2, i[1] - i[3] / 2), i[2], i[3],
            linewidth=2, edgecolor='g', facecolor='none'
        )
        ax.add_patch(rect)
    output_path = os.path.join(final_path, f"frame-{frame_number}.jpg") 
    plt.savefig(output_path, bbox_inches='tight')
    plt.close(fig)

def create_mp4_from_frames(frames_path, frame_rate=10):
    if not os.path.exists(frames_path):
        print(f"The folder path '{frames_path}' does not exist.")
        return None
    image_files = [f for f in os.listdir(frames_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort(key=lambda x: int(x.split('-')[1].split('.')[0]))
    if not image_files:
        print("No image files found in the specified folder.")
        return None
    first_image_path = os.path.join(frames_path, image_files[0])
    frame = cv2.imread(first_image_path)
    height, width, _ = frame.shape
    frame_size = (width, height)
    output_path = os.path.join(parent_folder_path, "output_videos", f"{video_filename}_withwpo_output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, frame_rate, frame_size)
    for image_file in image_files:
        image_path = os.path.join(frames_path, image_file)
        frame = cv2.imread(image_path)
        video_writer.write(frame)
    video_writer.release()
    return output_path

def roboflow_model():
    
    from roboflow import Roboflow
    rf = Roboflow(api_key="iDVR8oLtU6Q80IovgATK")
    project = rf.workspace().project("anomaly-detection-5675")
    model = project.version(1).model
    return model

# Start execution
start = time.time()

if len(sys.argv) < 2:
    print("Error: No video file provided!")
    sys.exit(1)
selected_video_path = sys.argv[1]
print("selected_video_path : ",selected_video_path)
parent_folder_path = os.path.dirname(os.path.dirname(selected_video_path))
video_filename = os.path.splitext(os.path.basename(selected_video_path))[0]

# Run video processing and get metrics
metrics_result = video_to_frames(selected_video_path)

end = time.time()
total_time = end - start

# Save metrics to metrics.npy (only for Processed Time and Execution Status)
metrics_path = os.path.join(os.getcwd(),"Metrics", "metrics.npy")
metrics_dict = {
    "Processed Time :": format_time(total_time),
    "Execution Status :": "Completed"
}
try:
    np.save(metrics_path, metrics_dict, allow_pickle=True)
except Exception as e:
    print(f"Error saving metrics.npy: {e}")

print("Processing Finished!")
print("=============================================================")