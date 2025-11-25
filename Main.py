from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from PIL import Image, ImageTk

# Global filename
global filename

# YOLO model setup
def load_yolo_model():
    net = cv2.dnn.readNet("yolov4.weights")
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]
    return net, output_layers


# Function to predict path using LSTM
def predict_path_lstm(data):
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(data.shape[1], data.shape[2])))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')

    # Assuming 'data' is a placeholder for preprocessed input (e.g., speed, angle, etc.)
    predictions = model.predict(data)
    return predictions

# Calculate average line

def calculate_average_line(lines):
    if len(lines) == 0:
        return None
    x1_sum, y1_sum, x2_sum, y2_sum = 0, 0, 0, 0
    for line in lines:
        x1_sum += line[0]
        y1_sum += line[1]
        x2_sum += line[2]
        y2_sum += line[3]

    return [int(x1_sum / len(lines)), int(y1_sum / len(lines)), int(x2_sum / len(lines)), int(y2_sum / len(lines))]

# Lane detection with YOLO integration
def lane_detection(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
    blur = cv2.GaussianBlur(gray, (5, 5), 0)  # Blur to reduce noise
    edges = cv2.Canny(blur, 50, 150)  # Edge detection

    height, width = image.shape[:2]
    vertices = np.array([[(0, height), (width * 0.5, height * 0.6), (width, height * 0.6), (width, height)]], dtype=np.int32)
    masked_edges = cv2.fillPoly(edges, [vertices], 255)

    # Integrating YOLO for lane detection
    net, output_layers = load_yolo_model()
    blob = cv2.dnn.blobFromImage(image, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    detections = net.forward(output_layers)

    for output in detections:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:  # Detection threshold
                center_x, center_y, w, h = (detection[0:4] * np.array([width, height, width, height])).astype('int')
                x, y = int(center_x - w / 2), int(center_y - h / 2)
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Hough Transform
    lines = cv2.HoughLinesP(masked_edges, rho=2, theta=np.pi/180, threshold=100, minLineLength=40, maxLineGap=5)

    left_lane_lines, right_lane_lines = [], []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        slope = (y2 - y1) / (x2 - x1)
        if slope < 0:  # Negative slope indicates left lane
            left_lane_lines.append([x1, y1, x2, y2])
        else:  # Positive slope indicates right lane
            right_lane_lines.append([x1, y1, x2, y2])

    left_lane = calculate_average_line(left_lane_lines)
    right_lane = calculate_average_line(right_lane_lines)

    if left_lane is None or right_lane is None:
        return "Straight"

    mid_point = width // 2
    left_lane_x = (left_lane[0] + left_lane[2]) / 2
    right_lane_x = (right_lane[0] + right_lane[2]) / 2

    if left_lane_x < mid_point - 50:  # Turn left
        return "Left"
    elif right_lane_x > mid_point + 50:  # Turn right
        return "Right"
    else:
        return "Straight"


def lane_Detection(image):
    """
    Function to detect lane lines in an image and determine if the car should go left, right, or straight. 
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
    blur = cv2.GaussianBlur(gray, (5, 5), 0)  # Blur to reduce noise
    edges = cv2.Canny(blur, 50, 150)  # Edge detection
    
    # Define region of interest (ROI) for lane lines
    height, width = image.shape[:2]
    vertices = np.array([[(0, height), (width * 0.5, height * 0.6), (width, height * 0.6), (width, height)]], dtype=np.int32)
    masked_edges = cv2.fillPoly(edges, [vertices], 255)
    
    # Hough Transform to detect lines
    lines = cv2.HoughLinesP(masked_edges, rho=2, theta=np.pi/180, threshold=100, minLineLength=40, maxLineGap=5)
    
    left_lane_lines = []
    right_lane_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        slope = (y2 - y1) / (x2 - x1)
        if slope < 0:  # Negative slope indicates left lane
            left_lane_lines.append([x1, y1, x2, y2])
        else:  # Positive slope indicates right lane
            right_lane_lines.append([x1, y1, x2, y2])
    
    # Calculate average lane lines for left and right
    left_lane = calculate_average_line(left_lane_lines)
    right_lane = calculate_average_line(right_lane_lines)
    # Determine steering direction
    if left_lane is None or right_lane is None:
        return "Straight"  # If no lane lines detected, go straight
    
    mid_point = width // 2
    left_lane_x = (left_lane[0] + left_lane[2]) / 2
    right_lane_x = (right_lane[0] + right_lane[2]) / 2
    print(left_lane_x)
    print(right_lane_x)
    print(str(mid_point)+" "+str(width))
    
    if left_lane_x < mid_point - 50:  # Turn left
        return "Left"
    elif right_lane_x > mid_point + 50:  # Turn right
        return "Right"
    else:
        return "Straight"

def calculateLines(frame, lines):
    left = []
    right = []
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        y_intercept = parameters[1]
        if slope < 0:
            left.append((slope, y_intercept))
        else:
            right.append((slope, y_intercept))
    left_avg = np.average(left, axis = 0)
    right_avg = np.average(right, axis = 0)
    left_line = calculateCoordinates(frame, left_avg)
    right_line = calculateCoordinates(frame, right_avg)
    return np.array([left_line, right_line])

# Upload video
def uploadVideo():
    global filename
    filename = filedialog.askopenfilename(initialdir="Video")
    text.delete('1.0', END)
    text.insert(END, filename + " loaded\n\n")

# Path detection with LSTM integration
def pathdetection():
    global filename
    text.delete('1.0', END)
    camera = cv2.VideoCapture(filename)
    while True:
        grabbed, frame = camera.read()
        if frame is not None:
            frame = cv2.resize(frame, (400, 400))
            direction = lane_detction(frame)
            # Predict path using LSTM placeholder
            cv2.putText(frame, direction, (10, 25),  cv2.FONT_HERSHEY_SIMPLEX,0.9, (0, 0, 255), 3)
            cv2.imshow("Sign Langauge Prediction", frame)
            keypress = cv2.waitKey(1) & 0xFF
            if keypress == ord("q"):
                break
        else:
            break
    camera.release()
    cv2.destroyAllWindows()

def cannyDetection(img):
    grayImg = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurImg = cv2.GaussianBlur(grayImg, (5, 5), 0)
    cannyImg = cv2.Canny(blurImg, 50, 150)
    return cannyImg

def segmentDetection(img):
    height = img.shape[0]
    polygons = np.array([[(0, height), (800, height), (380, 290)]])
    maskImg = np.zeros_like(img)
    cv2.fillPoly(maskImg, polygons, 255)
    segmentImg = cv2.bitwise_and(img, maskImg)
    return segmentImg

def calculateCoordinates(frame, parameters):
    if type(parameters) == np.ndarray:
        slope, intercept = parameters
        y1 = frame.shape[0]
        y2 = int(y1 - 150)
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
    else:
        x1 = 2
        y1 = 2
        x2 = 2
        y2 = 2
    return np.array([x1, y1, x2, y2])

def visualizeLines(frame, lines):
    lines_visualize = np.zeros_like(frame)
    if lines is not None:
        for x1, y1, x2, y2 in lines:
            try:
                cv2.line(lines_visualize, (x1, y1), (x2, y2), (0, 255, 0), 5)
            except:
                pass
    return lines_visualize

def pathDetection():
    global filename
    text.delete('1.0', END)
    camera = cv2.VideoCapture(filename)
    while(True):
        (grabbed, frame) = camera.read()
        if frame is not None:
            img = cv2.resize(frame, (400, 400))
            direction = lane_Detection(img)
            frame = cv2.resize(frame, (600, 600))
            canny = cannyDetection(frame)
            segment = segmentDetection(canny)
            hough = cv2.HoughLinesP(segment, 2, np.pi / 180, 100, np.array([]), minLineLength = 100, maxLineGap = 50)
            if hough is not None:
                lines = calculateLines(frame, hough)
                linesVisualize = visualizeLines(frame, lines)
                output = cv2.addWeighted(frame, 0.9, linesVisualize, 1, 1)
            else:
                output = frame
            cv2.putText(output, direction, (10, 25),  cv2.FONT_HERSHEY_SIMPLEX,0.9, (0, 0, 255), 3)
            cv2.imshow("Sign Langauge Prediction", output)
            keypress = cv2.waitKey(1) & 0xFF
            if keypress == ord("q"):
                break
        else:
            break
    camera.release()
    cv2.destroyAllWindows()

# Main GUI setup
main = tkinter.Tk()
main.title("Lane & Path Detection")
main.geometry("1300x1200")

# Load the image and resize it to fit the window
image = Image.open("Design.png")
image = image.resize((1300, 1200), Image.ANTIALIAS)
bg_image = ImageTk.PhotoImage(image)


# Create a Label to display the background image
bg_label = Label(main, image=bg_image)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)

'''
font = ('times', 16, 'bold')
title = Label(main, text='Lane & Path Detection')
title.config(bg='chocolate', fg='white')
title.config(font=font)
title.config(height=3, width=120)
title.place(x=0, y=5)'''

font1 = ('times', 13, 'bold')
upload = Button(main, text="Upload Video", command=uploadVideo)
upload.place(x=700, y=350)
upload.config(font=font1)

pathButton = Button(main, text="Lane & Path Detection", command=pathDetection)
pathButton.place(x=700, y=500)
pathButton.config(font=font1)

exitButton = Button(main, text="Exit", command=main.destroy)
exitButton.place(x=700, y=600)
exitButton.config(font=font1)

font1 = ('times', 12, 'bold')
text = Text(main, height=20, width=80)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10, y=350)
text.config(font=font1)

main.config(bg='light salmon')
main.mainloop()































# """
# Improved Lane & Path Detection (single-file)
# - Robust lane detection using HLS color threshold + Canny
# - Proper ROI masking (bitwise_and)
# - Hough with safety checks
# - Averaging + exponential smoothing across frames
# - YOLO model loaded once (optional integration; disabled by default)
# - Fixes: division-by-zero, missing/typo function names, GUI responsiveness

# Requirements:
# - OpenCV (cv2), numpy, Pillow, tensorflow (only if LSTM or YOLO used)
# - yolov4.weights and yolov4.cfg if YOLO enabled (optional)

# Usage: run the script and click "Upload Video" -> choose a video -> click "Lane & Path Detection"
# """

# from tkinter import filedialog, Text, Button, Label, Tk, END
# from PIL import Image, ImageTk
# import tkinter as tk
# root = tk.Tk()
# root.geometry("1200x800")
# import cv2
# import numpy as np
# from collections import deque
# import os

# # ---- CONFIG ----
# YOLO_ENABLED = False  # set True only if you have yolov4.weights and yolov4.cfg and want object boxes
# YOLO_CONF_THRESH = 0.5
# SMOOTHING_ALPHA = 0.2  # exponential smoothing factor for lane x positions
# FRAME_RESIZE = (600, 400)  # display size for processing

# # global state
# filename = None
# yolo_net = None
# yolo_output_layers = None
# smooth_left_x = None
# smooth_right_x = None

# # load YOLO once (optional)
# def load_yolo_model(cfg_path='yolov4.cfg', weights_path='yolov4.weights'):
#     global yolo_net, yolo_output_layers
#     if yolo_net is not None:
#         return yolo_net, yolo_output_layers
#     if not (os.path.exists(cfg_path) and os.path.exists(weights_path)):
#         print('YOLO files not found; disabling YOLO integration')
#         return None, None
#     net = cv2.dnn.readNet(weights_path, cfg_path)
#     layer_names = net.getLayerNames()
#     output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
#     yolo_net = net
#     yolo_output_layers = output_layers
#     return net, output_layers

# # Helper: region of interest mask
# def region_of_interest(img, vertices):
#     mask = np.zeros_like(img)
#     if len(img.shape) > 2:
#         channel_count = img.shape[2]
#         ignore_mask_color = (255,) * channel_count
#     else:
#         ignore_mask_color = 255
#     cv2.fillPoly(mask, vertices, ignore_mask_color)
#     masked = cv2.bitwise_and(img, mask)
#     return masked

# # HLS threshold to isolate lane colors (white and yellow generally)
# def hls_threshold(img):
#     hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
#     # white mask
#     lower_white = np.array([0, 200, 0])
#     upper_white = np.array([180, 255, 255])
#     white_mask = cv2.inRange(hls, lower_white, upper_white)
#     # yellow mask
#     lower_yellow = np.array([10, 0, 100])
#     upper_yellow = np.array([40, 255, 255])
#     yellow_mask = cv2.inRange(hls, lower_yellow, upper_yellow)
#     mask = cv2.bitwise_or(white_mask, yellow_mask)
#     return mask

# # Safe averaging of lines; returns (x1,y1,x2,y2) or None
# def average_lane_lines(lines):
#     if not lines or len(lines) == 0:
#         return None
#     x1s = []
#     y1s = []
#     x2s = []
#     y2s = []
#     for l in lines:
#         x1s.append(l[0])
#         y1s.append(l[1])
#         x2s.append(l[2])
#         y2s.append(l[3])
#     return [int(np.mean(x1s)), int(np.mean(y1s)), int(np.mean(x2s)), int(np.mean(y2s))]

# # Convert line parameters (slope, intercept) to coordinates
# def line_from_parameters(frame_shape, params):
#     try:
#         slope, intercept = params
#     except Exception:
#         return None
#     if slope == 0:
#         return None
#     y1 = frame_shape[0]
#     y2 = int(y1 * 0.6)
#     x1 = int((y1 - intercept) / slope)
#     x2 = int((y2 - intercept) / slope)
#     return np.array([x1, y1, x2, y2])

# # Robust lane detector for a single frame
# def detect_lanes(frame, visualize=False):
#     # Resize for consistent processing
#     proc = cv2.resize(frame, FRAME_RESIZE)
#     height, width = proc.shape[:2]

#     # Color threshold (HLS) + blur
#     color_mask = hls_threshold(proc)
#     blurred = cv2.GaussianBlur(color_mask, (5, 5), 0)

#     # Canny
#     edges = cv2.Canny(blurred, 50, 150)

#     # ROI polygon
#     vertices = np.array([[(0, height), (int(width * 0.45), int(height * 0.6)),
#                           (int(width * 0.55), int(height * 0.6)), (width, height)]], dtype=np.int32)
#     masked_edges = region_of_interest(edges, vertices)

#     # Hough lines
#     lines = cv2.HoughLinesP(masked_edges, rho=1, theta=np.pi/180, threshold=50, minLineLength=40, maxLineGap=80)

#     left_lines = []
#     right_lines = []

#     if lines is not None:
#         for l in lines:
#             x1, y1, x2, y2 = l.reshape(4)
#             # avoid vertical lines
#             if x2 == x1:
#                 continue
#             slope = (y2 - y1) / (x2 - x1)
#             if abs(slope) < 0.3:  # ignore near-horizontal lines
#                 continue
#             intercept = y1 - slope * x1
#             if slope < 0:
#                 left_lines.append((slope, intercept))
#             else:
#                 right_lines.append((slope, intercept))

#     left_lane = None
#     right_lane = None

#     if left_lines:
#         left_avg = np.average(left_lines, axis=0)
#         left_lane = line_from_parameters(proc.shape, left_avg)
#     if right_lines:
#         right_avg = np.average(right_lines, axis=0)
#         right_lane = line_from_parameters(proc.shape, right_avg)

#     # If still None, try a fallback using simple Hough on original edges
#     if left_lane is None and right_lane is None and lines is not None:
#         avg = average_lane_lines([l.reshape(4) for l in lines])
#         if avg is not None:
#             # split by midpoint
#             mid = width // 2
#             if avg[0] < mid:
#                 left_lane = avg
#             else:
#                 right_lane = avg

#     # Upscale lane coordinates back to original frame size if needed
#     scale_x = frame.shape[1] / float(width)
#     scale_y = frame.shape[0] / float(height)

#     def scale_line(line):
#         if line is None:
#             return None
#         return [int(line[0] * scale_x), int(line[1] * scale_y), int(line[2] * scale_x), int(line[3] * scale_y)]

#     left_lane_scaled = scale_line(left_lane)
#     right_lane_scaled = scale_line(right_lane)

#     # visualization optional
#     if visualize:
#         vis = frame.copy()
#         if left_lane_scaled is not None:
#             try:
#                 cv2.line(vis, (left_lane_scaled[0], left_lane_scaled[1]), (left_lane_scaled[2], left_lane_scaled[3]), (0, 255, 0), 6)
#             except Exception:
#                 pass
#         if right_lane_scaled is not None:
#             try:
#                 cv2.line(vis, (right_lane_scaled[0], right_lane_scaled[1]), (right_lane_scaled[2], right_lane_scaled[3]), (0, 255, 0), 6)
#             except Exception:
#                 pass
#         return left_lane_scaled, right_lane_scaled, vis

#     return left_lane_scaled, right_lane_scaled, None

# # Determine direction from lanes with smoothing
# def determine_direction(left, right, frame_width):
#     global smooth_left_x, smooth_right_x
#     mid_point = frame_width / 2

#     left_center = None
#     right_center = None
#     if left is not None:
#         left_center = (left[0] + left[2]) / 2
#     if right is not None:
#         right_center = (right[0] + right[2]) / 2

#     # combine available centers
#     if left_center is None and right_center is None:
#         return 'Straight'

#     # if one side missing, make a reasonable estimate
#     if left_center is None:
#         lane_center = right_center - frame_width * 0.4  # estimate left from right
#     elif right_center is None:
#         lane_center = left_center + frame_width * 0.4
#     else:
#         lane_center = (left_center + right_center) / 2

#     # smoothing
#     if smooth_left_x is None:
#         smooth_left_x = lane_center
#     else:
#         smooth_left_x = SMOOTHING_ALPHA * lane_center + (1 - SMOOTHING_ALPHA) * smooth_left_x

#     if smooth_left_x < mid_point - 40:
#         return 'Left'
#     elif smooth_left_x > mid_point + 40:
#         return 'Right'
#     else:
#         return 'Straight'

# # ---- GUI Helpers ----

# def upload_video():
#     global filename
#     filename = filedialog.askopenfilename(initialdir='.', title='Select Video', filetypes=(('MP4 files', '*.mp4'), ('All files', '*.*')))
#     text.delete('1.0', END)
#     if filename:
#         text.insert(END, f'Loaded: {filename}\n')


# def run_path_detection():
#     global filename, yolo_net, yolo_output_layers
#     text.delete('1.0', END)
#     if not filename:
#         text.insert(END, 'Please upload a video first.\n')
#         return

#     cap = cv2.VideoCapture(filename)
#     if YOLO_ENABLED:
#         # attempt to load yolo if requested
#         yolo_net, yolo_output_layers = load_yolo_model()

#     while True:
#         grabbed, frame = cap.read()
#         if not grabbed or frame is None:
#             break

#         # resize for display
#         display_frame = cv2.resize(frame, (800, int(frame.shape[0] * (800/frame.shape[1]))))

#         left, right, vis = detect_lanes(display_frame, visualize=True)
#         direction = determine_direction(left, right, display_frame.shape[1])

#         # optionally draw text and optionally box detections from YOLO
#         output = vis if vis is not None else display_frame
#         cv2.putText(output, direction, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

#         if YOLO_ENABLED and yolo_net is not None:
#             # run YOLO at lower frequency if desired; here we run every frame (may be slow)
#             blob = cv2.dnn.blobFromImage(display_frame, 1/255.0, (416, 416), swapRB=True, crop=False)
#             yolo_net.setInput(blob)
#             detections = yolo_net.forward(yolo_output_layers)
#             h, w = display_frame.shape[:2]
#             for out in detections:
#                 for det in out:
#                     scores = det[5:]
#                     class_id = np.argmax(scores)
#                     conf = scores[class_id]
#                     if conf > YOLO_CONF_THRESH:
#                         cx = int(det[0] * w)
#                         cy = int(det[1] * h)
#                         bw = int(det[2] * w)
#                         bh = int(det[3] * h)
#                         x = int(cx - bw/2)
#                         y = int(cy - bh/2)
#                         cv2.rectangle(output, (x, y), (x + bw, y + bh), (255, 0, 0), 2)

#         cv2.imshow('Lane & Path Detection', output)
#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):
#             break

#     cap.release()
#     cv2.destroyAllWindows()

# # ---- Build GUI ----
# main = Tk()
# root.geometry("1200x800")
# main.title('Lane & Path Detection - Improved')
# main.geometry('1200x800')

# # background image (if exists)
# try:
#     bg = Image.open('Design.png')
#     bg = bg.resize((1200, 800), Image.LANCZOS)
#     bg_img = ImageTk.PhotoImage(bg)
#     bg_label = Label(main, image=bg_img)
#     bg_label.place(x=0, y=0, relwidth=1, relheight=1)
# except Exception:
#     main.config(bg='light salmon')

# upload_btn = Button(main, text='Upload Video', command=upload_video)
# upload_btn.place(x=850, y=300)

# run_btn = Button(main, text='Lane & Path Detection', command=run_path_detection)
# run_btn.place(x=850, y=360)

# exit_btn = Button(main, text='Exit', command=main.destroy)
# exit_btn.place(x=850, y=420)

# font1 = ('times', 12, 'bold')
# for b in (upload_btn, run_btn, exit_btn):
#     b.config(font=font1)

# text = Text(main, height=20, width=70)
# text.place(x=20, y=300)
# text.config(font=font1)

# main.mainloop()

