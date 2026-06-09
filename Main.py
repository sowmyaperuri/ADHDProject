from tkinter import *
from tkinter import filedialog, messagebox
from tkinter import ttk
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score

# ---------------- MAIN WINDOW ----------------
main = Tk()
main.title("ADHD Detection using Pose Estimation")
main.geometry("1100x700")
main.config(bg="#1e1e2f")

# ---------------- STYLE ----------------
style = ttk.Style()
style.theme_use("clam")

style.configure("TButton", font=("Segoe UI", 11), padding=8)
style.configure("TLabel", font=("Segoe UI", 16, "bold"),
                background="#1e1e2f", foreground="white")

# ---------------- GLOBAL VARIABLES ----------------
dataset = None
X = Y = None
X_train = X_test = y_train = y_test = None
scaler = None
svm_cls = None

# Pose model
proto_File = "Models/pose_deploy_linevec.prototxt"
weights_File = "Models/pose_iter_440000.caffemodel"
net = cv2.dnn.readNetFromCaffe(proto_File, weights_File)

# ---------------- FUNCTIONS ----------------

def set_status(msg):
    status_label.config(text=msg)

def uploadDataset():
    global dataset
    file = filedialog.askopenfilename()
    if file == "":
        return
    dataset = pd.read_csv(file)
    text.insert(END, "Dataset Loaded\n\n")
    messagebox.showinfo("Success", "Dataset uploaded!")
    set_status("Dataset Loaded")

def processDataset():
    global dataset, X, Y, scaler

    if dataset is None:
        messagebox.showwarning("Error", "Upload dataset first!")
        return

    data = dataset.values
    X = data[:, :-1]
    Y = data[:, -1]

    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    text.insert(END, "Dataset processed\n\n")
    messagebox.showinfo("Success", "Preprocessing done!")
    set_status("Dataset Processed")

def splitDataset():
    global X, Y, X_train, X_test, y_train, y_test

    if X is None:
        messagebox.showwarning("Error", "Preprocess first!")
        return

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)

    text.insert(END, f"Split Done\nTrain: {len(X_train)} Test: {len(X_test)}\n\n")
    messagebox.showinfo("Success", "Dataset split!")
    set_status("Dataset Split")

def trainSVM():
    global svm_cls

    if X_train is None:
        messagebox.showwarning("Error", "Split dataset first!")
        return

    svm_cls = svm.SVC(kernel="rbf", C=12, gamma="auto")
    svm_cls.fit(X_train, y_train)

    pred = svm_cls.predict(X_test)
    acc = accuracy_score(y_test, pred) * 100

    text.insert(END, f"Model Trained\nAccuracy: {acc:.2f}\n\n")
    messagebox.showinfo("Success", "Model trained!")
    set_status("Model Trained")

def predictADHD(data):
    data = np.array(data).reshape(1, -1)
    data = scaler.transform(data)
    return int(svm_cls.predict(data)[0])

# ---------------- POSE DETECTION ----------------

def detectDisease(frame):
    n_Points = 18
    POSE_PAIRS = [
        [1,0],[1,2],[1,5],[2,3],[3,4],
        [5,6],[6,7],[1,8],[8,9],[9,10],
        [1,11],[11,12],[12,13],[0,14],
        [0,15],[14,16],[15,17]
    ]

    h, w = frame.shape[:2]
    img = np.zeros((h, w, 3), dtype=np.uint8)

    blob = cv2.dnn.blobFromImage(frame, 1.0/255, (368, 368), (0,0,0))
    net.setInput(blob)
    output = net.forward()

    H = output.shape[2]
    W = output.shape[3]

    points = []
    testData = []

    for i in range(n_Points):
        probMap = output[0, i, :, :]
        _, prob, _, point = cv2.minMaxLoc(probMap)

        x = int((w * point[0]) / W)
        y = int((h * point[1]) / H)

        if prob > 0.1:
            cv2.circle(frame, (x, y), 5, (0, 255, 255), -1)
            cv2.putText(frame, str(i), (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            points.append((x, y))
            testData.extend([x, y])
        else:
            points.append(None)
            testData.extend([0, 0])

    for pair in POSE_PAIRS:
        partA, partB = pair
        if points[partA] and points[partB]:
            cv2.line(frame, points[partA], points[partB], (0,255,255), 2)
            cv2.line(img, points[partA], points[partB], (0,255,255), 2)

    pred = predictADHD(testData)
    return frame, img, pred

# ---------------- IMAGE ----------------

def imageDetect():
    if svm_cls is None:
        messagebox.showwarning("Error", "Train model first!")
        return

    file = filedialog.askopenfilename()
    if file == "":
        return

    frame = cv2.imread(file)
    frame, img, pred = detectDisease(frame)

    label = ["Normal", "ADHD"]
    cv2.putText(frame, label[pred], (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.namedWindow("Pose Detection", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Skeleton", cv2.WINDOW_NORMAL)

    cv2.imshow("Pose Detection", frame)
    cv2.imshow("Skeleton", img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ---------------- VIDEO ----------------

def videoDetect():
    if svm_cls is None:
        messagebox.showwarning("Error", "Train model first!")
        return

    file = filedialog.askopenfilename()
    if file == "":
        return

    cap = cv2.VideoCapture(file)

    normal = 0
    abnormal = 0

    cv2.namedWindow("Video Pose Detection", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, img, pred = detectDisease(frame)

        if pred == 0:
            normal += 1
        else:
            abnormal += 1

        cv2.imshow("Video Pose Detection", frame)

        key = cv2.waitKey(1)

        if key == 27:  # ESC
            break

        # Detect window closed manually
        if cv2.getWindowProperty("Video Pose Detection", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()

    result = "NORMAL" if normal >= abnormal else "ADHD"
    messagebox.showinfo("Result", f"Prediction: {result}")

# ---------------- UI ----------------

title = ttk.Label(main, text="ADHD Detection using Pose Estimation")
title.pack(pady=20)

frame = Frame(main, bg="#1e1e2f")
frame.pack()

buttons = [
    ("Upload Dataset", uploadDataset),
    ("Preprocess Dataset", processDataset),
    ("Split Dataset", splitDataset),
    ("Train SVM", trainSVM),
    ("Detect Image", imageDetect),
    ("Detect Video", videoDetect)
]

for i, (txt, func) in enumerate(buttons):
    ttk.Button(frame, text=txt, command=func).grid(row=i, column=0, padx=20, pady=10)

text = Text(main, height=15, width=80)
text.pack(pady=10)

status_label = Label(main, text="Ready", bg="#1e1e2f", fg="lightgreen")
status_label.pack()

# ---------------- RUN ----------------
main.mainloop()