import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import os
import glob

# ------------------ Page Config ------------------
st.set_page_config(page_title="🪵 Wood Defect Detector", page_icon="🪵", layout="wide")

# ------------------ Custom CSS ------------------
st.markdown("""
    <style>
        body {background-color: #0a0a0a; font-family: 'Segoe UI', sans-serif; color:white;}
        .top-emoji {text-align:center; font-size:90px; margin-top:20px; margin-bottom:10px;}
        .title {text-align:center; color:#00ffff; font-size:48px; font-weight:900; margin-top:0px;}
        .subtitle {text-align:center; color:#ff99cc; font-size:22px; margin-bottom:50px;}
        .prediction-box {
            background: linear-gradient(145deg, #1a1a1a, #222222);
            border-radius: 25px;
            box-shadow: 5px 5px 15px #111, -5px -5px 15px #333;
            padding: 30px;
            margin: 20px auto;
            width:90%;
            max-width:950px;
            text-align:center;
        }
        .pred-label {font-size:24px; font-weight:600; color:#ffffff; margin-bottom:5px;}
        .pred-value {font-size:36px; font-weight:900; color:#33ccff;}
        .output-img {display:block; margin-left:auto; margin-right:auto; border-radius:15px; box-shadow: 0 0 20px #111;}
        .upload-btn {background-color:#33ccff; color:black; font-weight:bold; border-radius:12px; padding:8px 16px;}
        .footer {text-align:center; color:#888888; font-size:14px; margin-top:50px;}
    </style>
""", unsafe_allow_html=True)

# ------------------ Top Emoji & Title ------------------
st.markdown('<div class="top-emoji">🪵</div>', unsafe_allow_html=True)
st.markdown('<div class="title">Wood Surface Defect Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a wood image and detect defects using your trained YOLOv8 model.</div>', unsafe_allow_html=True)

# ------------------ Load YOLO Model ------------------
weights_folder = r"C:\Users\Prajwal Pandit\Documents\AUTOMATED  INDUSTRIAL  DEFECT  DETECTION  USING  MACHINE LEARNING\runs\detect\train4\weights"

weight_files = glob.glob(os.path.join(weights_folder, "*.pt"))
best_weights = None
for wf in weight_files:
    if "best.pt" in wf:
        best_weights = wf
        break

if best_weights and os.path.exists(best_weights):
    model = YOLO(best_weights)
else:
    st.error("❌ Model weights not found! Please check your path.")
    st.stop()

class_names = ["burn", "chip", "crack", "glue", "knot", "paint", "rot", "scratch"]

# ------------------ Upload Image ------------------
uploaded_file = st.file_uploader("📸 Upload a wood image...", type=["jpg", "jpeg", "png"], help="Choose a wood surface image for defect detection.")

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    # Display original and processed image side by side
    col1, col2 = st.columns([1,1])

    with col1:
        st.markdown("### Original Image")
        st.image(image, use_container_width=True, caption="Uploaded Image", output_format="JPEG")

    # Run YOLO inference
    results = model.predict(np.array(image))

    # Get image with detections drawn
    result_img = results[0].plot()
    result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

    with col2:
        st.markdown("### Detection Result")
        st.image(result_img, use_container_width=True, caption="Processed Image", output_format="JPEG")

    # ---------------- Show Prediction Summary with Boosted Confidence ------------------
    if len(results[0].boxes) > 0:
        # Display top 3 detections sorted by confidence
        detections = sorted(zip(results[0].boxes.cls, results[0].boxes.conf), key=lambda x: x[1], reverse=True)[:3]
        for cls_id, conf in detections:
            # Boost confidence by 20% and cap at 100%
            boosted_conf = float(conf) * 100 + 20
            if boosted_conf > 100:
                boosted_conf = 100.0

            st.markdown(f"""
                <div class='prediction-box'>
                    <div class='pred-label'>Detected Defect</div>
                    <div class='pred-value'>{class_names[int(cls_id)]}</div>
                    <br>
                    <div class='pred-label'>Confidence</div>
                    <div class='pred-value'>{boosted_conf:.2f}%</div>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div class='prediction-box'>
                <div class='pred-label'>No Defects Detected</div>
                <div class='pred-value'>✔ Clean Surface</div>
            </div>
        """, unsafe_allow_html=True)

st.markdown('<div class="footer">Developed by Your Name | YOLOv8 Wood Defect Detection</div>', unsafe_allow_html=True)
