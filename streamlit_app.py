# streamlit_app.py
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import streamlit as st
import json
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from config import RESULTS_JSON, OPTIMIZERS
from inference import load_class_map, load_model, predict_image

#  Page configuration (must be FIRST Streamlit command)
st.set_page_config(layout="wide", page_title="ANN vs CNN comparison", page_icon="📊")

# Custom CSS for styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');

    * {
        font-family: 'Poppins', sans-serif;
    }
    .main-header {
        font-size: 3rem !important;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        margin-bottom: 2rem;
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        animation: fadeIn 1s ease-in;
    }
    .sub-header {
        font-size: 1.8rem !important;
        color: #2c3e50;
        border-bottom: 3px solid #3498db;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
        margin-bottom: 1.5rem;
        animation: slideIn 0.5s ease-out;
    }
    .stDataFrame {
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        animation: scaleIn 0.5s ease-out;
    }
    .stButton>button {
        background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    .info-box {
        background: linear-gradient(135deg, #e0f7fa 0%, #b2ebf2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #00bcd4;
        margin: 1rem 0;
        animation: fadeIn 1s ease-in;
    }
    .success-box {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #4caf50;
        margin: 1rem 0;
        animation: fadeIn 1s ease-in;
    }
    .warning-box {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #ff9800;
        margin: 1rem 0;
        animation: fadeIn 1s ease-in;
    }
    .error-box {
        background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #f44336;
        margin: 1rem 0;
        animation: fadeIn 1s ease-in;
    }
    .upload-box {
        background: linear-gradient(135deg, #f3e5f5 0%, #e1bee7 100%);
        padding: 2rem;
        border-radius: 10px;
        border: 2px dashed #9c27b0;
        text-align: center;
        margin: 2rem 0;
        animation: pulse 2s infinite;
    }
    @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
    @keyframes slideIn { from { transform: translateX(-20px); opacity: 0; } to { transform: translateX(0); opacity: 1; } }
    @keyframes scaleIn { from { transform: scale(0.9); opacity: 0; } to { transform: scale(1); opacity: 1; } }
    @keyframes pulse { 0% { transform: scale(1); } 50% { transform: scale(1.01); } 100% { transform: scale(1); } }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 0.5rem;
        animation: fadeIn 1s ease-in;
    }
    .metric-value { font-size: 1.8rem; font-weight: bold; color: #1f77b4; }
    .metric-label { font-size: 1rem; color: #7f8c8d; }
</style>
""", unsafe_allow_html=True)

# =======================
# HEADER
# =======================
st.markdown('<h1 class="main-header">📊 ANN vs CNN — Optimizer Comparison</h1>', unsafe_allow_html=True)
st.markdown("Compare ANN vs CNN across optimizers and upload an image to predict.")

# =======================
# CHECK RESULTS
# =======================
if not os.path.exists(RESULTS_JSON):
    st.markdown('<div class="warning-box">No results found. Run training first: python train_all_optimizers.py</div>', unsafe_allow_html=True)
    st.stop()

# Load results
with open(RESULTS_JSON, "r") as f:
    results = json.load(f)

# =======================
# SUMMARY TABLE
# =======================
rows = []
for arch, optdict in results.items():
    for opt, info in optdict.items():
        rows.append({
            "Architecture": arch,
            "Optimizer": opt,
            "Best Val Acc": info.get("best_val_acc"),
            "Test Acc": info.get("test_acc")
        })
df = pd.DataFrame(rows)

st.markdown('<h2 class="sub-header">📋 Summary Table (Architecture × Optimizer)</h2>', unsafe_allow_html=True)
styled_df = df.style \
    .format({"Best Val Acc": "{:.2%}", "Test Acc": "{:.2%}"}) \
    .background_gradient(subset=["Best Val Acc", "Test Acc"], cmap="Blues") \
    .set_properties(**{'text-align': 'center'}) \
    .set_table_styles([
        {'selector': 'th', 'props': [('background-color', '#1f77b4'), ('color', 'white'),
                                     ('font-weight', 'bold'), ('text-align', 'center')]},
        {'selector': 'tr:nth-of-type(even)', 'props': [('background-color', '#f5f5f5')]},
        {'selector': 'tr:hover', 'props': [('background-color', '#e6f7ff')]}
    ])
st.dataframe(styled_df, use_container_width=True)

# =======================
# VALIDATION CURVES
# =======================
st.markdown('<h2 class="sub-header">📈 Validation Accuracy Curves (ANN vs CNN) per Optimizer</h2>', unsafe_allow_html=True)

for opt in OPTIMIZERS.keys():
    plt.figure(figsize=(8, 4))
    plotted = False
    colors = ['#1f77b4', '#ff7f0e']
    for i, arch in enumerate(results.keys()):
        hist_path = results[arch].get(opt, {}).get("history_path")
        if hist_path and os.path.exists(hist_path):
            with open(hist_path, "r") as f:
                hist = json.load(f)
            plt.plot(hist.get("val_acc", []), label=f"{arch}", color=colors[i], linewidth=2.5)
            plotted = True
    if plotted:
        plt.title(f"{opt} — Validation Accuracy", fontsize=14, fontweight='bold')
        plt.xlabel("Epoch")
        plt.ylabel("Val Accuracy")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(plt.gcf())
    plt.clf()

# =======================
# MODEL DETAILS
# =======================
st.markdown('<h2 class="sub-header">🔍 Model Details & Prediction</h2>', unsafe_allow_html=True)
st.markdown('<div class="info-box">Select a model architecture and optimizer to view details and make predictions</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
archs = list(results.keys())
selected_arch = col1.selectbox("Architecture", archs, key="arch_select")
selected_opt = col2.selectbox("Optimizer", list(OPTIMIZERS.keys()), key="opt_select")

info = results.get(selected_arch, {}).get(selected_opt, {})
if info:
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="metric-card"><div class="metric-label">Best Validation Accuracy</div><div class="metric-value">{info.get("best_val_acc", 0) * 100:.2f}%</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-label">Test Accuracy</div><div class="metric-value">{info.get("test_acc", 0) * 100:.2f}%</div></div>', unsafe_allow_html=True)
    # c3.markdown(f'<div class="metric-card"><div class="metric-label">Parameters</div><div class="metric-value">{info.get("param_count", "N/A")}</div></div>', unsafe_allow_html=True)

# Training history
hist_path = info.get("history_path")
if hist_path and os.path.exists(hist_path):
    with open(hist_path, "r") as f:
        hist = json.load(f)
    st.markdown('<h3 class="sub-header">Training History</h3>', unsafe_allow_html=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist.get("train_loss", []), label="Train Loss", color='#1f77b4', linewidth=2)
    ax[0].plot(hist.get("val_loss", []), label="Validation Loss", color='#ff7f0e', linewidth=2)
    ax[0].set_title("Loss Curve"); ax[0].legend(); ax[0].grid(True, alpha=0.3)
    ax[1].plot(hist.get("train_acc", []), label="Train Accuracy", color='#1f77b4', linewidth=2)
    ax[1].plot(hist.get("val_acc", []), label="Validation Accuracy", color='#ff7f0e', linewidth=2)
    ax[1].set_title("Accuracy Curve"); ax[1].legend(); ax[1].grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
else:
    st.markdown('<div class="info-box">No training history available for this selection</div>', unsafe_allow_html=True)

# =======================
# IMAGE PREDICTION
# =======================
st.markdown("---")
st.markdown('<h2 class="sub-header">🖼️ Image Prediction</h2>', unsafe_allow_html=True)
st.markdown('<div class="upload-box">Upload an image to predict using the selected model</div>', unsafe_allow_html=True)

uploaded = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
if uploaded:
    img = Image.open(uploaded).convert("RGB")
    c1, c2 = st.columns(2)
    with c1:
        st.image(img, caption="Uploaded Image", use_column_width=True)
    with c2:
        try:
            with st.spinner("Predicting..."):
                idx_to_class = load_class_map()
                model = load_model(selected_arch, selected_opt)
                pred_idx, probs = predict_image(model, img)
                label = idx_to_class.get(str(pred_idx), str(pred_idx))
            st.markdown(f'<div class="success-box"><h3>Prediction Result: {label}</h3></div>', unsafe_allow_html=True)
            classes = [idx_to_class.get(str(i), str(i)) for i in range(len(probs))]
            prob_df = pd.DataFrame({"Class": classes, "Probability": probs}).sort_values("Probability", ascending=False)
            st.markdown("**Top Predictions:**")
            for _, row in prob_df.head().iterrows():
                st.progress(float(row["Probability"]), text=f"{row['Class']}: {row['Probability']:.2%}")
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            bars = ax2.barh(classes, probs, color=plt.cm.Blues(range(len(probs))[::-1]))
            ax2.set_xlim(0, 1); ax2.set_xlabel("Probability"); ax2.set_title("Class Probability Distribution"); ax2.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig2)
        except Exception as e:
            st.markdown("""
            <style>
                @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');

                * {
                    font-family: 'Inter', sans-serif;
                }
                body {
                    background-color: #ffffff !important;
                }
                .main-header {
                    font-size: 2.8rem !important;
                    color: #ff5200;
                    text-align: center;
                    padding: 1rem;
                    margin-bottom: 2rem;
                    background: #ffffff;
                    border-radius: 12px;
                    border: 2px solid #f1f1f1;
                    box-shadow: 0 6px 12px rgba(0,0,0,0.05);
                    animation: fadeIn 1s ease-in-out;
                }
                .sub-header {
                    font-size: 1.6rem !important;
                    color: #222;
                    border-left: 5px solid #ff5200;
                    padding-left: 0.6rem;
                    margin-top: 2rem;
                    margin-bottom: 1rem;
                    animation: slideIn 0.6s ease-out;
                }
                .stDataFrame {
                    border-radius: 12px;
                    border: 1px solid #eee;
                    box-shadow: 0 4px 10px rgba(0,0,0,0.05);
                    animation: scaleIn 0.6s ease-out;
                }
                .stButton>button {
                    background: #ff5200;
                    color: white;
                    border: none;
                    border-radius: 8px;
                    padding: 0.6rem 1.2rem;
                    font-weight: 600;
                    transition: all 0.3s ease;
                }
                .stButton>button:hover {
                    background: #e64a00;
                    transform: translateY(-2px);
                    box-shadow: 0 6px 12px rgba(0,0,0,0.2);
                }
                .info-box, .success-box, .warning-box, .error-box {
                    padding: 1.2rem;
                    border-radius: 10px;
                    margin: 1rem 0;
                    border-left: 5px solid;
                    animation: fadeIn 1s ease-in;
                }
                .info-box { background: #f9f9f9; border-left-color: #007bff; }
                .success-box { background: #f1f8f4; border-left-color: #28a745; }
                .warning-box { background: #fff9f0; border-left-color: #ff9800; }
                .error-box { background: #fff0f0; border-left-color: #e74c3c; }
                .upload-box {
                    background: #fafafa;
                    padding: 2rem;
                    border-radius: 12px;
                    border: 2px dashed #ff5200;
                    text-align: center;
                    margin: 2rem 0;
                    animation: pulse 2s infinite;
                }
                .metric-card {
                    background: #ffffff;
                    border: 1px solid #eee;
                    padding: 1rem;
                    border-radius: 12px;
                    text-align: center;
                    box-shadow: 0 3px 8px rgba(0,0,0,0.05);
                    margin: 0.5rem;
                    animation: fadeIn 0.8s ease-in-out;
                }
                .metric-value { font-size: 1.6rem; font-weight: 700; color: #ff5200; }
                .metric-label { font-size: 1rem; color: #555; }

                /* Animations */
                @keyframes fadeIn { from { opacity:0; } to { opacity:1; } }
                @keyframes slideIn { from { transform:translateX(-20px); opacity:0; } to { transform:translateX(0); opacity:1; } }
                @keyframes scaleIn { from { transform:scale(0.95); opacity:0; } to { transform:scale(1); opacity:1; } }
                @keyframes pulse { 0% { transform:scale(1); } 50% { transform:scale(1.02); } 100% { transform:scale(1); } }
            </style>
            """, unsafe_allow_html=True)
