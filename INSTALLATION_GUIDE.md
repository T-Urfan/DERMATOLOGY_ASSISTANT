# Installation and Setup Guide
**Dermatology Assistant: Skin Lesion Classification and Risk Assessment System**  
**AI2002: Artificial Intelligence — Fall 2026 | FAST-NUCES Islamabad**  
**Authors:** Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

---

## 1. System Requirements

### Hardware Requirements:
- **Processor:** Intel Core i3 or higher / AMD Ryzen 3 or higher (ARM64 Apple Silicon supported).
- **RAM:** Minimum 4 GB (8 GB recommended).
- **Storage:** Minimum 1 GB free space for code, model checkpoint, and dependencies.
- **GPU (Optional):** NVIDIA GPU with CUDA 11.8+ / 12.1+ for accelerated training. For inference, a standard CPU executes forward passes in under 30 milliseconds.

### Software Prerequisites:
- **Operating System:** Windows 10/11, Ubuntu 20.04+, or macOS 12+.
- **Python:** Python 3.10 – 3.14 (64-bit; Python 3.12 recommended for Streamlit Community Cloud).
- **Git:** Installed and configured in PATH.

---

## 2. Step-by-Step Installation

### Step 1: Clone or Extract Repository
Open PowerShell (Windows) or Terminal (Linux/macOS):
```bash
git clone https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT.git
cd DERMATOLOGY_ASSISTANT
```

### Step 2: Create a Dedicated Virtual Environment
Using a clean virtual environment prevents package conflicts:
```bash
# Windows (PowerShell):
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS (bash/zsh):
python3 -m venv .venv
source .venv/bin/activate
```

*Note for Windows Users:* If you encounter a script execution policy restriction, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 3: Upgrade pip and Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Verify Installation
Verify that PyTorch, Streamlit, and Pillow import cleanly:
```bash
python -c "import torch, streamlit, PIL, plotly; print('Installation Successful! PyTorch Version:', torch.__version__)"
```

---

## 3. Launching the Web Application

Launch the Streamlit web server:
```bash
streamlit run app.py
```

The terminal will display:
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```
Open `http://localhost:8501` in your browser.

---

## 4. Running the Test Suite

To verify that the installation and model inference pipeline are operating with 100% integrity:
```bash
# Run complete 23-case automated QA verification:
python scripts/run_qa_tests.py

# Or execute all 77 automated pytest unit & edge-case tests:
python -m pytest tests/ -v
```

---

## 5. Troubleshooting Common Issues

### Issue 1: `ModuleNotFoundError: No module named 'src'`
**Cause:** The script was executed from a subfolder without project root in `PYTHONPATH`.  
**Resolution:** Run scripts from the repository root:
```bash
python scripts/evaluate_model.py
```

### Issue 2: `FileNotFoundError: models/best_model.pth`
**Cause:** Model checkpoint was not cloned or downloaded.  
**Resolution:** Verify that `models/best_model.pth` (9.98 MB) exists. If missing, pull the latest repository commit or retrain using `python scripts/train_model.py`.

### Issue 3: Port 8501 is Already in Use
**Cause:** Another background instance of Streamlit is running.  
**Resolution:** Specify an alternate port:
```bash
streamlit run app.py --server.port 8502
```
