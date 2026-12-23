# RA-LoRA Real-Time Object Detection Dashboard

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first model load downloads the selected YOLOv8 weights. CPU and RAM are measured with `psutil`; NVIDIA GPU utilization is measured with NVML when a compatible driver is available. Missing GPU support is shown as `N/A`, never as fabricated telemetry. The PEFT comparison cards use clearly labeled reference values because this prototype does not train adapters in-browser.

