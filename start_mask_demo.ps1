$ErrorActionPreference = "Stop"
$Root = "F:\YOLO"
$Cache = Join-Path $Root ".cache"

$env:PIP_CACHE_DIR = Join-Path $Cache "pip"
$env:TEMP = Join-Path $Cache "tmp"
$env:TMP = Join-Path $Cache "tmp"
$env:YOLO_CONFIG_DIR = Join-Path $Cache "ultralytics"
$env:TORCH_HOME = Join-Path $Cache "torch"
$env:MPLCONFIGDIR = Join-Path $Cache "matplotlib"
$env:XDG_CACHE_HOME = Join-Path $Cache "xdg"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"

$PythonExe = Join-Path $Root ".venv\Scripts\python.exe"
$AppPath = Join-Path $Root "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit\app.py"

& $PythonExe -m streamlit run $AppPath --server.port 8501 --server.address 127.0.0.1 --server.headless false
