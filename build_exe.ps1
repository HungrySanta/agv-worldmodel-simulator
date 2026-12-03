# 시뮬레이터 화면(viewer_warehouse.py)을 Windows 실행 파일로 묶는다.
# 사용: powershell -ExecutionPolicy Bypass -File build_exe.ps1
# 결과: dist\AGV_WorldModel_Simulator.exe (model\agv2·4·6의 가중치 .npz와 설정을 함께 넣고, PyTorch는 넣지 않는다)
# 필요: pip install pyinstaller
# 새로 학습한 모델로 바꾸려면 export_weights.py로 .npz를 만든 뒤 model\agvN\ 에 config.json, agent_seed0.npz로 넣는다.
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
python -m PyInstaller --noconfirm --clean --onefile --windowed `
  --name AGV_WorldModel_Simulator `
  --add-data "model;model" `
  --exclude-module torch --exclude-module matplotlib --exclude-module scipy --exclude-module pandas `
  --exclude-module tkinter --exclude-module IPython `
  viewer_warehouse.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller 실패" }
Get-Item dist\AGV_WorldModel_Simulator.exe | Select-Object Name, @{n="MB";e={[math]::Round($_.Length/1MB,1)}}
