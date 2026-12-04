# 組員上手指南(cv-parking-occupancy-map)

## 這個專案在做什麼
把停車場監視器畫面裡的每個車格,判斷「有車/空位」,投影到 2D 平面地圖,並在網頁儀表板即時顯示。
用 PKLot 公開資料集(有每格的真實標註)評估,比較 YOLO11 和 SAM 3 兩種偵測模型。

- 程式碼:https://github.com/jiajiehsu/cv-parking-occupancy-map
- 主要結果:`RESULTS.md`;簡報:`report/CV_parking_map_results.pptx`;示範影片:`report/dashboard_demo.mp4`

## 你會拿到的東西
1. **GitHub 程式碼**(clone 或按 Code → Download ZIP)
2. **team_pack.zip**(資料包,約 0.3 GB),解壓後把裡面的 `data/`、`outputs/` 放進程式碼資料夾:
   - `data/pklot/PUCPR_<日期>/`:3 天的監視器圖片、`frames.txt`、每格真實標註 `gt.json`
     (10/29 晴天=調參數用;10/11 雨天、11/08 陰天=驗證用,不可拿來調參數)
   - `data/videos/p5587732.mp4`:空拍示範影片
   - `outputs/`:已跑好的結果,可以不用 GPU 直接看儀表板

## 安裝(Windows / Mac 都可以)
```
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac: source .venv/bin/activate
pip install torch torchvision            # 有 NVIDIA 顯卡請依 pytorch.org 選 CUDA 版本
pip install -r requirements.txt
```

## 三個最常用的指令(都在程式碼資料夾執行)
1. **看儀表板(不需要 GPU)**:
   `python web/app.py configs/pklot_pucpr.json --port 8001 --replay` → 瀏覽器開 http://127.0.0.1:8001
2. **重跑整個流程並算準確率**(需要 GPU,YOLO11x 切塊約 1 張/秒;會覆蓋 `outputs/` 裡的重播結果):
   `python src/pipeline.py configs/pklot_pucpr.json` → 結果在 `outputs/pklot_pucpr/summary.json`
3. **跑驗證日比較**:`python experiments/heldout_pucpr.py`

## 重要觀念(報告會被問)
- **切塊(tiling)**:畫面切成 4 塊重疊小圖 + 整張,各偵測一次再合併。遠處小車才抓得到(SAM 3:89% → 99.8%)。
- **先在一天調參數,再到另外兩天原封不動驗證**,避免在測試資料上挑最好的結果。
- **著地範圍**:只用偵測框下半部判斷佔哪一格,避免斜角畫面中車頂蓋到後面車格。
- **範例框失敗**:SAM 3 的範例框只對畫它的那張圖有效,固定攝影機的影片裡車開走後會變成「空車格」範例。

## 分工建議
- 實驗:換攝影機驗證(PKLot UFPR04/05)、天氣/距離的失敗分析 → 整理成表格與圖
- 系統:儀表板新功能(停留時間、熱力圖)
- 報告:從 `RESULTS.md` 與簡報改寫,準備口頭報告

自己負責的部分請 commit 到 GitHub(或交給專案負責人),報告時要能說明自己做的內容。

## 資料授權
PKLot:CC BY 4.0(Almeida et al., 2015),報告引用時註明;Pexels 影片:Pexels 授權。
SAM 3 權重需各自到 Hugging Face 申請,不可互相傳。
