# taiwanese-tts-vc-lab

**English summary.** How to make a voice that only exists in Japanese recordings speak natural, *Taiwanese-accent*
Mandarin, fully local. Cloning straight from Japanese audio gives Japanese-accented Mandarin, so we split the job:
a Mandarin TTS decides pronunciation and rhythm, then Seed-VC v1 changes only the timbre. We compare Breeze TTS 2,
BlueMagpie-TTS and Fish Audio Drama 3 as stage 1 with automatic metrics (CAM++ timbre, SQUIM PESQ/MOS, Whisper CER)
and a small **tone-based accent probe** that tells Taiwanese from mainland readings (危 wéi/wēi, 期 qí/qī, 垃 lè/lā).
Best result: Drama 3 imitating a Taiwanese-accent clip → Seed-VC: timbre 0.82 (real recordings: 0.83), 0% CER,
64% Taiwanese tone readings, confirmed by listening. Breeze TTS 2 keeps mainland tones even with a Taiwanese reference.
Seed-VC runs on CPU (~7.5 s per sentence) so a local LLM can keep the GPU. Full write-up (Traditional Chinese):
[REPORT.md](REPORT.md). No audio is included.

---

## 這是什麼

一組腳本和一份實驗報告。目標是讓**只有日文錄音的聲音**，在本機講出**自然的台灣腔華語**。

做法分兩段：

1. **台灣腔 TTS** 決定怎麼唸：讀音和節奏。
2. **Seed-VC** 只換音色：變成目標的聲音。

詳細的數據、失敗的嘗試和結論都在 **[REPORT.md](REPORT.md)**。

| 推薦流程 | 音色（真實錄音 0.83） | PESQ | 預測 MOS | 字錯率 | 台灣讀音 |
|---|---|---|---|---|---|
| Drama 3（台灣腔參考）→ Seed-VC | 0.82 | 3.33 | 4.26 | 0% | 64% |
| BlueMagpie-TTS → Seed-VC（挑 3） | 0.80 | 3.17 | 4.30 | 4.2% | 62% |
| 對照：直接用日文錄音做聲音複製 | 0.70 | 2.90 | 2.47 | 高 | 日本腔 |

## 檔案

| 檔案 | 用途 |
|---|---|
| `src/common.py` | 路徑設定（全部可用環境變數覆寫）與 CAM++ 音色嵌入 |
| `src/make_dataset.py` | 把一段長錄音依停頓切成 2–15 秒的片段 |
| `src/make_target_clean.py` | 挑最乾淨的片段，拼成 Seed-VC 的目標參考 |
| `src/tts_vc.py` | BlueMagpie-TTS（或 Breeze TTS 2）→ Seed-VC，可每句挑 N 個中最好的 |
| `src/clone_vc.py` | ComfyUI 上的 Drama 3 → Seed-VC（推薦流程） |
| `src/vc_server.py` | 常駐的 Seed-VC 本機服務（預設跑 CPU） |
| `src/eval_quality.py` | 音色、PESQ、預測 MOS |
| `src/eval_cer.py` | Whisper 字錯率 |
| `src/accent_probe.py` | 台灣／大陸聲調探針 |
| `src/select_sim.py` | 挑選規則的離線模擬 |
| `data/lines_final.json` | 6 句測試句 |
| `data/lines_accent.json` | 口音探針的 7 個詞 |

## 準備

需要 Python 3.10+、ffmpeg，以及以下專案（各自依官方說明安裝在你的虛擬環境）：

- [Seed-VC](https://github.com/Plachtaa/seed-vc)：clone 到 `third_party/seed-vc`，或用 `SEED_VC_DIR` 指定位置。
- [BlueMagpie-TTS](https://github.com/OpenFormosa/BlueMagpie-TTS)：`tts_vc.py` 的預設第一段。
- （選用）Breeze TTS 2 的推論程式：用 `BREEZE_DIR` 指定位置。
- （選用）ComfyUI 加上 [DramaCloneTTS 節點與剪枝版 Drama 3](https://github.com/zx90316/drama3-zhen-expert-pruning)：給 `clone_vc.py` 用。
- 評測另外需要：`torchaudio`（含 SQUIM）、`librosa`、`faster-whisper`、`opencc`。

```powershell
$env:SPEAKER_DIR = "work\speaker"; $env:VC_TARGET = "work\tgt_clean25.wav"
cd src
python make_dataset.py your_voice.wav        # 切出目標聲音片段
python make_target_clean.py                  # 拼出最乾淨的 25 秒目標參考
python tts_vc.py "外面在下雨，出門記得帶傘。" out.wav
```

推薦流程（Drama 3 → Seed-VC）：

```powershell
python vc_server.py                          # 另開一個視窗；第一次載入約 20 秒
python clone_vc.py ..\data\lines_final.json out --server http://<comfyui>:8188 --ref ref_tw.wav --ref-text "參考音檔的逐字稿"
```

`ref_tw.wav` 建議用 `tts_vc.py` 產生的一句輸出：它本身就是台灣腔，也已經是目標音色。

評測：

```powershell
$env:NMR = "clean_other_speaker1.wav;clean_other_speaker2.wav"
python eval_quality.py "推薦=out\*.wav" "舊版=old\*.wav"
python eval_cer.py ..\data\lines_final.json "out\*.wav"
python accent_probe.py acc                   # acc\<系統名稱>\w1_*.wav ...
```

## 授權與使用須知

- 程式碼以 **GPL-3.0** 釋出，因為會直接 import Seed-VC（GPL-3.0）的模組。
- 各模型有自己的授權：
  - BlueMagpie-TTS：Apache-2.0。
  - Breeze TTS 2：非商用。
  - Fish Audio Drama 3：Fish Audio Community License，不可對外提供 TTS／聲音複製服務。
- **只複製你有權使用的聲音。**複製可辨識的真人聲音，需要取得本人同意。本 repo 不附任何音檔或資料集。
