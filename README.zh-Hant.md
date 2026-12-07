[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

---

# cpp-transformer

以 C++20 從零實作的 decoder-only Transformer。規模小到可以一次讀完，數值結果與 PyTorch 逐層比對。

這個專案要把 GPT 類模型的機制攤開：帶 stride 的張量、因果 mask 的注意力、LayerNorm、GELU、貪心解碼、KV Cache，以及一個小型反向模式自動微分與訓練迴圈。底層沒有深度學習框架。

## 目前狀態

| 模組 | 狀態 |
|------|------|
| 張量、視圖、基礎算子 | 已實作，與 PyTorch 固定資料比對 |
| Tiny GPT 前向 | 已實作，逐層比對 |
| KV Cache 與增量解碼 | 已實作，檢查與整段前向結果等價 |
| 貪心生成 | 已實作 |
| 字元級 Tokenizer | 已實作 |
| 自動微分 | 已實作，全模型梯度與 PyTorch 比對 |
| 訓練迴圈 | 已實作單序列訓練；無排程器、資料載入器或驗證集 |
| SIMD、BLAS、CUDA | 尚未實作 |
| 量化 | 尚未實作 |

倉庫中的 `data/tiny.ctf` 權重是隨機初始化。生成結果因此是任意文字，只說明推理流程可以運作，不代表語言品質。下方的訓練範例會在 32 token 語料上過擬合，可在地端重現。

## 已實作內容

- **張量**：shape、stride、儲存位移、共享所有權，以及 `reshape`、`transpose`、`slice` 產生的視圖。`broadcast_to` 與二元 `add` 支援右對齊廣播；廣播結果是連續副本，不是零 stride 視圖。
- **算子**：矩陣乘（2D 與同 batch 3D，支援非連續輸入）、加法、精確 GELU（erf 形式）、softmax、LayerNorm、Linear、平均交叉熵。
- **模型**：2 層 decoder-only Transformer，pre-LN 結構，可學習位置編碼，2 個注意力頭，GELU 前饋網路，輸出頭不共享詞嵌入權重。
- **推理**：整段前向、KV Cache 增量解碼、貪心生成。
- **自動微分**：在每次前向時重建的計算圖上做反向模式求導，重複 `backward` 可累積梯度，Adam 優化器含偏差修正。
- **訓練**：`TrainableGPT` 將全部權重暴露為自動微分葉節點，`lm_loss` 在 token 序列上做下一 token 預測。
- **序列化**：CTF1 權重格式與字元級詞表。
- **命令列**：模型資訊、生成、訓練、微基準。
- **測試**：49 個測試，包含算子、模型中間激活、訓練損失與全部 30 個參數梯度的 PyTorch 參考對比，以及隨機 shape/佈局檢查和極值契約檢查。

預設規模刻意壓小：詞表 64、上下文 32、2 層、2 頭、嵌入維度 32、每頭 16 維。全模型共 30,656 個參數。

## 快速開始

需求：CMake 3.20 以上，支援 C++20 的編譯器。Ninja 可選。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

在 Windows 使用 MSYS2 UCRT64 時，若編譯器不在 `PATH` 中，需要明確指定：

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER=C:/path/to/msys64/ucrt64/bin/g++.exe
cmake --build build
.\build\ct_tests.exe
```

### 查看模型資訊

```bash
./build/ct_cli info data/tiny.ctf
```

### 生成

```bash
./build/ct_cli generate data/tiny.ctf data/vocab.txt "Hello" 8
```

隨機權重下的一次實際輸出：

```
tokens: 33 4 11 11 14 11 20 58 7 40 14 33 4
text: Hellolu6hOoHe
```

### 訓練

訓練命令每一步都會重建計算圖，計算平均交叉熵，再用 Adam 更新參數。輸入檔先以字元級 tokenizer 編碼，再截斷到模型上下文長度；這是單序列演示迴圈，不是通用訓練管線。

```bash
./build/ct_cli train data/tiny.ctf data/vocab.txt examples/train.txt 300 0.01 build/trained.ctf
```

在 tiny 模型上的一次實際結果：

```
step 30 loss 0.02077
trained 300 steps on 32 tokens; loss 4.11306 -> 0.00051
saved build/trained.ctf
```

用 `build/trained.ctf` 生成會延續它記住的語料：`hello world. hello world. hello h`。檢查點寫出的仍是 CTF1 格式，`info` 與 `generate` 可以直接讀取。

### 基準

```bash
./build/ct_cli bench data/tiny.ctf 20
```

基準輸出 256×256×256 矩陣乘速率與 32 token 前向速率。在 AMD Ryzen 9 9955HX3D、GCC 16.1.0、`-O3` 下的一次測量為 2.6 GFLOP/s，tiny 模型約 6.6 萬 tokens/s。這是樸素純量實作的數字，不是調校過的 kernel；完整環境與測量方式見 `docs/numerics.md`。

## 數值驗證

PyTorch 參考實作位於 `tools/export_reference.py`，與 C++ 實作彼此獨立。它生成：

- `data/tiny.ctf`：固定隨機種子的權重。
- `data/golden/tiny.ctf`：embedding、第一層 QKV、注意力輸出、兩層 block 輸出、最終 norm、整段 logits、逐 token KV Cache logits。
- `data/golden/ops.ctf`：matmul、softmax、LayerNorm、GELU、Linear、交叉熵的固定資料。
- `data/golden/train.ctf`：訓練損失與全部參數梯度，由獨立的 PyTorch 前向/反向生成。

這些資料已提交到倉庫，執行 C++ 測試不需要安裝 PyTorch。重新生成：

```bash
python -m pip install torch
python tools/export_reference.py
```

參考實作內部也會比較整段前向與逐 token KV Cache 解碼，兩者最大差小於 `1e-7`。訓練固定資料的損失為 `4.181695`，C++ 的損失與全部 30 個參數梯度都在 `docs/numerics.md` 所列容差內。LayerNorm 的非均勻縮放另外以中心差分在 C++ 測試中檢查。

## 目錄結構

```
include/ct/        公共標頭檔
src/               張量、算子、自動微分、訓練、檔案格式、Tokenizer、模型
tests/             測試框架與數值對比
tools/             命令列與 PyTorch 參考匯出
data/              詞表、權重、參考張量
examples/          CLI 演示使用的微型訓練語料
docs/              架構、數值驗證、檔案格式、閱讀路徑
```

## 已知限制

- 僅 CPU、純量迴圈，模型路徑沒有多執行緒。
- 訓練是命令列裡的單序列迴圈，沒有資料載入器、學習率排程、梯度裁剪、驗證集或斷點續訓。專案不聲稱自己是訓練框架。
- 只有字元級 Tokenizer，沒有 BPE 或 SentencePiece。
- 只有一種結構。LayerNorm 位置、位置編碼與激活函數固定，文件見 `docs/architecture.md`。
- 基準是冒煙測試，不是系統性的 CPU 效能研究。
- 廣播會實際展開資料；沒有零 stride 的擴展視圖，自動微分圖也不做廣播。

## 授權

MIT，見 [LICENSE](LICENSE)。
