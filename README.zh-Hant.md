[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

---

# cpp-transformer

以 C++20 從零實作的 decoder-only Transformer。規模小到可以一次讀完，數值結果與 PyTorch 逐層比對。

這個專案要把 GPT 類模型的機制攤開：帶 stride 的張量、因果 mask 的注意力、LayerNorm、GELU、貪心解碼、KV Cache，以及一個小型反向模式自動微分與訓練迴圈。底層沒有深度學習框架。

![架構圖：命令列、測試與 PyTorch 匯出器共用同一個 C++ 函式庫，函式庫內分為張量、算子、模型與自動微分層；固定資料與基準輸出提供證據](docs/architecture.png)

*本倉庫模組邊界與資料流示意圖；不是介面 mock-up。*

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
| SIMD、BLAS、CUDA | 執行時派發的 AVX2/FMA 行核心（純量回退）；可選 CBLAS 後端處理可安全表達的 2D/3D 矩陣乘；CUDA 尚未實作 |
| 量化 | 尚未實作 |

倉庫中的 `data/tiny.ctf` 權重是隨機初始化。生成結果因此是任意文字，只說明推理流程可以運作，不代表語言品質。下方的訓練範例會在 32 token 語料上過擬合，可在地端重現。

## 已實作內容

- **張量**：shape、stride、儲存位移、共享所有權，以及 `reshape`、`transpose`、`slice` 產生的視圖。`broadcast_to` 與二元 `add` 支援右對齊廣播；廣播結果是連續副本，不是零 stride 視圖。
- **算子**：矩陣乘（2D 與同 batch 3D，支援非連續輸入，依輸出欄與 K 維分塊，可選對獨立輸出分塊啟用 OpenMP，執行時派發 AVX2/FMA 行核心並以純量路徑回退；連續且可安全表達的輸入可選走 CBLAS）、加法、精確 GELU（erf 形式）、softmax、LayerNorm、Linear、平均交叉熵。
- **模型**：2 層 decoder-only Transformer，pre-LN 結構，可學習位置編碼，2 個注意力頭，GELU 前饋網路，輸出頭不共享詞嵌入權重。
- **推理**：整段前向、KV Cache 增量解碼、貪心生成。
- **自動微分**：在每次前向時重建的計算圖上做反向模式求導，重複 `backward` 可累積梯度，Adam 優化器含偏差修正。
- **訓練**：`TrainableGPT` 將全部權重暴露為自動微分葉節點，`lm_loss` 在 token 序列上做下一 token 預測。
- **序列化**：CTF1 權重格式與字元級詞表。
- **命令列**：模型資訊、生成、訓練、單一尺寸與多尺寸微基準。
- **測試**：每次呼叫 56 個測試，包含算子、模型中間激活、訓練損失與全部 30 個參數梯度的 PyTorch 參考對比，以及隨機 shape/佈局檢查、分塊路徑的多塊與邊界形狀檢查、BLAS 路徑的資格/回退與數值對比和極值契約檢查。CTest 會以預設派發、強制純量，以及非法的 `CT_DISABLE_AVX2` 值各執行一次同一套測試；BLAS 建置也必須通過這三組測試。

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

`CT_ENABLE_OPENMP` 預設關閉。設定時加 `-DCT_ENABLE_OPENMP=ON` 可平行化互不重疊的矩陣乘輸出分塊；模型其餘路徑仍為單執行緒。

`CT_ENABLE_AVX2` 預設開啟。它建置獨立的 AVX2/FMA 編譯單元，並在執行時選擇；二進位其餘部分維持 baseline ISA，因此預設建置在沒有 AVX2 的機器上仍可執行，並回退到純量核心。`CT_ENABLE_AVX2=OFF` 會完全省略 AVX2 單元。若編譯器或目標平台不接受 `-mavx2 -mfma`（或 `/arch:AVX2`），CMake 會印出狀態訊息並建置純量版本。設定 `CT_DISABLE_AVX2=1` 可在 AVX2 機器上強制純量核心，用於 A/B 驗證；可接受的真值為 `1/true/yes/on`，假值為 `0/false/no/off`（不分大小寫），其他非空值會被忽略並警告。PowerShell 使用 `$env:CT_DISABLE_AVX2=1`。升級後既有 build 目錄會保留快取的選項值，請以 `-DCT_ENABLE_AVX2=ON` 重新設定，或使用新的 build 目錄。

`CT_ENABLE_BLAS` 預設關閉，因此預設建置不連結 BLAS。開啟時 CMake 必須找到 `cblas.h` 與 OpenBLAS/CBLAS 函式庫，找不到會在設定階段明確報錯。MSYS2 UCRT64 上可加 `-DCMAKE_PREFIX_PATH=C:/path/to/msys64/ucrt64`；對應套件是 `mingw-w64-ucrt-x86_64-openblas`。零位移、列主序連續且 stride 可安全表達的 2D/3D 輸入走 `cblas_sgemm`；非連續、帶位移、轉置或其他無法安全表達的輸入繼續走 AVX2/純量路徑。啟用後優先嘗試 BLAS；`CT_DISABLE_AVX2` 只影響回退路徑。OpenBLAS 使用 BSD-3-Clause 授權，透過匯入函式庫連結，執行檔在執行時需要 `libopenblas.dll`。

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
./build/ct_cli bench-shapes 50
```

基準輸出 256×256×256 矩陣乘速率與 32 token 前向速率；加 `--env` 還會輸出編譯器、C++ 標準、OpenMP 狀態、硬體執行緒數、BLAS 支援狀態與回退矩陣乘核心。在 AMD Ryzen 9 9955HX3D、GCC 16.1.0、Windows 11、`-O3`、OpenMP 關閉的條件下，兩個乾淨建置各做 3 次程序級執行（每次 3 次預熱後跑 50 次迭代）：

| 建置 | 各次執行中位數 | GFLOP/s | 中位數的中位數 |
|------|----------------|---------|----------------|
| 預設，BLAS 關閉（執行時 AVX2） | 0.893 / 0.822 / 0.793 ms | 37.55 / 40.83 / 42.31 | 0.822 ms / 40.83 |
| `CT_ENABLE_BLAS=ON`，OpenBLAS 0.3.33（單執行緒） | 0.190 / 0.195 / 0.157 ms | 176.88 / 172.07 / 213.45 | 0.190 ms / 176.88 |

六次執行的 checksum 都是 3258.091。BLAS 程序以 `OPENBLAS_NUM_THREADS=1` 與 `OMP_NUM_THREADS=1` 固定為單執行緒，與預設單執行緒路徑可比；先前一次 OpenBLAS 預設執行緒數的探索執行不列入表格。32 token 前向在兩個建置上都落在 6.6 萬–7.8 萬 tokens/s，僅作為上下文報告，不據此聲稱加速。上面的單一尺寸執行仍是冒煙測試，不是調校後的 kernel；原始執行、機器資訊與方法見 `docs/numerics.md`。

#### 多尺寸基準

`bench-shapes [iterations] [--env]` 是新增命令，`bench` 保持不變。它在不載入模型的情況下於一個程序內測量四組連續 2D 形狀，輸出 min/median、GFLOP/s、實際路徑、checksum，以及全輸出對獨立 double 精度參考的校驗。只有編譯期後端與佈局謂詞同時接受輸入時，該形狀才標記為 `blas`，否則印出 `fallback:avx2` 或 `fallback:scalar`；參考相對誤差超過 `1e-4` 時結束碼為 1。

同一機器與建置；每個建置 3 個程序，每次 3 次預熱 + 50 次迭代，BLAS 固定單執行緒。`min` 是每個形狀/建置 150 個樣本中的最小值；`median` 是三個程序各自中位數的中位數。

| 形狀 | 建置 | 路徑 | Min ms | Median ms | GFLOP/s | Checksum |
|------|------|------|--------|-----------|---------|----------|
| 64×64×64 | 預設 | `fallback:avx2` | 0.0102 | 0.0136 | 38.6 | 808.946289 |
| 64×64×64 | BLAS | `blas` | 0.0019 | 0.0040 | 131.1 | 808.946289 |
| 128×128×128 | 預設 | `fallback:avx2` | 0.1051 | 0.1300 | 32.3 | 1647.018188 |
| 128×128×128 | BLAS | `blas` | 0.0211 | 0.0355 | 118.1 | 1647.018188 |
| 256×256×256 | 預設 | `fallback:avx2` | 0.6704 | 0.9003 | 37.3 | 3261.286621 |
| 256×256×256 | BLAS | `blas` | 0.1193 | 0.1887 | 177.8 | 3261.286621 |
| 512×512×512 | 預設 | `fallback:avx2` | 5.4587 | 5.8304 | 46.0 | 6633.360840 |
| 512×512×512 | BLAS | `blas` | 1.0492 | 1.1325 | 237.0 | 6633.359375 |

![四組 float32 矩陣乘法基準：AVX2 回退與 OpenBLAS 對比](docs/bench-shapes.png)

*四組連續 float32 矩陣乘法的中位耗時（對數刻度）與吞吐。每根柱為上述機器上三次程序執行中位數的中位數；原始執行與方法見 `docs/numerics.md`。*

64/128/256 的 checksum 在兩個建置上完全一致。512×512×512 上相差 0.001465（相對 2.2e-7），原因是 AVX2 與 OpenBLAS 的浮點縮約順序不同；兩者全輸出相對獨立參考的最大誤差均不超過 1.33e-7。上面的 256 單一尺寸資料來自另一條命令，未被替換。這仍是單機四形狀冒煙測試，不是通用效能結論；不涵蓋 3D、非連續/偏移/轉置輸入、AVX-512、CUDA 或 MSVC。原始執行與方法見 `docs/numerics.md`。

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

- 僅 CPU；矩陣乘做快取分塊，提供執行時派發的 AVX2/FMA 核心（純量回退），並可選用 OpenBLAS/CBLAS 處理可安全表達的連續 2D/3D 輸入。`CT_DISABLE_AVX2=1` 強制純量回退；`CT_ENABLE_AVX2=OFF` 省略 AVX2 程式碼；`CT_ENABLE_BLAS=OFF` 為預設值並移除 BLAS 依賴。沒有 AVX-512 或 CUDA 路徑；非連續、帶位移與轉置輸入始終走回退路徑。
- 訓練是命令列裡的單序列迴圈，沒有資料載入器、學習率排程、梯度裁剪、驗證集或斷點續訓。專案不聲稱自己是訓練框架。
- 只有字元級 Tokenizer，沒有 BPE 或 SentencePiece。
- 只有一種結構。LayerNorm 位置、位置編碼與激活函數固定，文件見 `docs/architecture.md`。
- 基準是單一尺寸與四組連續方形 2D 形狀的冒煙測試，不是系統性的 CPU 效能研究，也不是調校後的 kernel。
- 廣播會實際展開資料；沒有零 stride 的擴展視圖，自動微分圖也不做廣播。

## 參與貢獻

見 [CONTRIBUTING.md](CONTRIBUTING.md)。問題回報請附命令、建置設定與完整輸出；數值變更需要獨立參考實作和明確容差。

## 授權

MIT，見 [LICENSE](LICENSE)。可選依賴 OpenBLAS 使用其自身的 BSD-3-Clause 授權；僅在接受該授權時啟用。
