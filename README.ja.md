[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

---

# cpp-transformer

C++20 でスクラッチから実装した decoder-only Transformer です。一息で読み切れる規模に保ち、数値は PyTorch と層ごとに比較しています。

目的は GPT 系モデルの仕組みを隠さずに示すことです。ストライド付きテンソル、因果マスク付き attention、LayerNorm、GELU、greedy decoding、KV cache、そして小規模な逆方向自動微分と学習ループを、深層学習フレームワークなしで実装しています。

![アーキテクチャ図：CLI、テスト、PyTorch エクスポーターが単一の C++ ライブラリを共有し、ライブラリはテンソル、演算、モデル、自動微分の層で構成される。固定データとベンチマーク実行が根拠となる](docs/architecture.png)

*本リポジトリのモジュール境界とデータフローの図であり、モックアップではない。*

## 現状

| 領域 | 状態 |
|------|------|
| テンソル、ビュー、基本演算 | 実装済み。PyTorch の固定データと比較 |
| Tiny GPT の forward | 実装済み。層ごとに比較 |
| KV cache と逐次 decoding | 実装済み。全系列 forward との等価性を確認 |
| greedy 生成 | 実装済み |
| 文字単位 tokenizer | 実装済み |
| 自動微分 | 実装済み。モデル全体の勾配を PyTorch と比較 |
| 学習ループ | 単一系列の学習を実装。scheduler、data loader、validation split はなし |
| SIMD、BLAS、CUDA | 実行時ディスパッチの AVX2/FMA 行カーネル（スカラーへフォールバック）。安全に表現できる 2D/3D 行列積には任意で CBLAS バックエンドを使用。CUDA は未実装 |
| 量子化 | 未実装 |

リポジトリ内の `data/tiny.ctf` はランダム初期化です。この重みでの生成結果は任意の文字列であり、推論経路が動くことの確認であって、言語品質を示すものではありません。以下の学習デモは 32 token のコーパスに過適合し、ローカルで再現できます。

## 実装済みの内容

- **テンソル**：shape、stride、storage offset、共有所有権、および `reshape`、`transpose`、`slice` が返すビュー。`broadcast_to` と二項 `add` は右寄せのブロードキャストに対応する。結果は連続コピーで、stride 0 のビューではない。
- **演算**：行列積（2D と同一 batch の 3D、非連続入力に対応。出力列と K 次元でキャッシュブロック化し、独立した出力タイルに限り OpenMP を任意で使用。実行時に選択する AVX2/FMA 行カーネルとスカラーへのフォールバック。連続で安全に表現できる入力は任意で CBLAS を使用）、加算、厳密な GELU（erf 形式）、softmax、LayerNorm、Linear、平均 cross entropy。
- **モデル**：2 層 decoder-only Transformer、pre-LN、学習可能な位置埋め込み、2 attention head、GELU feed-forward、出力 head は埋め込みと重みを共有しない。
- **推論**：全系列 forward、KV cache による逐次 decoding、greedy 生成。
- **自動微分**：forward のたびに再構築する計算グラフ上の逆方向微分。`backward` の繰り返しで勾配を累積でき、Adam はバイアス補正を行う。
- **学習**：`TrainableGPT` は全重みを自動微分の葉ノードとして公開し、`lm_loss` が token 列の次 token 予測を学習する。
- **シリアライズ**：CTF1 重み形式と文字単位語彙。
- **CLI**：モデル情報、生成、学習、単一サイズと複数 shape の簡易ベンチマーク。
- **テスト**：1 回の実行で 56 件。演算、モデル中間活性、学習損失、全 30 パラメータの勾配の PyTorch 比較に加え、ランダムな shape・レイアウトの検査、ブロック経路の複数ブロックと境界形状の検査、BLAS 経路の適用判定・フォールバック・数値比較、極値の契約検査を含む。CTest は既定のディスパッチ、強制スカラー、不正な `CT_DISABLE_AVX2` 値の 3 通りで同じスイートを実行する。BLAS ビルドでもこの 3 通りをすべて通す必要がある。

既定の構成は意図的に小さくしています。語彙 64、コンテキスト 32、2 層、2 head、埋め込み次元 32、head あたり 16 次元、パラメータ数 30,656 です。

## クイックスタート

必要環境：CMake 3.20 以上、C++20 対応コンパイラ。Ninja は任意です。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Windows の MSYS2 UCRT64 でコンパイラが `PATH` にない場合は明示します。

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER=C:/path/to/msys64/ucrt64/bin/g++.exe
cmake --build build
.\build\ct_tests.exe
```

`CT_ENABLE_OPENMP` は既定でオフです。`-DCT_ENABLE_OPENMP=ON` を付けると、互いに重ならない行列積の出力タイルを並列化します。モデルのその他の経路は単一スレッドのままです。

`CT_ENABLE_AVX2` は既定でオンです。AVX2/FMA 用の独立した翻訳単位をビルドし、実行時に選択します。バイナリの残りは baseline ISA のままなので、AVX2 がないマシンでも既定ビルドは動作し、スカラーカーネルへフォールバックします。`CT_ENABLE_AVX2=OFF` は AVX2 ユニットを完全に省略します。コンパイラまたはターゲットが `-mavx2 -mfma`（または `/arch:AVX2`）を受け付けない場合、CMake は状態メッセージを出してスカラーのみをビルドします。AVX2 マシンで A/B 検証するときは `CT_DISABLE_AVX2=1` でスカラーカーネルを強制できます。真値は `1/true/yes/on`、偽値は `0/false/no/off`（大文字小文字を区別しない）で、それ以外の空でない値は警告付きで無視されます。PowerShell では `$env:CT_DISABLE_AVX2=1` を使います。既存の build ディレクトリはキャッシュされたオプション値を保持するため、アップグレード後は `-DCT_ENABLE_AVX2=ON` で再設定するか、新しい build ディレクトリを使用してください。

`CT_ENABLE_BLAS` は既定でオフで、既定ビルドは BLAS をリンクしません。オンにすると CMake は `cblas.h` と OpenBLAS/CBLAS ライブラリを必須にし、見つからない場合は設定段階で明確にエラーを出します。MSYS2 UCRT64 では `-DCMAKE_PREFIX_PATH=C:/path/to/msys64/ucrt64` を指定します。対応パッケージは `mingw-w64-ucrt-x86_64-openblas` です。オフセット 0、行優先で連続、stride を安全に表現できる 2D/3D 入力は `cblas_sgemm` を使います。非連続、オフセット付き、転置、その他安全に表現できない入力は AVX2/スカラー経路のままです。有効時は BLAS を先に試し、`CT_DISABLE_AVX2` はフォールバック経路だけに影響します。OpenBLAS は BSD-3-Clause ライセンスで、インポートライブラリ経由でリンクし、実行時には `libopenblas.dll` が必要です。

### モデル情報

```bash
./build/ct_cli info data/tiny.ctf
```

### 生成

```bash
./build/ct_cli generate data/tiny.ctf data/vocab.txt "Hello" 8
```

ランダム重みでの実行例：

```
tokens: 33 4 11 11 14 11 20 58 7 40 14 33 4
text: Hellolu6hOoHe
```

### 学習

学習コマンドは各ステップで計算グラフを再構築し、平均 cross entropy を計算して Adam でパラメータを更新します。入力ファイルは文字単位 tokenizer で符号化し、モデルのコンテキスト長に切り詰めます。単一系列のデモループであり、汎用の学習パイプラインではありません。

```bash
./build/ct_cli train data/tiny.ctf data/vocab.txt examples/train.txt 300 0.01 build/trained.ctf
```

tiny モデルでの実測例：

```
step 30 loss 0.02077
trained 300 steps on 32 tokens; loss 4.11306 -> 0.00051
saved build/trained.ctf
```

`build/trained.ctf` からの生成は、記憶したコーパスを続けます：`hello world. hello world. hello h`。checkpoint は CTF1 形式のままなので、`info` と `generate` がそのまま読み込めます。

### ベンチマーク

```bash
./build/ct_cli bench data/tiny.ctf 20
./build/ct_cli bench-shapes 50
```

256×256×256 の行列積と、32 token の forward 速度を出力します。`--env` を付けるとコンパイラ、C++ 標準、OpenMP の状態、ハードウェアスレッド数、BLAS 対応状況、フォールバック行列積カーネルも表示します。AMD Ryzen 9 9955HX3D、GCC 16.1.0、Windows 11、`-O3`、OpenMP オフの条件で、2 つのクリーンビルドを各 3 プロセス実行し（各実行は 3 回のウォームアップ後に 50 反復）、次の結果を得ました。

| ビルド | 各実行の中央値 | GFLOP/s | 中央値の中央値 |
|--------|----------------|---------|----------------|
| 既定、BLAS オフ（実行時 AVX2） | 0.893 / 0.822 / 0.793 ms | 37.55 / 40.83 / 42.31 | 0.822 ms / 40.83 |
| `CT_ENABLE_BLAS=ON`、OpenBLAS 0.3.33（1 スレッド） | 0.190 / 0.195 / 0.157 ms | 176.88 / 172.07 / 213.45 | 0.190 ms / 176.88 |

6 回すべて checksum は 3258.091 でした。BLAS プロセスは `OPENBLAS_NUM_THREADS=1` と `OMP_NUM_THREADS=1` で 1 スレッドに固定し、既定のシングルスレッド経路と比較可能にしています。OpenBLAS 既定スレッド数で行った以前の探索実行は表から除外しています。32 token の forward は両ビルドとも 6.6 万–7.8 万 tokens/s に収まり、これは文脈情報であり高速化の主張には使いません。上の単一サイズ実行はスモークテストであり、調整済み kernel ではありません。生の実行結果、マシン情報、方法は `docs/numerics.md` にあります。

#### 複数 shape ベンチマーク

`bench-shapes [iterations] [--env]` は追加コマンドで、`bench` は変更していません。モデルを読み込まず、1 プロセスで 4 つの連続 2D 形状を測定し、min/median、GFLOP/s、実際の path、checksum、独立した double 精度参照に対する全出力チェックを出力します。コンパイル時のバックエンドとレイアウト判定の両方が入力を受理した場合だけ `blas` と表示し、それ以外は `fallback:avx2` または `fallback:scalar` です。参照の相対誤差が `1e-4` を超えると終了コード 1 になります。

同一マシンとビルド。各ビルド 3 プロセス、各 3 回のウォームアップ + 50 反復、BLAS は 1 スレッドに固定。`min` は shape/ビルドごとの 150 サンプルの最小値、`median` は 3 プロセスの中央値の中央値です。

| 形状 | ビルド | path | Min ms | Median ms | GFLOP/s | Checksum |
|------|--------|------|--------|-----------|---------|----------|
| 64×64×64 | 既定 | `fallback:avx2` | 0.0102 | 0.0136 | 38.6 | 808.946289 |
| 64×64×64 | BLAS | `blas` | 0.0019 | 0.0040 | 131.1 | 808.946289 |
| 128×128×128 | 既定 | `fallback:avx2` | 0.1051 | 0.1300 | 32.3 | 1647.018188 |
| 128×128×128 | BLAS | `blas` | 0.0211 | 0.0355 | 118.1 | 1647.018188 |
| 256×256×256 | 既定 | `fallback:avx2` | 0.6704 | 0.9003 | 37.3 | 3261.286621 |
| 256×256×256 | BLAS | `blas` | 0.1193 | 0.1887 | 177.8 | 3261.286621 |
| 512×512×512 | 既定 | `fallback:avx2` | 5.4587 | 5.8304 | 46.0 | 6633.360840 |
| 512×512×512 | BLAS | `blas` | 1.0492 | 1.1325 | 237.0 | 6633.359375 |

![4 形状の float32 行列積ベンチマーク：AVX2 フォールバックと OpenBLAS の比較](docs/bench-shapes.png)

*4 つの連続 float32 行列積における実行時間の中央値（対数軸）とスループット。各バーは上記マシンでの 3 プロセス分の中央値の中央値です。生の実行と方法は `docs/numerics.md` にあります。*

64/128/256 の checksum は両ビルドで一致。512×512×512 では 0.001465（相対 2.2e-7）異なります。AVX2 と OpenBLAS で浮動小数点の縮約順が違うためで、全出力の独立参照に対する最大相対誤差はどちらも 1.33e-7 以下です。上の 256 の単一サイズデータは別コマンドによるもので、置き換えではありません。これは 1 マシン・4 形状のスモークテストであり、一般的な性能の主張ではありません。3D、非連続/オフセット/転置入力、AVX-512、CUDA、MSVC は対象外です。生の実行と方法は `docs/numerics.md`。

## 数値検証

PyTorch の参照実装は `tools/export_reference.py` にあり、C++ 実装とは独立に書かれています。生成物は次のとおりです。

- `data/tiny.ctf`：固定 seed の重み。
- `data/golden/tiny.ctf`：embedding、1 層目の QKV、attention 出力、2 層分の block 出力、最終 norm、全系列 logits、逐次 KV cache logits。
- `data/golden/ops.ctf`：matmul、softmax、LayerNorm、GELU、Linear、cross entropy の固定データ。
- `data/golden/train.ctf`：学習損失と全パラメータの勾配。独立した PyTorch の forward/backward で生成。

固定データはコミット済みのため、C++ テストに PyTorch は不要です。再生成する場合：

```bash
python -m pip install torch
python tools/export_reference.py
```

参照実装は内部で全系列 forward と逐次 KV cache decoding も比較し、最大差が `1e-7` 未満であることを確認します。学習用固定データの損失は `4.181695` で、C++ の損失と全 30 パラメータの勾配は `docs/numerics.md` の許容差内で一致します。非一様な scale を持つ LayerNorm は、C++ テストで中心差分により別途確認しています。

## ディレクトリ構成

```
include/ct/        公開ヘッダ
src/               テンソル、演算、自動微分、学習、ファイル形式、tokenizer、モデル
tests/             テストハーネスと数値比較
tools/             CLI と PyTorch 参照エクスポータ
data/              語彙、重み、参照テンソル
examples/          CLI デモ用の小さな学習コーパス
docs/              アーキテクチャ、数値検証、ファイル形式、学習順序
```

## 既知の制限

- CPU のみ。行列積はキャッシュブロック化し、実行時ディスパッチの AVX2/FMA カーネル（スカラーへフォールバック）と、安全に表現できる連続 2D/3D 入力向けの任意の OpenBLAS/CBLAS を備える。`CT_DISABLE_AVX2=1` はスカラーへのフォールバックを強制し、`CT_ENABLE_AVX2=OFF` は AVX2 コードを省略する。`CT_ENABLE_BLAS=OFF` が既定で BLAS 依存を外す。AVX-512 と CUDA の経路はない。非連続、オフセット付き、転置入力は常にフォールバック経路を使う。
- 学習は CLI 内の単一系列ループです。data loader、learning rate scheduler、gradient clipping、validation split、checkpoint resume はありません。学習フレームワークではありません。
- tokenizer は文字単位のみで、BPE や SentencePiece は未対応。
- アーキテクチャは 1 種類のみ。LayerNorm の位置、位置エンコーディング、活性化関数は固定で、`docs/architecture.md` に記載しています。
- ベンチマークは単一サイズと 4 つの連続した正方形 2D 形状のスモークテストであり、体系的な CPU 性能評価でも調整済み kernel でもない。
- ブロードキャストは結果を実体化する。stride 0 の拡張ビューはなく、自動微分グラフもブロードキャストしない。

## コントリビュート

[CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。不具合報告には実行したコマンド、ビルド設定、完全な出力を含めてください。数値の変更には独立した参照実装と許容誤差の明記が必要です。

## ライセンス

MIT。[LICENSE](LICENSE) を参照してください。任意の OpenBLAS 依存は独自の BSD-3-Clause ライセンスで提供されます。許諾できる場合のみ有効にしてください。
