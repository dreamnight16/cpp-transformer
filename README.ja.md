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
| SIMD、BLAS、CUDA | AVX2/FMA の行カーネルは任意（既定はオフ）。BLAS と CUDA は未実装 |
| 量子化 | 未実装 |

リポジトリ内の `data/tiny.ctf` はランダム初期化です。この重みでの生成結果は任意の文字列であり、推論経路が動くことの確認であって、言語品質を示すものではありません。以下の学習デモは 32 token のコーパスに過適合し、ローカルで再現できます。

## 実装済みの内容

- **テンソル**：shape、stride、storage offset、共有所有権、および `reshape`、`transpose`、`slice` が返すビュー。`broadcast_to` と二項 `add` は右寄せのブロードキャストに対応する。結果は連続コピーで、stride 0 のビューではない。
- **演算**：行列積（2D と同一 batch の 3D、非連続入力に対応。出力列と K 次元でキャッシュブロック化し、独立した出力タイルに限り OpenMP を任意で使用。AVX2/FMA の行カーネルも任意）、加算、厳密な GELU（erf 形式）、softmax、LayerNorm、Linear、平均 cross entropy。
- **モデル**：2 層 decoder-only Transformer、pre-LN、学習可能な位置埋め込み、2 attention head、GELU feed-forward、出力 head は埋め込みと重みを共有しない。
- **推論**：全系列 forward、KV cache による逐次 decoding、greedy 生成。
- **自動微分**：forward のたびに再構築する計算グラフ上の逆方向微分。`backward` の繰り返しで勾配を累積でき、Adam はバイアス補正を行う。
- **学習**：`TrainableGPT` は全重みを自動微分の葉ノードとして公開し、`lm_loss` が token 列の次 token 予測を学習する。
- **シリアライズ**：CTF1 重み形式と文字単位語彙。
- **CLI**：モデル情報、生成、学習、簡易ベンチマーク。
- **テスト**：52 件。演算、モデル中間活性、学習損失、全 30 パラメータの勾配の PyTorch 比較に加え、ランダムな shape・レイアウトの検査、ブロック経路の複数ブロックと境界形状の検査、極値の契約検査を含む。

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

`CT_ENABLE_AVX2` も既定でオフです。有効にすると行列積の行カーネルを AVX2/FMA intrinsics でコンパイルします。生成されたバイナリは AVX2 対応 CPU を要求し、列の端はスカラー処理のままです。同じテストを両方のビルドで実行します。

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
```

256×256×256 の行列積と、32 token の forward 速度を出力します。`--env` を付けるとコンパイラ、C++ 標準、OpenMP の状態、ハードウェアスレッド数も表示します。AMD Ryzen 9 9955HX3D、GCC 16.1.0、`-O3` では、キャッシュブロック化前が 11.4–12.2 ms（2.8–2.9 GFLOP/s）でした。ブロック化後の既定ビルドは 14 回の独立実行で 1.05–1.45 ms（23.2–31.9 GFLOP/s）で、ばらつきは共有マシンでの実行間変動です。`CT_ENABLE_OPENMP=ON` では 0.72–0.76 ms（44.2–46.4 GFLOP/s）でした。その後、各ビルド 3 プロセス・500 反復で再測定し、既定 1.11–1.27 ms（26.4–30.3 GFLOP/s）、`CT_ENABLE_AVX2=ON` 0.84–0.87 ms（38.7–40.1）、`CT_ENABLE_OPENMP=ON` 0.66–0.75 ms（44.9–50.8）、両方 0.56–0.60 ms（55.6–59.5）でした。32 token の forward は 6.3 万–8.3 万 tokens/s の範囲に収まり、変化したのは行列積です。これは単一サイズのスモークテストであり、調整済み kernel ではありません。生の実行結果、マシン情報、方法は `docs/numerics.md` にあります。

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

- CPU のみ。行列積はキャッシュブロック化し、AVX2/FMA 行カーネルは任意（既定はオフ）。AVX2 ビルドは AVX2 と FMA に対応した CPU を要求する。BLAS と CUDA の経路はない。
- 学習は CLI 内の単一系列ループです。data loader、learning rate scheduler、gradient clipping、validation split、checkpoint resume はありません。学習フレームワークではありません。
- tokenizer は文字単位のみで、BPE や SentencePiece は未対応。
- アーキテクチャは 1 種類のみ。LayerNorm の位置、位置エンコーディング、活性化関数は固定で、`docs/architecture.md` に記載しています。
- ベンチマークは単一サイズのスモークテストであり、体系的な CPU 性能評価でも調整済み kernel でもない。
- ブロードキャストは結果を実体化する。stride 0 の拡張ビューはなく、自動微分グラフもブロードキャストしない。

## コントリビュート

[CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。不具合報告には実行したコマンド、ビルド設定、完全な出力を含めてください。数値の変更には独立した参照実装と許容誤差の明記が必要です。

## ライセンス

MIT。[LICENSE](LICENSE) を参照してください。
