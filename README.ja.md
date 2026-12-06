[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

---

# cpp-transformer

C++20 でスクラッチから実装した decoder-only Transformer です。一息で読み切れる規模に保ち、数値は PyTorch と層ごとに比較しています。

目的は GPT 系モデルの仕組みを隠さずに示すことです。ストライド付きテンソル、因果マスク付き attention、LayerNorm、GELU、greedy decoding、KV cache を、深層学習フレームワークなしで実装しています。現在のリリースは推論のみで、学習は未実装です。

## 現状

| 領域 | 状態 |
|------|------|
| テンソル、ビュー、基本演算 | 実装済み。PyTorch の固定データと比較 |
| Tiny GPT の forward | 実装済み。層ごとに比較 |
| KV cache と逐次 decoding | 実装済み。全系列 forward との等価性を確認 |
| greedy 生成 | 実装済み |
| 文字単位 tokenizer | 実装済み |
| 自動微分と学習 | 未実装 |
| SIMD、BLAS、CUDA | 未実装 |
| 量子化 | 未実装 |

リポジトリ内の重みはランダム初期化です。生成結果は任意の文字列であり、推論経路が動くことの確認であって、言語品質を示すものではありません。

## 実装済みの内容

- **テンソル**：shape、stride、storage offset、共有所有権、および `reshape`、`transpose`、`slice` が返すビュー。
- **演算**：行列積（2D と同一 batch の 3D、非連続入力に対応）、加算、厳密な GELU（erf 形式）、softmax、LayerNorm、Linear、平均 cross entropy。
- **モデル**：2 層 decoder-only Transformer、pre-LN、学習可能な位置埋め込み、2 attention head、GELU feed-forward、出力 head は埋め込みと重みを共有しない。
- **推論**：全系列 forward、KV cache による逐次 decoding、greedy 生成。
- **シリアライズ**：CTF1 重み形式と文字単位語彙。
- **CLI**：モデル情報、生成、簡易ベンチマーク。
- **テスト**：26 件。演算とモデル中間活性の PyTorch 比較を含む。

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

### ベンチマーク

```bash
./build/ct_cli bench data/tiny.ctf 20
```

256×256×256 の行列積と、32 token の forward 速度を出力します。AMD Ryzen 9 9955HX3D、GCC 15.1.0、`-O3` での一例は 3.0 GFLOP/s、tiny モデルで約 8 万 tokens/s でした。これは素朴なスカラー実装の数値であり、調整済み kernel の性能ではありません。環境と測定方法は `docs/numerics.md` に記載しています。

## 数値検証

PyTorch の参照実装は `tools/export_reference.py` にあり、C++ 実装とは独立に書かれています。生成物は次のとおりです。

- `data/tiny.ctf`：固定 seed の重み。
- `data/golden/tiny.ctf`：embedding、1 層目の QKV、attention 出力、2 層分の block 出力、最終 norm、全系列 logits、逐次 KV cache logits。
- `data/golden/ops.ctf`：matmul、softmax、LayerNorm、GELU、Linear、cross entropy の固定データ。

固定データはコミット済みのため、C++ テストに PyTorch は不要です。再生成する場合：

```bash
python -m pip install torch
python tools/export_reference.py
```

参照実装は内部で全系列 forward と逐次 KV cache decoding も比較し、最大差が `1e-7` 未満であることを確認します。C++ 側の許容差は `docs/numerics.md` を参照してください。

## ディレクトリ構成

```
include/ct/        公開ヘッダ
src/               テンソル、演算、ファイル形式、tokenizer、モデル
tests/             テストハーネスと数値比較
tools/             CLI と PyTorch 参照エクスポータ
data/              語彙、重み、参照テンソル
docs/              アーキテクチャ、数値検証、ファイル形式、学習順序
```

## 既知の制限

- CPU のみ、スカラーループ、モデル経路にマルチスレッドなし。
- 自動微分、optimizer、学習ループは未実装。学習フレームワークではありません。
- tokenizer は文字単位のみで、BPE や SentencePiece は未対応。
- アーキテクチャは 1 種類のみ。LayerNorm の位置、位置エンコーディング、活性化関数は固定で、`docs/architecture.md` に記載しています。
- ベンチマークはスモークテストであり、体系的な CPU 性能評価ではありません。

## ライセンス

MIT。[LICENSE](LICENSE) を参照してください。
