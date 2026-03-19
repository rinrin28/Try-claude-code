"""
generate_lut.py
---------------
2枚の画像（撮って出し / グレーディング済み）から .cube LUT を生成する。

使い方:
    python generate_lut.py --original original.jpg --graded graded.jpg --output my_lut.cube
    python generate_lut.py --original original.jpg --graded graded.jpg --size 33 --output my_lut.cube

オプション:
    --original  撮って出し画像（before）
    --graded    グレーディング済み画像（after）
    --output    出力ファイル名（.cube）
    --size      LUTサイズ（17 / 33 / 65）デフォルト: 33
    --no-align  自動アライメントをスキップ（完全に同じ構図の場合）
"""

import argparse
import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import shift
import warnings
warnings.filterwarnings("ignore")


# ── ユーティリティ ──────────────────────────────────────────────────────────────

def load_image_as_float(path: str) -> np.ndarray:
    """画像を [0,1] の float32 配列で読み込む (H, W, 3)"""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float32) / 255.0


def resize_to_match(src: np.ndarray, target: np.ndarray) -> np.ndarray:
    """src を target のサイズにリサイズ"""
    if src.shape == target.shape:
        return src
    h, w = target.shape[:2]
    pil = Image.fromarray((src * 255).astype(np.uint8))
    pil = pil.resize((w, h), Image.LANCZOS)
    return np.array(pil, dtype=np.float32) / 255.0


def align_images(original: np.ndarray, graded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    輝度チャンネルの相関でサブピクセルレベルのズレを補正する。
    大きなフレームズレには対応しないことに注意。
    """
    # グレースケール化
    def to_gray(img):
        return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    gray_o = to_gray(original)
    gray_g = to_gray(graded)

    # FFT相関で平行移動量を推定
    f_o = np.fft.fft2(gray_o)
    f_g = np.fft.fft2(gray_g)
    cross_power = f_o * np.conj(f_g)
    norm = np.abs(cross_power)
    norm[norm == 0] = 1
    corr = np.fft.ifft2(cross_power / norm).real
    peak = np.unravel_index(np.argmax(corr), corr.shape)

    dy, dx = peak
    h, w = gray_o.shape
    if dy > h // 2: dy -= h
    if dx > w // 2: dx -= w

    if abs(dy) > 50 or abs(dx) > 50:
        print(f"  [warn] アライメントのズレが大きすぎます (dy={dy}, dx={dx})。スキップします。")
        return original, graded

    print(f"  [align] 検出されたズレ: dy={dy}, dx={dx} px")
    aligned_graded = shift(graded, [dy, dx, 0], mode="nearest")
    return original, aligned_graded


def sample_pixel_pairs(original: np.ndarray, graded: np.ndarray,
                        max_samples: int = 500_000) -> tuple[np.ndarray, np.ndarray]:
    """
    画像全体からピクセルペアをサンプリングし、
    入力色（original）と出力色（graded）のペアを返す。
    """
    h, w = original.shape[:2]
    total = h * w

    orig_flat = original.reshape(-1, 3)
    grad_flat = graded.reshape(-1, 3)

    if total > max_samples:
        idx = np.random.choice(total, max_samples, replace=False)
        orig_flat = orig_flat[idx]
        grad_flat = grad_flat[idx]

    # 重複する入力色を除去（同じRGB値でも異なる出力があるとLUTが矛盾する）
    # 入力色を量子化してユニーク化
    quantized = (orig_flat * 255).astype(np.uint8)
    _, unique_idx = np.unique(quantized, axis=0, return_index=True)

    print(f"  [sample] サンプル数: {len(unique_idx):,} / {total:,} px")
    return orig_flat[unique_idx], grad_flat[unique_idx]


# ── LUT 生成 ──────────────────────────────────────────────────────────────────

def build_3d_lut(input_colors: np.ndarray, output_colors: np.ndarray,
                  lut_size: int = 33) -> np.ndarray:
    """
    サンプルペアから 3D LUT テーブルを構築する。
    戻り値: shape (lut_size, lut_size, lut_size, 3) の配列
    """
    print(f"  [lut] {lut_size}³ LUT を補間中... (少し時間がかかります)")

    # LUTの格子点座標を生成
    axis = np.linspace(0.0, 1.0, lut_size)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    grid_points = np.stack([r.ravel(), g.ravel(), b.ravel()], axis=-1)

    # 線形補間器を構築
    interp = LinearNDInterpolator(input_colors, output_colors, fill_value=-1)
    lut_values = interp(grid_points)

    # 補間が届かなかった格子点（-1）をフォールバック
    # → 最近傍で穴埋め
    missing_mask = np.any(lut_values < 0, axis=-1)
    if missing_mask.any():
        missing_count = missing_mask.sum()
        print(f"  [lut] 補外が必要な格子点: {missing_count:,} → 最近傍でフォールバック")

        from scipy.spatial import cKDTree
        tree = cKDTree(input_colors)
        missing_pts = grid_points[missing_mask]
        _, nn_idx = tree.query(missing_pts)
        lut_values[missing_mask] = output_colors[nn_idx]

    lut_values = np.clip(lut_values, 0.0, 1.0)
    return lut_values.reshape(lut_size, lut_size, lut_size, 3)


# ── .cube 書き出し ────────────────────────────────────────────────────────────

def export_cube(lut: np.ndarray, output_path: str, title: str = "Generated LUT"):
    """
    3D LUT を .cube フォーマットで書き出す。
    .cube の軸順: R が最速変化、B が最遅変化（Adobe 仕様準拠）
    """
    lut_size = lut.shape[0]

    with open(output_path, "w") as f:
        f.write(f"TITLE \"{title}\"\n")
        f.write(f"LUT_3D_SIZE {lut_size}\n")
        f.write("DOMAIN_MIN 0.0 0.0 0.0\n")
        f.write("DOMAIN_MAX 1.0 1.0 1.0\n\n")

        # .cube の軸順に合わせてループ (B -> G -> R)
        for bi in range(lut_size):
            for gi in range(lut_size):
                for ri in range(lut_size):
                    r, g, b = lut[ri, gi, bi]
                    f.write(f"{r:.6f} {g:.6f} {b:.6f}\n")

    print(f"  [export] 書き出し完了: {output_path}")


# ── メイン ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="2枚の画像から .cube LUT を生成")
    parser.add_argument("--original", required=True, help="撮って出し画像")
    parser.add_argument("--graded",   required=True, help="グレーディング済み画像")
    parser.add_argument("--output",   default="output.cube", help="出力 .cube ファイル名")
    parser.add_argument("--size",     type=int, default=33, choices=[17, 33, 65],
                        help="LUT サイズ（デフォルト: 33）")
    parser.add_argument("--no-align", action="store_true", help="アライメントをスキップ")
    parser.add_argument("--samples",  type=int, default=500_000,
                        help="最大サンプル数（デフォルト: 500000）")
    args = parser.parse_args()

    print("\n== LUT Generator ==\n")

    # 1. 読み込み
    print("[1/4] 画像を読み込み中...")
    original = load_image_as_float(args.original)
    graded   = load_image_as_float(args.graded)
    graded   = resize_to_match(graded, original)
    print(f"  解像度: {original.shape[1]}x{original.shape[0]}")

    # 2. アライメント
    if not args.no_align:
        print("[2/4] アライメント補正中...")
        original, graded = align_images(original, graded)
    else:
        print("[2/4] アライメントをスキップ")

    # 3. サンプリング
    print("[3/4] ピクセルペアをサンプリング中...")
    input_colors, output_colors = sample_pixel_pairs(original, graded, args.samples)

    # 4. LUT 生成 & 書き出し
    print("[4/4] LUT を構築・書き出し中...")
    lut = build_3d_lut(input_colors, output_colors, lut_size=args.size)
    export_cube(lut, args.output, title=f"Generated from {args.graded}")

    print(f"\n✅ 完了: {args.output}")
    print("   Lightroom / Capture One / DaVinci Resolve で読み込めます。\n")


if __name__ == "__main__":
    main()