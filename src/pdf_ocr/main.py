import sys
import os
import gc
import math
import ctypes
import argparse
import numpy as np
import pymupdf
from PIL import Image
from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

# Longest rendered side of one OCR tile; pages bigger than this are split.
DEFAULT_MAX_SIDE_PX = 2000
# RapidOCR's detector was trained around this size and downscales larger
# inputs itself, so processing tiles beyond it only costs memory and time.
OCR_MAX_SIDE_PX = 960
# Pixels shared by neighbouring tiles so lines on a seam stay intact.
TILE_OVERLAP_PX = 128
# OpenVINO keeps growing its arenas while it runs; rebuild the engine once
# the process crosses this many MiB, which keeps long documents bounded.
MEMORY_LIMIT_MB = 1024

def _cuda_ep_listed():
    """True when onnxruntime-gpu is installed and advertises the CUDA EP."""
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


def _cuda_problem():
    """Return the first library that fails to load, or None when CUDA is usable."""
    import onnxruntime as ort

    # 让 pip 安装的 nvidia-* 包或系统路径中的 CUDA/cuDNN 进入当前进程。
    ort.preload_dlls()
    # CUDA EP 出现在 get_available_providers() 里并不代表库能加载：缺 cuDNN 时
    # onnxruntime 会静默退回 CPU EP。逐个探测它依赖的库。
    for path in ort._get_nvidia_dll_paths(os.name == "nt", True, True):
        try:
            ctypes.CDLL(path[-1])
        except OSError:
            return path[-1]
    return None


def _engine_uses_cuda(engine):
    """Trigger model loading and read the providers the session really got."""
    det = engine.text_det
    if det is None:  # rapidocr >= 3.10 惰性建 session
        det = engine._load_det_model()
    return "CUDAExecutionProvider" in det.session.session.get_providers()


def read_pathfile(pathfile):
    """Read an input/output path list, while accepting legacy direct-file usage."""
    with open(pathfile, "rb") as f:
        content = f.read()

    # Older plugin versions passed the PDF itself as --pathfile.  A PDF is
    # binary, so trying to decode it as UTF-8 produces a misleading traceback.
    if content.startswith(b"%PDF-"):
        return pathfile, None

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Path file is not UTF-8 text: {pathfile}. "
            "Pass the PDF with --input, or provide a UTF-8 path file."
        ) from exc

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    input_path = lines[0] if lines else None
    output_path = lines[1] if len(lines) > 1 else None
    return input_path, output_path


def _build_engine(use_cuda):
    params = {
        "Global.use_det": True,
        "Global.use_cls": False,
        "Global.use_rec": True,
        "Global.max_side_len": OCR_MAX_SIDE_PX,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType.SMALL,
        "Rec.model_type": ModelType.SMALL,
    }
    if use_cuda:
        params["EngineConfig.onnxruntime.use_cuda"] = True
        engine_type = EngineType.ONNXRUNTIME
    else:
        engine_type = EngineType.OPENVINO
    # RapidOCR 无条件构造 Det/Cls/Rec 三个 session，三者都要指定后端。
    for task in ("Det", "Cls", "Rec"):
        params[f"{task}.engine_type"] = engine_type
    return RapidOCR(params=params)


def initialize_ocr_engine(device="auto"):
    """Pick the OCR backend. Never silently downgrades an installed CUDA setup to CPU."""
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unknown device {device!r}; expected auto, cpu or cuda")

    if device == "cpu":
        print("OCR backend: OpenVINO CPU")
        return _build_engine(False)

    if not _cuda_ep_listed():
        if device == "cuda":
            raise RuntimeError(
                "CUDA requested but onnxruntime-gpu is not installed. "
                "Use: uv sync --extra cuda (system CUDA 13 + cuDNN 9) "
                "or uv sync --extra cuda-bundled (bundled NVIDIA runtime)."
            )
        print("OCR backend: OpenVINO CPU")
        return _build_engine(False)

    missing = _cuda_problem()
    if missing is not None:
        raise RuntimeError(
            f"onnxruntime-gpu is installed but {missing} cannot be loaded, so inference would "
            "run on the CPU. Install CUDA 13.x + cuDNN 9, use the cuda-bundled extra, "
            "or pass --device cpu to run OpenVINO explicitly."
        )

    engine = _build_engine(True)
    if not _engine_uses_cuda(engine):
        raise RuntimeError(
            "onnxruntime accepted the CUDA provider list but the session runs on the CPU. "
            "Check the CUDA/cuDNN installation, or pass --device cpu to run OpenVINO explicitly."
        )

    print("OCR backend: onnxruntime CUDA")
    return engine

def axis_tiles(length, max_side):
    """Split an axis into tiles of at most ``max_side`` pixels.

    Returns (start, end, core_start, core_end) tuples. A detection is kept by
    the tile whose core contains its center, so overlapping tiles never
    duplicate text while seam-crossing lines stay whole.
    """
    if length <= max_side:
        return [(0, length, 0, length)]

    count = math.ceil((length - TILE_OVERLAP_PX) / (max_side - TILE_OVERLAP_PX))
    step = (length - max_side) / (count - 1)
    tiles = []
    for i in range(count):
        core_start = round(i * length / count)
        core_end = round((i + 1) * length / count)
        start = min(round(i * step), core_start)
        end = min(start + max_side, length)
        if end < core_end:
            end = core_end
            start = max(0, end - max_side)
        tiles.append((start, end, core_start, core_end))
    return tiles

def pdf_tiles(page, scale, width, height, max_side):
    """Render a page into overlapping grayscale tiles at ``scale``."""
    view = page.rect
    matrix = pymupdf.Matrix(scale, scale)
    for y0, y1, core_y0, core_y1 in axis_tiles(height, max_side):
        for x0, x1, core_x0, core_x1 in axis_tiles(width, max_side):
            clip = pymupdf.Rect(
                view.x0 + x0 / scale, view.y0 + y0 / scale,
                view.x0 + x1 / scale, view.y0 + y1 / scale,
            )
            pix = page.get_pixmap(matrix=matrix, clip=clip, colorspace=pymupdf.csGRAY, alpha=False)
            yield pixmap_array(pix), (x0, y0), (core_x0, core_y0, core_x1, core_y1)

def image_tiles(gray, max_side):
    """Split a full grayscale image into overlapping tiles."""
    height, width = gray.shape
    for y0, y1, core_y0, core_y1 in axis_tiles(height, max_side):
        for x0, x1, core_x0, core_x1 in axis_tiles(width, max_side):
            yield np.ascontiguousarray(gray[y0:y1, x0:x1]), (x0, y0), (core_x0, core_y0, core_x1, core_y1)

try:
    _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
except (OSError, AttributeError):
    _malloc_trim = None


def release_memory():
    """Return freed heap pages to the OS; a no-op where unsupported."""
    gc.collect()
    if _malloc_trim:
        _malloc_trim(0)


def current_rss_mb():
    """Resident set size in MiB, or 0 when /proc is unavailable."""
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def ocr_tiles(engine, tiles):
    """Run OCR over tiles, yielding (text, score, box) in global pixels."""
    for img, (offset_x, offset_y), core in tiles:
        result = engine(img)
        found = []
        if result and result.txts:
            for text, score, box in zip(result.txts, result.scores, result.boxes):
                box = np.asarray(box, dtype=float) + (offset_x, offset_y)
                center_x = box[:, 0].mean()
                center_y = box[:, 1].mean()
                if core[0] <= center_x < core[2] and core[1] <= center_y < core[3]:
                    found.append((text, float(score), box))
        # Drop the engine's output (crops, arrays) before reclaiming pages.
        result = None
        del img
        release_memory()
        yield from found

def suppress_duplicate_boxes(items):
    """Drop boxes that overlap a longer detection from a neighbouring tile.

    A line crossing a tile seam can be detected partially in both tiles; the
    longer (usually complete) detection wins, keeping the text layer unique.
    """
    kept = []
    for text, score, box in sorted(items, key=lambda item: len(item[0]), reverse=True):
        x0, y0 = box[:, 0].min(), box[:, 1].min()
        x1, y1 = box[:, 0].max(), box[:, 1].max()
        area = (x1 - x0) * (y1 - y0)
        for _, _, other in kept:
            overlap_x = min(x1, other[:, 0].max()) - max(x0, other[:, 0].min())
            overlap_y = min(y1, other[:, 1].max()) - max(y0, other[:, 1].min())
            if overlap_x <= 0 or overlap_y <= 0:
                continue
            other_area = (
                (other[:, 0].max() - other[:, 0].min())
                * (other[:, 1].max() - other[:, 1].min())
            )
            if overlap_x * overlap_y >= 0.5 * min(area, other_area):
                break
        else:
            kept.append((text, score, box))
    return kept

def insert_text_layer(page, text, rect):
    """Insert invisible text fitted to ``rect`` so selection matches the image.

    OCR boxes hug the visible glyphs; scaling the text to the full box width
    (up or down) keeps the selectable run coextensive with the rendered text.
    The baseline sits slightly above the box bottom, where OCR boxes reserve
    space for descenders.
    """
    # OCR boxes can be wound either way, and Rect(p0, p2) does not swap inverted
    # endpoints by itself: a reversed pair yields a zero-area rect and insert_text
    # silently drops the run. Normalize before using it.
    x0, x1 = sorted((rect.x0, rect.x1))
    y0, y1 = sorted((rect.y0, rect.y1))
    if x1 <= x0 or y1 <= y0:
        return
    rect = pymupdf.Rect(x0, y0, x1, y1)
    font_size = max(round(rect.height * 0.8), 4)
    natural_width = pymupdf.get_text_length(text, fontname="china-ss", fontsize=font_size)
    if natural_width <= 0 or rect.width <= 0:
        return
    baseline = pymupdf.Point(rect.x0, rect.y1 - 0.2 * font_size)
    stretch = pymupdf.Matrix(rect.width / natural_width, 1)
    page.insert_text(
        baseline,
        text,
        fontname="china-ss",
        fontsize=font_size,
        render_mode=3,
        morph=(baseline, stretch),
    )

def pixmap_array(pix):
    """Zero-copy grayscale view of a pixmap's samples."""
    return np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.stride)[:, :pix.width]

def process_pdf(file_path, output_path, dpi=288, max_side_px=DEFAULT_MAX_SIDE_PX, force_ocr=False, device="auto"):
    """Processes a PDF file, performs OCR, and saves with embedded text."""
    engine = None
    with pymupdf.open(file_path) as doc:
        print(f"\n--- OCR Results for {os.path.basename(file_path)} (DPI: {dpi}) ---")
        skipped = 0
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            if not force_ocr and page.get_text().strip():
                print(f"\nPage {page_num + 1}: already has selectable text, skipped.")
                skipped += 1
                continue
            if engine is None:
                engine = initialize_ocr_engine(device)
            view = page.rect
            scale = dpi / 72
            width = max(1, round(view.width * scale))
            height = max(1, round(view.height * scale))
            max_side = max_side_px if max_side_px > 0 else max(width, height)
            # Tiles are rendered in the page's rotated view space; map their
            # pixels back into the unrotated space insert_text expects.
            inv_matrix = (
                ~pymupdf.Matrix(scale, scale)
                * pymupdf.Matrix(1, 0, 0, 1, view.x0, view.y0)
                * page.derotation_matrix
            )

            boxes = suppress_duplicate_boxes(ocr_tiles(engine, pdf_tiles(page, scale, width, height, max_side)))
            if current_rss_mb() > MEMORY_LIMIT_MB:
                del engine
                release_memory()
                engine = initialize_ocr_engine(device)
            print(f"\nPage {page_num + 1}:")
            if not boxes:
                print("  No text recognized on this page.")
                continue

            for text, score, img_box in boxes:
                pdf_box = []
                for x, y in img_box:
                    pdf_point = pymupdf.Point(x, y) * inv_matrix
                    pdf_box.append((pdf_point.x, pdf_point.y))

                print(f"  Text: {text}")
                print(f"  Image Box: {img_box.tolist()}")
                print(f"  PDF Box: {pdf_box}")
                print(f"  Score: {score:.4f}")

                insert_text_layer(page, text, pymupdf.Rect(pdf_box[0], pdf_box[2]))

        if skipped:
            print(f"\nSkipped {skipped} page(s) that already contain selectable text (use --force-ocr to OCR them anyway).")
        print(f"\nSaving output to {output_path}...")
        doc.save(output_path, garbage=4, deflate=True)
    print("Output PDF saved successfully.")
def process_image(file_path, output_path, max_side_px=DEFAULT_MAX_SIDE_PX, device="auto"):
    """Convert an image to PDF and embed the OCR text as an invisible layer."""
    image = pymupdf.Pixmap(file_path)
    gray = np.array(Image.open(file_path).convert("L"))
    height, width = gray.shape
    max_side = max_side_px if max_side_px > 0 else max(width, height)

    doc = pymupdf.open()
    page = doc.new_page(width=image.width, height=image.height)
    page.insert_image(page.rect, filename=file_path)

    print(f"\n--- OCR Results for {os.path.basename(file_path)} ---")
    engine = initialize_ocr_engine(device)
    boxes = []
    for tile in image_tiles(gray, max_side):
        boxes.extend(ocr_tiles(engine, [tile]))
        if current_rss_mb() > MEMORY_LIMIT_MB:
            del engine
            release_memory()
            engine = initialize_ocr_engine(device)
    boxes = suppress_duplicate_boxes(boxes)
    if not boxes:
        print("No text recognized.")
    for text, score, box in boxes:
        print(f"  Text: {text}")
        print(f"  Box: {box.tolist()}")
        print(f"  Score: {score:.4f}")

        # The page uses the image's pixel dimensions, so OCR coordinates
        # can be used directly for the text layer.
        rect = pymupdf.Rect(
            box[:, 0].min(),
            box[:, 1].min(),
            box[:, 0].max(),
            box[:, 1].max(),
        )
        insert_text_layer(page, text, rect)

    print(f"\nSaving output to {output_path}...")
    doc.save(output_path, garbage=4, deflate=True)
    doc.close()
    print("Output PDF saved successfully.")


def default_output_path(input_path):
    """Return the default PDF output path for an input file."""
    input_name = os.path.splitext(os.path.basename(input_path))[0]
    return os.path.join(os.getcwd(), f"{input_name}_ocr.pdf")

def main():
    """Main function to handle command-line arguments and orchestrate OCR processing."""
    parser = argparse.ArgumentParser(description="Process PDF or image files with OCR and embed text into the PDF.")

    parser.add_argument('--pathfile', type=str, help='Path to a UTF-8 encoded file containing input and output paths on separate lines.')
    parser.add_argument('-i', '--input', dest='input_path', type=str, help='Path to the input PDF or image file.')
    parser.add_argument('-o', '--output', dest='output_path', type=str, help='Path to the output PDF file.')
    parser.add_argument('--dpi', type=int, default=288, help='DPI for rendering PDF pages. Default is 288.')
    parser.add_argument(
        '--max-page-px',
        type=int,
        default=DEFAULT_MAX_SIDE_PX,
        help='Longest side of one OCR tile; larger pages/images are split into tiles. Default is 2000, 0 disables tiling.',
    )
    parser.add_argument(
        '--force-ocr',
        action='store_true',
        help='OCR pages that already contain selectable text, which adds a second text layer.',
    )
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto',
                        help='OCR backend: auto picks CUDA when onnxruntime-gpu is usable, else OpenVINO CPU.')

    args = parser.parse_args()

    input_path = args.input_path
    output_path = args.output_path
    dpi = args.dpi

    if args.pathfile:
        if not os.path.exists(args.pathfile):
            print(f"Error: Path file not found at {args.pathfile}")
            sys.exit(1)
        try:
            pathfile_input, pathfile_output = read_pathfile(args.pathfile)
        except ValueError as exc:
            parser.error(str(exc))
        if pathfile_input:
            input_path = pathfile_input
        if pathfile_output:
            output_path = pathfile_output

    if not input_path:
        print("Error: Input path is required. Use --input or --pathfile.")
        parser.print_help()
        sys.exit(1)

    if not os.path.exists(input_path):
        print(f"Error: Input file not found at {input_path}")
        sys.exit(1)

    file_ext = os.path.splitext(input_path)[-1].lower()
    if not output_path:
        output_path = default_output_path(input_path)
        print(f"No output path specified. Using {output_path}")

    if os.path.abspath(output_path) == os.path.abspath(input_path):
        parser.error("Output path must differ from the input path.")

    if file_ext == '.pdf':
        process_pdf(input_path, output_path, dpi, args.max_page_px, args.force_ocr, args.device)
    else:
        process_image(input_path, output_path, args.max_page_px, args.device)

if __name__ == "__main__":
    main()
