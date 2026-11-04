import sys
import os
import argparse
import pymupdf
from rapidocr import RapidOCR, EngineType

def _cuda_ep_listed():
    """True when onnxruntime-gpu is installed and advertises the CUDA EP."""
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


def _cuda_problem():
    """Return the first library that fails to load, or None when CUDA is usable."""
    import ctypes
    import os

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

def process_pdf(engine, file_path, output_path, dpi=288):
    """Processes a PDF file, performs OCR, and saves with embedded text."""
    doc = pymupdf.open(file_path)
    
    print(f"\n--- OCR Results for {os.path.basename(file_path)} (DPI: {dpi}) ---")
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        
        matrix = pymupdf.Matrix(dpi / 72, dpi / 72)
        inv_matrix = ~matrix
        pix = page.get_pixmap(dpi=dpi)
        img_path = f"temp_page_{page_num}.png"
        pix.save(img_path)

        try:
            result = engine(img_path)
            if result:
                # result.vis(f"vis_result_page_{page_num}.jpg")
                
                print(f"\nPage {page_num + 1}:")
                if result.txts:
                    for i in range(len(result.txts)):
                        text = result.txts[i]
                        score = result.scores[i]
                        img_box = result.boxes[i]

                        pdf_box = []
                        for point in img_box:
                            pdf_point = pymupdf.Point(point) * inv_matrix
                            pdf_box.append((pdf_point.x, pdf_point.y))

                        print(f"  Text: {text}")
                        print(f"  Image Box: {img_box.tolist()}")
                        print(f"  PDF Box: {pdf_box}")
                        print(f"  Score: {score:.4f}")

                        # Manually calculate fontsize based on box height
                        rect = pymupdf.Rect(pdf_box[0], pdf_box[2])
                        font_size = round(rect.height * 0.8) # Use 80% of box height, should be fine with insert_text
                        if font_size < 4: font_size = 4 # Set a minimum font size

                        # --- Manual Justification Logic ---
                        # Calculate the original width of the text
                        original_width = pymupdf.get_text_length(text, fontname="china-ss", fontsize=font_size)
                        
                        # Target width is the width of the bounding box
                        target_width = rect.width

                        # Avoid division by zero and only scale if text is smaller than the box
                        if original_width > 0 and target_width > original_width:
                            # Create a scaling matrix to stretch the text horizontally
                            scale_matrix = pymupdf.Matrix(target_width / original_width, 1)
                            # Use insert_text with morphing to stretch the text
                            page.insert_text(rect.bl, text, fontname="china-ss", fontsize=font_size, render_mode=3, morph=(rect.bl, scale_matrix))
                        else:
                            # If text is already wider, or something is wrong, insert normally without stretching
                            page.insert_text(rect.bl, text, fontname="china-ss", fontsize=font_size, render_mode=3)
                else:
                    print("  No text recognized on this page.")
        finally:
            os.remove(img_path)
            
    print(f"\nSaving output to {output_path}...")
    doc.save(output_path, garbage=4, deflate=True)
    doc.close()
    print("Output PDF saved successfully.")            
def process_image(engine, file_path, output_path):
    """Convert an image to PDF and embed the OCR text as an invisible layer."""
    result = engine(file_path)

    image = pymupdf.Pixmap(file_path)
    doc = pymupdf.open()
    page = doc.new_page(width=image.width, height=image.height)
    page.insert_image(page.rect, filename=file_path)

    print(f"\n--- OCR Results for {os.path.basename(file_path)} ---")
    if result and result.txts:
        for i in range(len(result.txts)):
            text = result.txts[i]
            box = result.boxes[i].tolist()
            score = result.scores[i]
            print(f"  Text: {text}")
            print(f"  Box: {box}")
            print(f"  Score: {score:.4f}")

            # The page uses the image's pixel dimensions, so OCR coordinates
            # can be used directly for the text layer.
            rect = pymupdf.Rect(
                min(point[0] for point in box),
                min(point[1] for point in box),
                max(point[0] for point in box),
                max(point[1] for point in box),
            )
            font_size = max(round(rect.height * 0.8), 4)
            page.insert_text(
                rect.bl,
                text,
                fontname="china-ss",
                fontsize=font_size,
                render_mode=3,
            )
    else:
        print("No text recognized.")

    print(f"\nSaving output to {output_path}...")
    doc.save(output_path, garbage=4, deflate=True)
    doc.close()
    image = None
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

    engine = initialize_ocr_engine(args.device)
    
    file_ext = os.path.splitext(input_path)[-1].lower()
    if not output_path:
        output_path = default_output_path(input_path)
        print(f"No output path specified. Using {output_path}")

    if file_ext == '.pdf':
        process_pdf(engine, input_path, output_path, dpi)
    else:
        process_image(engine, input_path, output_path)

if __name__ == "__main__":
    main()
