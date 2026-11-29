import sys
import os
import argparse
import numpy as np
import pymupdf
from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

# RapidOCR downscales any input whose longest side exceeds this anyway
# (Global.max_side_len), so rendering beyond it only wastes memory and time.
DEFAULT_MAX_SIDE_PX = 2000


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

def initialize_ocr_engine():
    """Initializes and returns the RapidOCR engine."""
    # config_path = "D:/UserData/Desktop/notes-tools/paddle/source/config.yaml"
    return RapidOCR(params={
        "Global.use_det": True,
        "Global.use_cls": False,
        "Global.use_rec": True,
        "Det.engine_type": EngineType.OPENVINO,
        "Rec.engine_type": EngineType.OPENVINO,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType.SMALL,
        "Rec.model_type": ModelType.SMALL,
        # "EngineConfig.paddle.use_cuda": True,  # 使用PaddlePaddle GPU版推理
    })

def render_page(page, dpi, max_side_px):
    """Render a page to a grayscale pixmap and the matrix mapping it back.

    The resolution is capped so the longest side stays at ``max_side_px``
    pixels, which keeps memory constant regardless of page geometry. The
    caller must keep the returned pixmap alive while reading its samples.
    """
    scale = dpi / 72
    longest = max(page.rect.width, page.rect.height) * scale
    if max_side_px and longest > max_side_px:
        scale *= max_side_px / longest

    matrix = pymupdf.Matrix(scale, scale)
    # get_pixmap applies the page rotation, while insert_text works in the
    # page's unrotated coordinates, hence the derotation step.
    inv_matrix = ~matrix * page.derotation_matrix

    pix = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csGRAY, alpha=False)
    return pix, inv_matrix


def pixmap_array(pix):
    """Zero-copy grayscale view of a pixmap's samples."""
    return np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.stride)[:, :pix.width]


def process_pdf(engine, file_path, output_path, dpi=288, max_side_px=DEFAULT_MAX_SIDE_PX):
    """Processes a PDF file, performs OCR, and saves with embedded text."""
    with pymupdf.open(file_path) as doc:
        print(f"\n--- OCR Results for {os.path.basename(file_path)} (DPI: {dpi}) ---")
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            pix, inv_matrix = render_page(page, dpi, max_side_px)

            result = engine(pixmap_array(pix))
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

        print(f"\nSaving output to {output_path}...")
        doc.save(output_path, garbage=4, deflate=True)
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
        help='Cap the longest rendered page side in pixels to bound memory. Default is 2000, 0 disables the cap.',
    )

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

    engine = initialize_ocr_engine()

    if file_ext == '.pdf':
        process_pdf(engine, input_path, output_path, dpi, args.max_page_px)
    else:
        process_image(engine, input_path, output_path)

if __name__ == "__main__":
    main()
