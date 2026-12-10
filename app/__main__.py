from __future__ import annotations

import argparse
import json

from app.detection.ocr import PaddleOCRDetector
from app.pipeline import process_image


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect and inpaint text in one image using local OCR."
    )
    parser.add_argument("input", help="source image; it is never modified")
    parser.add_argument("output", help="new output image path; existing files are not overwritten")
    parser.add_argument("--debug-dir", default="debug", help="separate debug output directory")
    parser.add_argument(
        "--method",
        choices=("telea", "ns", "local"),
        default="telea",
        help="traditional inpainting method",
    )
    parser.add_argument("--tile-size", type=int, default=1536)
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument("--mask-expansion", type=int, default=1)
    parser.add_argument(
        "--residual-iterations",
        type=int,
        default=2,
        help="maximum additional detection/restoration passes after the initial pass",
    )
    parser.add_argument(
        "--dictionary-file",
        default="models/bicycle_brands.json",
        help="local bicycle brand/model dictionary JSON file",
    )
    parser.add_argument(
        "--no-dictionary-rescan",
        action="store_true",
        help="disable dictionary-guided OCR rescans",
    )
    scan_group = parser.add_mutually_exclusive_group()
    scan_group.add_argument(
        "--wheel-scan",
        action="store_true",
        dest="deep_scan",
        help="enable Deep Scan (enabled by default)",
    )
    scan_group.add_argument(
        "--no-deep-scan",
        "--no-wheel-scan",
        action="store_false",
        dest="deep_scan",
        help="disable Deep Scan",
    )
    parser.set_defaults(deep_scan=True)
    args = parser.parse_args()

    detector = PaddleOCRDetector(
        tile_size=args.tile_size,
        overlap=args.overlap,
        dictionary_path=args.dictionary_file,
        enable_dictionary_rescan=not args.no_dictionary_rescan,
        enable_wheel_scan=args.deep_scan,
    )
    report = process_image(
        args.input,
        args.output,
        args.debug_dir,
        detector=detector,
        restoration_method=args.method,
        mask_expansion=args.mask_expansion,
        residual_iterations=args.residual_iterations,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
