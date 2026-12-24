#!/usr/bin/env python3
"""
Image Processing Pipeline
Uses lane-based architecture for flexible image processing
"""

import warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

import argparse
from pathlib import Path
import yaml

from config import Config
from loader import load_data, iter_items

from model_manager import get_model_manager
from dataset_manager import get_dataset_manager

# Import pipeline components
from core import run, ColorImage
from steps import *


def create_pipeline_steps(config_dict, item, output_dir="output"):
    """Create pipeline steps for processing an image.
    
    Args:
        config_dict: Configuration dictionary
        item: Data item containing image and metadata
        output_dir: Directory to save annotated results
        
    Returns:
        Tuple of pipeline steps
    """
    # Get image path from item
    image_path = item.get('image_path', '')
    
    steps = [
        # Extract image from item into lane "original"
        parse_item_image(
            item_lane="item",
            dst_lane="original",
            key="image"
        ),
        # parse_item(
        #     item_lane="item",
        #     dst_lane="polygons",
        #     key="polygons"
        # ),
        #  show(
        #     src_lane="original",
        # ),
        segment_with_text_prompt(
            src_lane="original",
            text_prompt="sign",#a paper sheet

            masks_lane="sam3_masks",
            polygons_lane="polygons",
            boxes_lane="sam3_boxes",
            scores_lane="sam3_scores",
            image_shape_lane="image_shape",
            score_threshold=0.65,
        ),
        polygons_to_corners(
            polygons_lane="polygons",
            corners_lane="expected_corners",
        ),

        warp_regions_with_svgs(
            src_lane="original",
            corners_lane="expected_corners",
            dst_img_lane="warp_imgs",
            dst_signs_lane="svg_signs",
        ),

        score_warped_regions_tm(
            dst_img_lane="warp_imgs",
            dst_signs_lane="svg_signs",
            dst_scores_lane="classify_scores",
            dst_labels_lane="classify_labels",
            dst_crops_lane="classify_crops",
            dst_renders_lane="classify_renders",
        ),

        draw_classified_polygons(
            src_lane="original",
            polygons_lane="polygons",
            labels_lane="classify_labels",
            scores_lane="classify_scores",
            dst_lane="annotated",
            crops_lane="classify_crops",
            renders_lane="classify_renders",
            output_dir=output_dir,
            item_lane="item",
        ),

        save_annotated(
            src_lane="annotated",
            item_lane="item",
            output_dir=output_dir,
        ),
        add_to_coco(
            item_lane="item",
            polygons_lane="polygons",
            boxes_lane="sam3_boxes",
            image_shape_lane="image_shape",
            scores_lane="sam3_scores",
            text_prompt="sign",#a paper sheet
        ),

    ]
    
    return tuple(steps)


def process_item(item, config_dict, args):
    origin = {"item": item}
    steps = create_pipeline_steps(config_dict, item, output_dir=args.output)
    return run(steps, origin, print_timing=True, logging=args.logging)


def main():
    """Main entry point for image processing pipeline."""
    parser = argparse.ArgumentParser(
        description="Image Processing Pipeline - Lane-based architecture",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python video_pi.py --images ./remote_data/nfs/projects/VideoPI/Data/FoxCom/merici_jizda_20260402/
  python video_pi.py --images ./remote_data/nfs/.../video.mp4 --step 15 --limit 10
  python video_pi.py --images ./images/my_photo.jpg
        """
    )
    parser.add_argument("--config", "-c", type=str, default="simple_config.yaml",
                        help="Configuration file path")
    parser.add_argument("--images", "-i", type=str, default="./remote_data/nfs/projects/VideoPI/Data/FoxCom/merici_jizda_20260402/merici_jizda_2026-04-02_part_1.mp4",
                        help="File (image or video) or directory to process")
    parser.add_argument("--output", "-o", type=str, default="/media/shabaiho/Data/output_part1",
                        help="Output directory path")
    parser.add_argument("--limit", "-n", type=int, default=None,
                        help="Limit number of items to process")
    parser.add_argument("--logging", "-l", type=bool, default=False,
                        help="Enable pipeline logging (saves lane metadata to JSON)")
    parser.add_argument("--step", "-s", type=int, default=5,
                        help="For video: process every N-th frame (default: 5)")
    args = parser.parse_args()

    # Load config
    try:
        with open(args.config, 'r') as f:
            config_dict = yaml.safe_load(f)
        config = Config(**config_dict)
        config_dict = config.__dict__
        print(f"✓ Loaded configuration from: {args.config}")
    except Exception as e:
        print(f"✗ Error loading config: {e}")
        return

    model_manager = None
        
    try:
        model_manager = get_model_manager()
        # Initialize SAM3 with automatic device detection
        print(f"\nInitializing SAM3 model...")
        model_manager.initialize_sam3(device="auto")
    except Exception as e:
        print(f"⚠ Warning: Failed to initialize SAM3: {e}")
        print("⚠ SAM3 steps will be skipped")

        
    # Load SVG templates once before processing
    from svg_manager import get_svg_manager
    svg_manager = get_svg_manager()
    svg_dir = Path("./images/svgs")
    if svg_dir.exists():
        for svg_file in sorted(svg_dir.glob("*.svg")):
            svg_manager.load_svg(str(svg_file))
        print(f"✓ Loaded {len(svg_manager.loaded_keys())} SVG templates: {svg_manager.loaded_keys()}")
    else:
        print(f"⚠ SVG directory not found: {svg_dir}")

    input_path = args.images
    processed = failed = 0

    print(f"\nProcessing: {input_path}  (step={args.step}, limit={args.limit})")
    for frame_name, item in iter_items(input_path, step=args.step, limit=args.limit):
        print(f"\n{'='*60}")
        print(f"Processing: {frame_name}")
        print(f"{'='*60}")
        try:
            process_item(item, config_dict, args)
            processed += 1
            print(f"✓ {frame_name}")
        except KeyboardInterrupt:
            print("\nInterrupted by user")
            break
        except Exception as e:
            failed += 1
            print(f"✗ Error on {frame_name}: {e}")
            import traceback
            traceback.print_exc()

    total = processed + failed

    # Save COCO dataset
    print(f"\n{'='*60}")
    print("SAVING FINAL COCO DATASET")
    print(f"{'='*60}")
    get_dataset_manager().save(mode="separate")

    if model_manager is not None:
        model_manager.cleanup()

    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETE")
    print(f"Total: {total}  |  OK: {processed}  |  Failed: {failed}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
