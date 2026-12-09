"""Detect a ball in a video clip with YOLOv8 and draw its trajectory."""

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parent
    / "runs"
    / "detect"
    / "runs"
    / "detect"
    / "train_fresh"
    / "weights"
    / "best.pt"
)
LEFT_ANKLE_IDX = 15
RIGHT_ANKLE_IDX = 16
STUMP_HEIGHT_CM = 71.12  # 28 inches
STUMP_WIDTH_CM = 22.86   # 9 inches
STUMP_WIDE_DIST_CM = 77.47  # 30.5 inches from off-stump (standard wide guideline)
WIDE_DIST_CM = 60.0         # Horizontal distance (cm) left of batsman's off-side foot for WIDE


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for live ball detection and trajectory rendering."""
    default_device = "0" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser(
        description="Detect a ball live in a video clip or camera feed and overlay its trajectory."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Path to a video clip or camera index (default: '0' for webcam).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(DEFAULT_WEIGHTS),
        help="Path to YOLOv8 ball detection weights (.pt).",
    )
    parser.add_argument(
        "--pose-weights",
        type=str,
        default="yolov8n-pose.pt",
        help="Path to YOLOv8 pose weights (.pt) for batsman feet detection.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for ball detections.",
    )
    parser.add_argument(
        "--pose-conf",
        type=float,
        default=0.3,
        help="Confidence threshold for person pose detections.",
    )
    parser.add_argument(
        "--kpt-conf",
        type=float,
        default=0.3,
        help="Confidence threshold for ankle/foot keypoints.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=512,
        help="Inference image size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=default_device,
        help="Inference device ('0' for GPU, 'cpu' for CPU).",
    )
    parser.add_argument(
        "--max-trail",
        type=int,
        default=0,
        help="Maximum trajectory points to keep (0 keeps the full trajectory).",
    )
    parser.add_argument(
        "--max-gap",
        type=int,
        default=15,
        help="Break trajectory line if the ball is undetected for more than this many frames.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (e.g. 1.0 = normal, 0.5 = 2x slower, 0.25 = 4x slower).",
    )
    parser.add_argument(
        "--window-size",
        type=str,
        default="1280x720",
        help="Display window size as WxH (e.g. 1280x720, 960x540).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the annotated output video (defaults to <source_stem>_trajectory.mp4).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Custom path to save the output video (implies --save).",
    )
    return parser.parse_args()


def pick_best_ball(result) -> tuple[tuple[int, int, int, int], float] | None:
    """Return ((x1, y1, x2, y2), conf) for the highest-confidence detection, or None."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None

    best_idx = int(boxes.conf.argmax().item())
    x1, y1, x2, y2 = (int(v) for v in boxes.xyxy[best_idx].tolist())
    conf = float(boxes.conf[best_idx].item())
    return (x1, y1, x2, y2), conf


def detect_feet(
    result,
    kpt_conf: float,
) -> list[tuple[tuple[int, int, int, int], tuple[int, int] | None, tuple[int, int] | None]]:
    """Extract person boxes and (left_foot, right_foot) coordinates from pose results."""
    boxes = result.boxes
    keypoints = result.keypoints
    if boxes is None or keypoints is None or len(boxes) == 0:
        return []

    xy_all = keypoints.xy
    conf_all = keypoints.conf
    detections = []

    for i in range(len(boxes)):
        x1, y1, x2, y2 = (int(v) for v in boxes.xyxy[i].tolist())
        pts = xy_all[i]
        confs = conf_all[i] if conf_all is not None else None

        left_foot = None
        if len(pts) > LEFT_ANKLE_IDX:
            l_conf = float(confs[LEFT_ANKLE_IDX].item()) if confs is not None else 1.0
            lx, ly = int(pts[LEFT_ANKLE_IDX][0].item()), int(pts[LEFT_ANKLE_IDX][1].item())
            if l_conf >= kpt_conf and (lx > 0 or ly > 0):
                left_foot = (lx, ly)

        right_foot = None
        if len(pts) > RIGHT_ANKLE_IDX:
            r_conf = float(confs[RIGHT_ANKLE_IDX].item()) if confs is not None else 1.0
            rx, ry = int(pts[RIGHT_ANKLE_IDX][0].item()), int(pts[RIGHT_ANKLE_IDX][1].item())
            if r_conf >= kpt_conf and (rx > 0 or ry > 0):
                right_foot = (rx, ry)

        detections.append(((x1, y1, x2, y2), left_foot, right_foot))

    return detections


def draw_feet(
    frame,
    feet_detections: list[
        tuple[tuple[int, int, int, int], tuple[int, int] | None, tuple[int, int] | None]
    ],
) -> None:
    """Draw person bounding boxes and detected left/right foot keypoints."""
    for (x1, y1, x2, y2), left_foot, right_foot in feet_detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 1)

        if left_foot is not None and right_foot is not None:
            cv2.line(frame, left_foot, right_foot, (255, 0, 255), 2, lineType=cv2.LINE_AA)

        if left_foot is not None:
            cv2.circle(frame, left_foot, 6, (255, 0, 255), -1, lineType=cv2.LINE_AA)
            cv2.putText(
                frame,
                "L-Foot",
                (left_foot[0] + 8, left_foot[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                2,
                lineType=cv2.LINE_AA,
            )

        if right_foot is not None:
            cv2.circle(frame, right_foot, 6, (255, 255, 0), -1, lineType=cv2.LINE_AA)
            cv2.putText(
                frame,
                "R-Foot",
                (right_foot[0] + 8, right_foot[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2,
                lineType=cv2.LINE_AA,
            )


def pick_batsman(
    feet_detections: list[
        tuple[tuple[int, int, int, int], tuple[int, int] | None, tuple[int, int] | None]
    ],
    stump_anchor: tuple[int, int],
):
    """Select the person closest to the calibrated stumps (ignoring the bowler)."""
    if not feet_detections:
        return None

    sx, sy = stump_anchor

    def dist_to_stumps(det) -> float:
        (x1, y1, x2, y2), left_foot, right_foot = det
        if left_foot is not None and right_foot is not None:
            px = (left_foot[0] + right_foot[0]) / 2.0
            py = (left_foot[1] + right_foot[1]) / 2.0
        elif left_foot is not None:
            px, py = left_foot
        elif right_foot is not None:
            px, py = right_foot
        else:
            px, py = (x1 + x2) / 2.0, float(y2)
        return ((px - sx) ** 2 + (py - sy) ** 2) ** 0.5

    return min(feet_detections, key=dist_to_stumps)


def calibrate_stumps(
    first_frame,
    window_name: str,
) -> tuple[int, tuple[int, int], float, str] | None:
    """Let the user click 2 points on the stumps (height or width) to calibrate scale.

    Returns (off_stump_x, stump_anchor, px_per_cm, mode) or None if user quits.
    """
    clicks: list[tuple[int, int]] = []

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x, y))

    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            vis = first_frame.copy()
            cv2.putText(
                vis,
                "CALIBRATION: Click 2 points on stumps (height OR width). 'r': reset, Enter/Space: confirm",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )

            for pt in clicks:
                cv2.circle(vis, pt, 6, (0, 255, 255), -1, lineType=cv2.LINE_AA)

            calib_result = None
            if len(clicks) == 2:
                (x1, y1), (x2, y2) = clicks
                cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 255), 2, lineType=cv2.LINE_AA)
                dx = abs(x2 - x1)
                dy = abs(y2 - y1)
                pixel_dist = max(1.0, (dx ** 2 + dy ** 2) ** 0.5)

                if dy > dx:
                    mode = "height"
                    px_per_cm = pixel_dist / STUMP_HEIGHT_CM
                    off_stump_x = (x1 + x2) // 2
                    stump_anchor = (off_stump_x, max(y1, y2))
                else:
                    mode = "width"
                    px_per_cm = pixel_dist / STUMP_WIDTH_CM
                    off_stump_x = min(x1, x2)
                    stump_anchor = ((x1 + x2) // 2, (y1 + y2) // 2)

                calib_result = (off_stump_x, stump_anchor, px_per_cm, mode)
                cv2.line(
                    vis,
                    (off_stump_x, 0),
                    (off_stump_x, vis.shape[0]),
                    (0, 165, 255),
                    1,
                    lineType=cv2.LINE_AA,
                )
                cv2.putText(
                    vis,
                    f"Calibrated ({mode}): {pixel_dist:.1f}px = {px_per_cm:.2f} px/cm | Press Enter/Space",
                    (12, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    lineType=cv2.LINE_AA,
                )

            cv2.imshow(window_name, vis)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                return None
            if key == ord("r"):
                clicks.clear()
            elif key in (13, 32) and calib_result is not None:
                return calib_result
    finally:
        cv2.setMouseCallback(window_name, lambda *_args: None)


def draw_trajectory(
    frame,
    trail: deque[tuple[int, int] | None],
) -> None:
    """Draw the ball trajectory polyline and point markers onto the frame."""
    points = list(trail)
    total = len(points)
    if total == 0:
        return

    for i in range(1, total):
        p1 = points[i - 1]
        p2 = points[i]
        if p1 is None or p2 is None:
            continue
        # Gradually increase thickness toward the latest position.
        progress = i / max(total - 1, 1)
        thickness = max(2, int(2 + 3 * progress))
        cv2.line(frame, p1, p2, (0, 215, 255), thickness, lineType=cv2.LINE_AA)

    for pt in points:
        if pt is not None:
            cv2.circle(frame, pt, 3, (0, 140, 255), -1, lineType=cv2.LINE_AA)


def process_video(args: argparse.Namespace) -> None:
    """Run live ball detection and display the trajectory without saving."""
    weights_path = Path(args.weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    if args.source.isdigit():
        cap_source: int | str = int(args.source)
    else:
        source_path = Path(args.source)
        if not source_path.is_file():
            raise FileNotFoundError(f"Input video not found: {source_path}")
        cap_source = str(source_path)

    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 30.0
    speed = max(0.05, args.speed)
    paused = False

    writer = None
    output_path: Path | None = None
    if args.save or args.output:
        if args.output:
            output_path = Path(args.output)
        elif args.source.isdigit():
            output_path = Path(f"camera_{args.source}_trajectory.mp4")
        else:
            src = Path(args.source)
            output_path = src.with_name(f"{src.stem}_trajectory.mp4")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open output video writer: {output_path}")

    ball_model = YOLO(str(weights_path))
    pose_model = YOLO(args.pose_weights)
    trail: deque[tuple[int, int] | None] = (
        deque(maxlen=args.max_trail) if args.max_trail > 0 else deque()
    )

    frame_count = 0
    detected_frames = 0
    missed_streak = 0
    window_name = "Ball Trajectory & Batsman Feet (q/Esc: quit, Space: pause, -/+: speed)"
    win_w, win_h = (int(v) for v in args.window_size.lower().split("x", 1))
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, win_w, win_h)

    try:
        ok, first_frame = cap.read()
        if not ok:
            raise RuntimeError("Video source has no frames.")

        calib = calibrate_stumps(first_frame, window_name)
        if calib is None:
            return
        off_stump_x, stump_anchor, px_per_cm, calib_mode = calib
        default_wide_x = int(round(off_stump_x - STUMP_WIDE_DIST_CM * px_per_cm))
        print(
            f"Stump calibration ({calib_mode}): off_stump_x={off_stump_x}, "
            f"wide_x={default_wide_x}, scale={px_per_cm:.2f} px/cm"
        )

        # Rewind file sources so frame 1 is also processed in the main loop.
        if not args.source.isdigit():
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while True:
            frame_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            frame_count += 1
            ball_results = ball_model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=args.device,
                verbose=False,
            )
            pose_results = pose_model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.pose_conf,
                device=args.device,
                verbose=False,
            )

            feet_detections = (
                detect_feet(pose_results[0], args.kpt_conf) if pose_results else []
            )
            batsman = pick_batsman(feet_detections, stump_anchor)

            # Draw calibrated off-stump reference line.
            cv2.line(
                frame,
                (off_stump_x, 0),
                (off_stump_x, frame.shape[0]),
                (0, 165, 255),
                1,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Off Stump",
                (off_stump_x + 6, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255),
                2,
                lineType=cv2.LINE_AA,
            )

            batsman_off_x: int | None = None
            outside_off = False
            if batsman is not None:
                draw_feet(frame, [batsman])
                _, left_foot, right_foot = batsman
                foot_xs = [pt[0] for pt in (left_foot, right_foot) if pt is not None]
                if foot_xs:
                    batsman_off_x = min(foot_xs)
                    outside_off = batsman_off_x < off_stump_x

            if outside_off and batsman_off_x is not None:
                active_wide_x = int(round(batsman_off_x - WIDE_DIST_CM * px_per_cm))
                # Show original stump wide line faintly and draw the new batsman-based wide line.
                cv2.line(
                    frame,
                    (default_wide_x, 0),
                    (default_wide_x, frame.shape[0]),
                    (120, 120, 120),
                    1,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    frame,
                    (active_wide_x, 0),
                    (active_wide_x, frame.shape[0]),
                    (0, 0, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    "Wide Line (Batsman)",
                    (max(6, active_wide_x + 6), 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )
            else:
                active_wide_x = default_wide_x
                cv2.line(
                    frame,
                    (active_wide_x, 0),
                    (active_wide_x, frame.shape[0]),
                    (0, 0, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    "Wide Line (Stumps)",
                    (max(6, active_wide_x + 6), 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )

            detection = pick_best_ball(ball_results[0]) if ball_results else None

            if detection is not None:
                (x1, y1, x2, y2), conf = detection
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                if missed_streak > args.max_gap and len(trail) > 0:
                    trail.append(None)

                trail.append((cx, cy))
                missed_streak = 0
                detected_frames += 1

                draw_trajectory(frame, trail)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1, lineType=cv2.LINE_AA)
                cv2.putText(
                    frame,
                    f"ball {conf:.2f}",
                    (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    lineType=cv2.LINE_AA,
                )

                verdict = "WIDE" if cx < active_wide_x else "NOT WIDE"
                verdict_color = (0, 0, 255) if verdict == "WIDE" else (0, 255, 0)
                if outside_off and batsman_off_x is not None:
                    dx_px = batsman_off_x - cx
                    dx_cm = dx_px / px_per_cm
                    cv2.line(
                        frame,
                        (cx, cy),
                        (batsman_off_x, cy),
                        (255, 255, 255),
                        2,
                        lineType=cv2.LINE_AA,
                    )
                    label = f"Outside Off | Dist: {dx_cm:.1f} cm ({abs(dx_px)} px) -> {verdict}"
                else:
                    dx_px = off_stump_x - cx
                    dx_cm = dx_px / px_per_cm
                    label = f"Inside Off | From Stump: {dx_cm:.1f} cm ({abs(dx_px)} px) -> {verdict}"

                cv2.putText(
                    frame,
                    label,
                    (12, 88),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    verdict_color,
                    2,
                    lineType=cv2.LINE_AA,
                )
            else:
                missed_streak += 1
                draw_trajectory(frame, trail)
                if not outside_off:
                    status_text = (
                        "Batsman: inside off-stump"
                        if batsman_off_x is not None
                        else "Batsman feet: not detected"
                    )
                    cv2.putText(
                        frame,
                        status_text,
                        (12, 88),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (200, 200, 200),
                        2,
                        lineType=cv2.LINE_AA,
                    )

            cv2.putText(
                frame,
                f"Speed: {speed:.2f}x",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )
            if writer is not None:
                writer.write(frame)
            cv2.imshow(window_name, frame)

            elapsed_ms = (time.perf_counter() - frame_start) * 1000.0
            target_ms = (1000.0 / fps) / speed
            wait_ms = max(1, int(round(target_ms - elapsed_ms)))

            while True:
                key = cv2.waitKey(0 if paused else wait_ms) & 0xFF
                if key in (ord("q"), 27):
                    return
                if key == ord(" "):
                    paused = not paused
                    continue
                if key in (ord("-"), ord("_"), ord("[")):
                    speed = max(0.05, round(speed * 0.5, 2))
                elif key in (ord("+"), ord("="), ord("]")):
                    speed = min(8.0, round(speed * 2.0, 2))
                if not paused:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        msg = f"Processed {frame_count} frames ({detected_frames} ball detections)."
        if output_path is not None:
            msg += f" Saved output to: {output_path}"
        print(msg)


def main() -> None:
    """Entry point for ball trajectory tracking."""
    args = parse_args()
    process_video(args)


if __name__ == "__main__":
    main()
