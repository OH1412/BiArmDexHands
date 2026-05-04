#!/usr/bin/env python3

import argparse
import sys
import os
import cv2
import numpy as np
from apriltag import apriltag

def parse_expected_detection(line):
    """
    Parse expected detection results from a line in the data file.
    Format: ID, (x1 y1), (x2 y2), (x3 y3), (x4 y4)
    """
    try:
        parts = line.strip().split(',')
        if len(parts) != 5:
            return None, None

        tag_id = int(parts[0].strip())
        
        corners = []
        for i in range(1, 5):
            corner_str = parts[i].strip().strip('()')
            x, y = map(float, corner_str.split())
            corners.append([x, y])
        
        return tag_id, np.array(corners)
    except (ValueError, IndexError):
        return None, None

def main():
    parser = argparse.ArgumentParser(description="AprilTag pose estimation test")
    parser.add_argument("image_path", nargs="?", default=None, help="Path to the input image")
    parser.add_argument("expected_data_path", nargs="?", default=None, help="Path to the expected detection data file")
    parser.add_argument("--camera", type=int, default=None, help="Camera ID to use instead of an image file")
    parser.add_argument("--realsense", action="store_true", help="Use RealSense camera instead of OpenCV capture")
    parser.add_argument("--rs-width", type=int, default=640, help="RealSense color width")
    parser.add_argument("--rs-height", type=int, default=480, help="RealSense color height")
    parser.add_argument("--rs-fps", type=int, default=30, help="RealSense color frame rate")
    parser.add_argument("--family", default="tagStandard41h12", help="AprilTag family name")
    parser.add_argument("--tagsize", type=float, default=0.0263, help="Tag size in meters")
    parser.add_argument("--fx", type=float, default=910.9453735351562, help="Camera focal length fx")
    parser.add_argument("--fy", type=float, default=911.0487060546875, help="Camera focal length fy")
    parser.add_argument("--cx", type=float, default=None, help="Camera principal point cx")
    parser.add_argument("--cy", type=float, default=None, help="Camera principal point cy")
    parser.add_argument("--decimate", type=float, default=1.0, help="Detector decimation factor")
    parser.add_argument("--threads", type=int, default=4, help="Number of detector threads")
    parser.add_argument("--refine-edges", action="store_true", help="Enable edge refinement")
    parser.add_argument("--show", action="store_true", help="Display camera frames with detections")
    args = parser.parse_args()

    if not args.realsense and args.camera is None and args.image_path is None:
        parser.error("Either image_path, --camera, or --realsense must be provided.")

    if args.realsense:
        print("Using RealSense camera")
    elif args.camera is not None:
        print(f"Using camera ID: {args.camera}")
    else:
        print(f"Testing tag pose estimation with image: {args.image_path}")
        if args.expected_data_path:
            print(f"Expected data file: {args.expected_data_path}")

    print(f"Tag family: {args.family}, tag size: {args.tagsize} m")

    detector = apriltag(args.family,
                        threads=args.threads,
                        decimate=args.decimate,
                        refine_edges=args.refine_edges)

    def estimate_pose(det, frame_width, frame_height):
        tagsize = args.tagsize
        fx = args.fx
        fy = args.fy
        cx = args.cx if args.cx is not None else frame_width / 2.0
        cy = args.cy if args.cy is not None else frame_height / 2.0
        return detector.estimate_tag_pose(det, tagsize, fx, fy, cx, cy)

    def get_detection_corners(det):
        corners = None
        if isinstance(det, dict):
            corners = det.get('lb-rb-rt-lt')
            if corners is None:
                corners = det.get('corners')
        if corners is None:
            try:
                corners = det['lb-rb-rt-lt']
            except Exception:
                corners = None
        return corners

    def get_detection_center(det):
        if isinstance(det, dict):
            center = det.get('center')
            if center is not None:
                return center
        try:
            return det['center']
        except Exception:
            return None

    if args.realsense:
        import pyrealsense2 as rs

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, args.rs_width, args.rs_height, rs.format.bgr8, args.rs_fps)
        profile = pipeline.start(config)
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intrinsics = color_profile.get_intrinsics()
        print(f"RealSense intrinsics: fx={intrinsics.fx}, fy={intrinsics.fy}, cx={intrinsics.ppx}, cy={intrinsics.ppy}")

        try:
            while True:
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                if not color_frame:
                    print("Failed to get color frame from RealSense")
                    continue

                frame = np.asanyarray(color_frame.get_data())
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detections = detector.detect(gray)
                print(f"Frame: {len(detections)} detections")

                for i, det in enumerate(detections):
                    print(f"Processing detection {i}: tag ID {det['id']}")
                    try:
                        pose = detector.estimate_tag_pose(det, args.tagsize, intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy)
                        t = pose['t']
                        err = pose['error']
                        print(f"  Estimated pose for tag {det['id']}: ")
                        print(f"    Translation: [{t[0][0]:f}, {t[1][0]:f}, {t[2][0]:f}]")
                        print(f"    Reprojection error: {err:f}")
                    except Exception as e:
                        print(f"  Pose estimation failed for tag {det['id']}: {e}")

                    if args.show:
                        corners = get_detection_corners(det)
                        if corners is not None:
                            for j in range(4):
                                pt1 = (int(corners[j][0]), int(corners[j][1]))
                                pt2 = (int(corners[(j+1) % 4][0]), int(corners[(j+1) % 4][1]))
                                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
                        center = get_detection_center(det)
                        if center is not None:
                            cv2.putText(frame, str(det['id']), (int(center[0]), int(center[1])), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                if args.show:
                    cv2.imshow('AprilTag RealSense', frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
        finally:
            pipeline.stop()
            if args.show:
                cv2.destroyAllWindows()
        return 0

    if args.camera is not None:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print(f"Failed to open camera {args.camera}")
            return 1

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = detector.detect(gray)
            print(f"Frame: {len(detections)} detections")

            for i, det in enumerate(detections):
                print(f"Processing detection {i}: tag ID {det['id']}")
                try:
                    pose = estimate_pose(det, frame.shape[1], frame.shape[0])
                    t = pose['t']
                    err = pose['error']
                    print(f"  Estimated pose for tag {det['id']}: ")
                    print(f"    Translation: [{t[0][0]:f}, {t[1][0]:f}, {t[2][0]:f}]")
                    print(f"    Reprojection error: {err:f}")
                except Exception as e:
                    print(f"  Pose estimation failed for tag {det['id']}: {e}")

                if args.show:
                    corners = get_detection_corners(det)
                    if corners is not None:
                        for j in range(4):
                            pt1 = (int(corners[j][0]), int(corners[j][1]))
                            pt2 = (int(corners[(j+1) % 4][0]), int(corners[(j+1) % 4][1]))
                            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
                    center = get_detection_center(det)
                    if center is not None:
                        cv2.putText(frame, str(det['id']), (int(center[0]), int(center[1])), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            if args.show:
                cv2.imshow('AprilTag Camera', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        cap.release()
        if args.show:
            cv2.destroyAllWindows()
        return 0

    image = cv2.imread(args.image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Failed to load image: {args.image_path}")
        return 1

    detections = detector.detect(image)

    if args.expected_data_path is not None:
        try:
            with open(args.expected_data_path, 'r') as expected_file:
                expected_lines = expected_file.readlines()
        except FileNotFoundError:
            print(f"Failed to open expected data file: {args.expected_data_path}")
            return 1

    print(f"Found {len(detections)} detections in image")

    num_detections = len(detections)
    pose_estimation_success = 0

    for i, det in enumerate(detections):
        print(f"Processing detection {i}: tag ID {det['id']}")
        try:
            pose = estimate_pose(det, image.shape[1], image.shape[0])
            R = pose['R']
            t = pose['t']
            err = pose['error']
            print(f"  Estimated pose for tag {det['id']}:" )
            print(f"    Translation: [{t[0][0]:f}, {t[1][0]:f}, {t[2][0]:f}]")
            print(f"    Rotation matrix:")
            print(f"      [{R[0,0]:f}, {R[0,1]:f}, {R[0,2]:f}]")
            print(f"      [{R[1,0]:f}, {R[1,1]:f}, {R[1,2]:f}]")
            print(f"      [{R[2,0]:f}, {R[2,1]:f}, {R[2,2]:f}]")
            print(f"    Reprojection error: {err:f}")
            if err < 1.0:
                pose_estimation_success += 1
        except Exception as e:
            print(f"  Pose estimation failed for tag {det['id']}: {e}")

    print(f"\nPose estimation test results:")
    print(f"  Successful pose estimations: {pose_estimation_success}/{num_detections}")
    if pose_estimation_success == num_detections and num_detections > 0:
        print("  All pose estimations successful!")
    elif num_detections > 0:
        print("  Some pose estimations failed.")
    else:
        print("  No detections found in image.")
    return 0 if (pose_estimation_success == num_detections and num_detections > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
