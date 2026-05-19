import cv2
import depthai as pipeline_module  
import depthai as dai
import numpy as np

# ====== CONFIGURATION ======
BLOB_PATH = "./blob/best_openvino_2022.1_6shave.blob"
CONFIDENCE_THRESHOLD = 0.25
ALPHA = 0.75          # Lower = smoother, Higher = snappier
MAX_BALLS = 5         # Cap total detections to prevent noise saturation
DIST_THRESH = 80      # Max pixel distance to match a ball to its previous position
# ===========================

def create_pipeline():
    pipeline = dai.Pipeline()

    cam_rgb = pipeline.create(dai.node.ColorCamera)
    detection_nn = pipeline.create(dai.node.YoloDetectionNetwork)
    
    xout_rgb = pipeline.create(dai.node.XLinkOut)
    xout_nn = pipeline.create(dai.node.XLinkOut)

    xout_rgb.setStreamName("rgb")
    xout_nn.setStreamName("nn")

    cam_rgb.setPreviewSize(640, 640)  
    cam_rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    cam_rgb.setInterleaved(False)
    cam_rgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    cam_rgb.setFps(30)
    cam_rgb.setPreviewKeepAspectRatio(False) 

    detection_nn.setBlobPath(BLOB_PATH)
    detection_nn.setConfidenceThreshold(CONFIDENCE_THRESHOLD)
    detection_nn.setNumClasses(1)
    detection_nn.setCoordinateSize(4)
    detection_nn.setIouThreshold(0.5)

    cam_rgb.preview.link(detection_nn.input)
    cam_rgb.preview.link(xout_rgb.input)
    detection_nn.out.link(xout_nn.input)

    return pipeline

def main():
    pipeline = create_pipeline()

    # Dictionary updated to track confidence: 
    # { ball_id: [sm_x1, sm_y1, sm_x2, sm_y2, age, confidence] }
    tracked_balls = {}
    next_ball_id = 0

    with dai.Device(pipeline) as device:
        print("OAK Device connected successfully. Launching live window...")

        q_rgb = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        q_nn = device.getOutputQueue(name="nn", maxSize=4, blocking=False)

        while True:
            in_rgb = q_rgb.get()
            in_nn = q_nn.tryGet()

            if in_rgb is not None:
                frame = in_rgb.getCvFrame()
                height, width = frame.shape[:2]

                if in_nn is not None:
                    # Sort detections by confidence score and slice down to MAX_BALLS limit
                    raw_detections = sorted(in_nn.detections, key=lambda x: x.confidence, reverse=True)[:MAX_BALLS]
                    current_frame_matches = {}

                    for detection in raw_detections:
                        # Extract raw dimensions and confidence
                        rx1 = int(detection.xmin * width)
                        ry1 = int(detection.ymin * height)
                        rx2 = int(detection.xmax * width)
                        ry2 = int(detection.ymax * height)
                        conf = detection.confidence
                        
                        rcx, rcy = (rx1 + rx2) // 2, (ry1 + ry2) // 2 

                        matched_id = None
                        best_dist = DIST_THRESH

                        # Look through memory to match previous frames
                        for b_id, data in tracked_balls.items():
                            prev_cx = (data[0] + data[2]) // 2
                            prev_cy = (data[1] + data[3]) // 2
                            distance = np.hypot(rcx - prev_cx, rcy - prev_cy)

                            if distance < best_dist:
                                best_dist = distance
                                matched_id = b_id

                        # If no previous profile matches, assign a brand new ID
                        if matched_id is None:
                            matched_id = next_ball_id
                            next_ball_id += 1
                            current_frame_matches[matched_id] = [rx1, ry1, rx2, ry2, 0, conf]
                        else:
                            # Apply exponential smoothing to the matched object geometry
                            prev = tracked_balls[matched_id]
                            sm_x1 = int(ALPHA * rx1 + (1 - ALPHA) * prev[0])
                            sm_y1 = int(ALPHA * ry1 + (1 - ALPHA) * prev[1])
                            sm_x2 = int(ALPHA * rx2 + (1 - ALPHA) * prev[2])
                            sm_y2 = int(ALPHA * ry2 + (1 - ALPHA) * prev[3]) #  Fixed: rx2 changed back to ry2
                            # Smooth the confidence reading slightly too to prevent text flickering
                            sm_conf = ALPHA * conf + (1 - ALPHA) * prev[5]
                            current_frame_matches[matched_id] = [sm_x1, sm_y1, sm_x2, sm_y2, 0, sm_conf]

                    # Age tracking: drop track if missing for more than 5 frames
                    for b_id in list(tracked_balls.keys()):
                        if b_id not in current_frame_matches:
                            tracked_balls[b_id][4] += 1 
                            if tracked_balls[b_id][4] > 5: 
                                del tracked_balls[b_id]
                        else:
                            tracked_balls[b_id] = current_frame_matches[b_id]

                    # Update history dict
                    for b_id, data in current_frame_matches.items():
                        tracked_balls[b_id] = data

                # Draw all currently active tracked ball profiles onto your screen
                for b_id, data in tracked_balls.items():
                    x1, y1, x2, y2, _, conf = data
                    
                    # Paint the smoothed box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Format label to show "Ball ID: XX.X%"
                    label = f"Ball {b_id}: {conf * 100:.1f}%"
                    cv2.putText(frame, label, (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                cv2.imshow("ECE 148 Golf Ball Tracking", frame)

            if cv2.waitKey(1) == ord('q'):
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()