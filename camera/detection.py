import cv2
import depthai as pipeline_module  # Using depthai mapping safely
import depthai as dai
import numpy as np

# ====== CONFIGURATION ======
BLOB_PATH = "./blob/best_openvino_2022.1_6shave.blob"
CONFIDENCE_THRESHOLD = 0.25
# ===========================

def create_pipeline():
    # Start building the hardware pipeline graph
    pipeline = dai.Pipeline()

    # 1. Define sources and outputs
    cam_rgb = pipeline.create(dai.node.ColorCamera)
    detection_nn = pipeline.create(dai.node.YoloDetectionNetwork)
    
    xout_rgb = pipeline.create(dai.node.XLinkOut)
    xout_nn = pipeline.create(dai.node.XLinkOut)

    xout_rgb.setStreamName("rgb")
    xout_nn.setStreamName("nn")

    # 2. Camera Properties
    cam_rgb.setPreviewSize(640, 640)  # Must match the 640x640 blob input
    cam_rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    cam_rgb.setInterleaved(False)
    cam_rgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    cam_rgb.setFps(30)
    # cam_rgb.setPreviewKeepAspectRatio(False) # Prevents cropping, forces a full FOV squeeze

    # 3. Network Properties
    detection_nn.setBlobPath(BLOB_PATH)
    detection_nn.setConfidenceThreshold(CONFIDENCE_THRESHOLD)
    
    # YOLO specific adjustments for the Myriad VPU parser
    detection_nn.setNumClasses(1)
    detection_nn.setCoordinateSize(4)
    detection_nn.setIouThreshold(0.5)

    # 4. Link the nodes together
    # Send camera frame to the Neural Network AND to the user's screen
    cam_rgb.preview.link(detection_nn.input)
    cam_rgb.preview.link(xout_rgb.input)
    
    # Send Neural Network predictions back to the host computer
    detection_nn.out.link(xout_nn.input)

    return pipeline

def main():
    pipeline = create_pipeline()

    # Connect to device and start pipeline
    with dai.Device(pipeline) as device:
        print("OAK Device connected successfully. Launching live window...")

        # Output queues to grab frames/data from the OAK
        q_rgb = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        q_nn = device.getOutputQueue(name="nn", maxSize=4, blocking=False)

        while True:
            # Grab data packets
            in_rgb = q_rgb.get()
            in_nn = q_nn.get()

            if in_rgb is not None:
                # Convert the frame to an OpenCV usable matrix
                frame = in_rgb.getCvFrame()
                height, width = frame.shape[:2]

                if in_nn is not None:
                    # Parse detections out from the NN packet
                    detections = in_nn.detections
                    for detection in detections:
                        # Scale normalized coordinates (0 to 1) to actual pixel values
                        x1 = int(detection.xmin * width)
                        y1 = int(detection.ymin * height)
                        x2 = int(detection.xmax * width)
                        y2 = int(detection.ymax * height)

                        # Draw bounding box around the golf ball
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Add a text tag displaying confidence
                        label = f"Golf Ball: {detection.confidence*100:.1f}%"
                        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Render the screen
                cv2.imshow("ECE 148 Golf Ball Tracking", frame)

            # Hit 'q' key to cleanly exit the loop
            if cv2.waitKey(1) == ord('q'):
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()