import { useCallback, useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import { computeHandVelocity, type HandLandmarks } from "../core/features";

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export interface FrameData {
  landmarks: HandLandmarks | null;
  velocity: number;
  timestampMs: number;
  detectMs: number;
}

export interface UseHandTrackerReturn {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  isCameraActive: boolean;
  isModelLoading: boolean;
  error: string | null;
  fps: number;
  landmarkerMs: number;
  startCamera: () => Promise<void>;
  stopCamera: () => void;
}

export function useHandTracker(
  onFrame: (frame: FrameData) => void,
  highlightJointsRef?: React.RefObject<number[]>
): UseHandTrackerReturn {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const prevLandmarksRef = useRef<HandLandmarks | null>(null);
  const onFrameRef = useRef(onFrame);
  onFrameRef.current = onFrame;

  const [isCameraActive, setIsCameraActive] = useState(false);
  const [isModelLoading, setIsModelLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [landmarkerMs, setLandmarkerMs] = useState(0);
  const emaDetectMsRef = useRef(0);

  const ensureLandmarker = useCallback(async () => {
    if (landmarkerRef.current) return landmarkerRef.current;
    setIsModelLoading(true);
    try {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/wasm"
      );
      const landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.55,
      });
      landmarkerRef.current = landmarker;
      return landmarker;
    } finally {
      setIsModelLoading(false);
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    prevLandmarksRef.current = null;
    emaDetectMsRef.current = 0;
    setIsCameraActive(false);
    setFps(0);
    setLandmarkerMs(0);
  }, []);

  const startCamera = useCallback(async () => {
    setError(null);
    try {
      const landmarker = await ensureLandmarker();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) return;
      video.srcObject = stream;
      await video.play();
      setIsCameraActive(true);

      let lastVideoTime = -1;
      let frameCount = 0;
      let lastFpsTick = performance.now();

      const loop = () => {
        if (!videoRef.current || !streamRef.current) return;
        const v = videoRef.current;
        const canvas = canvasRef.current;
        const now = performance.now();

        if (v.readyState >= 2 && v.currentTime !== lastVideoTime) {
          lastVideoTime = v.currentTime;
          const t0 = performance.now();
          const res = landmarker.detectForVideo(v, now);
          const detectMs = performance.now() - t0;
          emaDetectMsRef.current =
            emaDetectMsRef.current === 0
              ? detectMs
              : 0.2 * detectMs + 0.8 * emaDetectMsRef.current;

          if (canvas) {
            if (canvas.width !== v.videoWidth || canvas.height !== v.videoHeight) {
              canvas.width = v.videoWidth;
              canvas.height = v.videoHeight;
            }
            const ctx = canvas.getContext("2d");
            if (ctx) {
              ctx.clearRect(0, 0, canvas.width, canvas.height);
              if (res.landmarks && res.landmarks.length > 0) {
                const lms = res.landmarks[0];
                ctx.strokeStyle = "rgba(250, 250, 248, 0.85)";
                ctx.lineWidth = 2;
                for (const [a, b] of HAND_CONNECTIONS) {
                  ctx.beginPath();
                  ctx.moveTo(lms[a].x * canvas.width, lms[a].y * canvas.height);
                  ctx.lineTo(lms[b].x * canvas.width, lms[b].y * canvas.height);
                  ctx.stroke();
                }
                const highlighted = new Set(highlightJointsRef?.current ?? []);
                for (let i = 0; i < lms.length; i++) {
                  const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
                  const isDeviant = highlighted.has(i);
                  const cx = lms[i].x * canvas.width;
                  const cy = lms[i].y * canvas.height;

                  if (isDeviant) {
                    ctx.strokeStyle = "#e1560d";
                    ctx.lineWidth = 2.5;
                    ctx.beginPath();
                    ctx.arc(cx, cy, 11, 0, Math.PI * 2);
                    ctx.stroke();
                  }

                  ctx.fillStyle = isDeviant || isTip ? "#e1560d" : "#fafaf8";
                  ctx.beginPath();
                  ctx.arc(cx, cy, isDeviant ? 5.5 : isTip ? 5 : 3.5, 0, Math.PI * 2);
                  ctx.fill();
                }
              }
            }
          }

          if (res.landmarks && res.landmarks.length > 0) {
            const raw: HandLandmarks = res.landmarks[0].map((p) => [p.x, p.y, p.z]);
            const velocity = computeHandVelocity(prevLandmarksRef.current, raw);
            prevLandmarksRef.current = raw;
            onFrameRef.current({ landmarks: raw, velocity, timestampMs: now, detectMs });
          } else {
            prevLandmarksRef.current = null;
            onFrameRef.current({ landmarks: null, velocity: 0, timestampMs: now, detectMs });
          }

          frameCount++;
          if (now - lastFpsTick >= 1000) {
            setFps(Math.round((frameCount * 1000) / (now - lastFpsTick)));
            setLandmarkerMs(Math.round(emaDetectMsRef.current * 10) / 10);
            frameCount = 0;
            lastFpsTick = now;
          }
        }

        rafRef.current = requestAnimationFrame(loop);
      };

      rafRef.current = requestAnimationFrame(loop);
    } catch (e) {
      const msg = e instanceof Error ? e.message : "웹캠 또는 MediaPipe 초기화에 실패했습니다.";
      setError(msg);
      stopCamera();
    }
  }, [ensureLandmarker, stopCamera]);

  useEffect(() => {
    return () => {
      stopCamera();
      landmarkerRef.current?.close();
    };
  }, [stopCamera]);

  return {
    videoRef,
    canvasRef,
    isCameraActive,
    isModelLoading,
    error,
    fps,
    landmarkerMs,
    startCamera,
    stopCamera,
  };
}
