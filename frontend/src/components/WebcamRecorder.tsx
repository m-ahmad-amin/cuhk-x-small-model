import { useEffect, useRef, useState } from "react";
import { Camera, Loader2, Square, VideoOff } from "lucide-react";

interface WebcamRecorderProps {
  disabled?: boolean;
  onRecorded: (file: File) => void;
}

export function WebcamRecorder({ disabled, onRecorded }: WebcamRecorderProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const timerRef = useRef<number | null>(null);

  const [cameraReady, setCameraReady] = useState(false);
  const [recording, setRecording] = useState(false);
  const [secondsLeft, setSecondsLeft] = useState(5);
  const [error, setError] = useState<string | null>(null);

  const stopCamera = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraReady(false);
    setRecording(false);
    setSecondsLeft(5);
  };

  useEffect(() => {
    return () => stopCamera();
  }, []);

  const startCamera = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setCameraReady(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Camera permission denied or unavailable.");
    }
  };

  const recordFiveSeconds = () => {
    const stream = streamRef.current;
    if (!stream || recording) return;

    setError(null);
    const chunks: BlobPart[] = [];
    const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp8")
      ? "video/webm;codecs=vp8"
      : "video/webm";

    const recorder = new MediaRecorder(stream, { mimeType });
    recorderRef.current = recorder;

    recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunks.push(e.data);
    };

    recorder.onstop = () => {
      const blob = new Blob(chunks, { type: "video/webm" });
      const file = new File([blob], "webcam-5s-test.webm", { type: "video/webm" });
      stopCamera();
      onRecorded(file);
    };

    recorder.start(250);
    setRecording(true);
    setSecondsLeft(5);

    let remaining = 5;
    timerRef.current = window.setInterval(() => {
      remaining -= 1;
      setSecondsLeft(remaining);
      if (remaining <= 0) {
        if (timerRef.current !== null) {
          window.clearInterval(timerRef.current);
          timerRef.current = null;
        }
        if (recorderRef.current && recorderRef.current.state !== "inactive") {
          recorderRef.current.stop();
        }
      }
    }, 1000);
  };

  return (
    <div className="space-y-3">
      <div className="relative aspect-video w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-100">
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          className={`h-full w-full object-cover ${cameraReady ? "block" : "hidden"}`}
        />
        {!cameraReady && (
          <div className="flex h-full flex-col items-center justify-center px-4 text-center">
            <VideoOff className="mb-2 h-6 w-6 text-slate-400" />
            <p className="text-xs font-medium text-slate-600">Camera is off</p>
            <p className="mt-1 text-[11px] text-slate-500">
              Turns off automatically after a 5-second test clip.
            </p>
          </div>
        )}
        {recording && (
          <div className="absolute top-2.5 right-2.5 flex items-center gap-1.5 rounded-full bg-rose-600 px-2.5 py-1 text-xs font-medium text-white shadow-sm">
            <span className="h-2 w-2 animate-pulse rounded-full bg-white" />
            Recording · {secondsLeft}s
          </div>
        )}
      </div>

      {error && (
        <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
          {error}
        </p>
      )}

      <div className="flex gap-2">
        {!cameraReady ? (
          <button
            type="button"
            disabled={disabled}
            onClick={startCamera}
            className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50"
          >
            <Camera className="h-3.5 w-3.5" />
            Enable Camera for 5s Test
          </button>
        ) : (
          <>
            <button
              type="button"
              disabled={disabled || recording}
              onClick={recordFiveSeconds}
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-slate-900 px-3 py-2 text-xs font-medium text-white transition hover:bg-slate-800 disabled:opacity-60"
            >
              {recording ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Recording ({secondsLeft}s)...
                </>
              ) : (
                <>
                  <Square className="h-3.5 w-3.5 fill-current" />
                  Record 5s Clip
                </>
              )}
            </button>
            <button
              type="button"
              disabled={recording}
              onClick={stopCamera}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:opacity-50"
            >
              Cancel
            </button>
          </>
        )}
      </div>

      <p className="text-[11px] leading-relaxed text-slate-500">
        Your 5s clip is converted to a blurred silhouette sequence for inference and immediately discarded.
      </p>
    </div>
  );
}
