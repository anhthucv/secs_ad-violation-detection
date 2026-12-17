"""T13: chép lời video bằng PhoWhisper-small (faster-whisper, CTranslate2 fp16).

Audio được giải mã bằng PyAV (kèm sẵn thư viện ffmpeg), nên không cần cài ffmpeg.
"""
import av
import numpy as np
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000


def load(model, device="cuda", compute_type="float16"):
    """`model` là thư mục CTranslate2 hoặc tên repo HuggingFace đã ở định dạng CTranslate2."""
    return WhisperModel(str(model), device=device, compute_type=compute_type)


def decode_audio(path):
    """Audio mono 16 kHz dạng float32; mảng rỗng khi video không có tiếng.

    Thay cho faster_whisper.decode_audio: bản 1.2.1 gọi av.open(metadata_errors=...) mà PyAV >= 15 đã bỏ.
    """
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return np.zeros(0, np.float32)
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        frames = container.decode(audio=0)
        chunks = []
        while True:
            try:
                frame = next(frames)
            except StopIteration:
                break
            except av.error.InvalidDataError:  # bỏ khung hỏng như faster-whisper, giữ phần còn lại
                continue
            chunks += [out.to_ndarray() for out in resampler.resample(frame)]
        chunks += [out.to_ndarray() for out in resampler.resample(None)]
    if not chunks:
        return np.zeros(0, np.float32)
    return np.concatenate(chunks, axis=None).astype(np.float32) / 32768.0


def transcribe(model, path):
    """Trả về (transcript_text, số giây audio). VAD bỏ đoạn chỉ có nhạc nền hoặc im lặng."""
    audio = decode_audio(path)
    if not audio.size:
        return "", 0.0
    segments, info = model.transcribe(audio, language="vi", beam_size=5, vad_filter=True)
    return " ".join(segment.text.strip() for segment in segments).strip(), info.duration
