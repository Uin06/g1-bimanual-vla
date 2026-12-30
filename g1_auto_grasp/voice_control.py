"""Cross-platform offline Chinese voice command listener & TTS speaker.

Backends:
  - Windows ("sapi"): Built-in System.Speech.Recognition (zh-CN) via persistent
    PowerShell subprocess with constrained Choices grammar — zero extra installs.
  - Linux/Ubuntu ("vosk"): sounddevice (16 kHz mono int16) + vosk
    KaldiRecognizer with grammar JSON (uses vosk-model-small-cn-0.22).
  - Disabled ("off"): Clean no-op fallback while keyboard controls stay active.

Usage:
  python voice_control.py --self-test
"""

import argparse
import json
import os
from pathlib import Path
import platform
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent

COMMAND_PHRASES: Dict[str, List[str]] = {
    "start_record": ["开始采集", "开始录制", "开始记录", "开始收集"],
    "stop_record": ["停止采集", "结束采集", "停止录制", "停止记录", "停止收集"],
    "pause": ["停止跟随", "暂停跟随", "取消跟随"],
    "resume": ["开始跟随", "继续跟随", "恢复跟随"],
    "home": ["回到原位", "回原位", "双机复位", "双臂复位", "机械臂复位"],
    "ready": ["预备位置", "起跑位置", "回到预备位", "准备姿势"],
    "left_open": ["左手张开"],
    "left_close": ["左手闭合"],
    "right_open": ["右手张开"],
    "right_close": ["右手闭合"],
    "leader_teach": ["主手松弛", "主手示教"],
    "micro_on": ["微调模式", "精细模式"],
    "micro_off": ["正常模式", "标准模式"],
    "lock_left": ["锁住左臂", "锁住左手", "固定左手", "固定左臂", "左手锁定"],
    "unlock_left": ["解锁左臂", "解锁左手", "释放左臂", "释放左手"],
    "zoom_toggle": ["放大视野", "还原视野"],
    "prealign": ["自动对准", "自动预对准", "开始对准", "视觉对准"],
    "quit": ["退出程序"],
}

ALL_PHRASES: List[str] = [p for phrases in COMMAND_PHRASES.values() for p in phrases]


def vosk_grammar(model) -> str:
    """Vosk expects space-separated vocabulary entries, even for Mandarin."""
    entries = []
    for phrase in ALL_PHRASES:
        if model.vosk_model_find_word(phrase) >= 0:
            entries.append(phrase)
            continue
        for i in range(len(phrase) - 1, 0, -1):
            left, right = phrase[:i], phrase[i:]
            if model.vosk_model_find_word(left) >= 0 and model.vosk_model_find_word(right) >= 0:
                entries.append(left + " " + right)
                break
        else:
            raise ValueError(f"Vosk model cannot represent command: {phrase}")
    return json.dumps(entries + ["[unk]"], ensure_ascii=False)

# Order longest/most-specific phrases first to avoid accidental substring shadowing.
_PHRASE_PAIRS: List[Tuple[str, str]] = sorted(
    ((phrase, cmd) for cmd, phrases in COMMAND_PHRASES.items() for phrase in phrases),
    key=lambda kv: len(kv[0]),
    reverse=True,
)


def normalize_voice_command(text: str) -> Optional[str]:
    """Map raw recognized Chinese text to a canonical command name, or None."""
    if not text:
        return None
    cleaned = "".join(str(text).split())
    for ch in ("，", "。", "！", "？", ",", ".", "!", "?", "；", ";", "：", ":"):
        cleaned = cleaned.replace(ch, "")
    if not cleaned:
        return None
    for phrase, cmd in _PHRASE_PAIRS:
        if phrase in cleaned:
            return cmd
    return None


def find_vosk_model(explicit: Optional[str] = None) -> Optional[Path]:
    """Locate offline Chinese Vosk model on disk."""
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_p = os.environ.get("VOSK_MODEL_PATH")
    if env_p:
        candidates.append(Path(env_p).expanduser())
    candidates.extend([
        SCRIPT_DIR / "models" / "vosk-model-small-cn-0.22",
        Path.home() / ".cache" / "vosk" / "vosk-model-small-cn-0.22",
        Path.home() / "vosk-model-small-cn-0.22",
    ])
    for c in candidates:
        if c.is_dir():
            return c
    return None


class VoiceSpeaker:
    """Non-blocking TTS queue thread with shared mute window to avoid mic self-trigger."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self.mute_until = 0.0
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._is_win = platform.system().lower().startswith("win")
        self._linux_cmd: Optional[List[str]] = None
        if not self._is_win:
            if shutil.which("espeak-ng"):
                self._linux_cmd = ["espeak-ng", "-v", "zh", "-s", "165"]
            elif shutil.which("spd-say"):
                self._linux_cmd = ["spd-say", "-l", "zh", "-w"]
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def say(self, text: str, mute_pad_s: float = 1.2) -> None:
        if not text:
            return
        print(f"[TTS] {text}", flush=True)
        if not self.enabled:
            return
        est_dur = max(1.0, len(text) * 0.22) + float(mute_pad_s)
        self.mute_until = max(self.mute_until, time.monotonic() + est_dur)
        self._q.put(str(text))

    def _speak_once(self, text: str) -> None:
        try:
            if self._is_win:
                safe = text.replace("'", "''")
                ps_script = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'zh*' } | Select-Object -First 1; "
                    "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
                    f"$s.Speak('{safe}')"
                )
                subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_script],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10.0,
                    check=False,
                )
            elif self._linux_cmd is not None:
                subprocess.run(
                    self._linux_cmd + [text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10.0,
                    check=False,
                )
        except Exception:
            pass

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            self._speak_once(item)
            self.mute_until = max(self.mute_until, time.monotonic() + 0.6)

    def close(self) -> None:
        if self._thread is not None:
            self._q.put(None)
            self._thread.join(timeout=2.0)
            self._thread = None


class VoiceListener:
    """Background voice command listener pushing (cmd, raw_text, confidence) tuples."""

    def __init__(
        self,
        backend: str = "auto",
        vosk_model: Optional[str] = None,
        speaker: Optional[VoiceSpeaker] = None,
        min_conf: float = 0.30,
        self_test_mode: bool = False,
        wav_file: Optional[str] = None,
    ):
        self.requested_backend = backend
        self.vosk_model_arg = vosk_model
        self.speaker = speaker
        self.min_conf = float(min_conf)
        self.self_test_mode = bool(self_test_mode)
        self.wav_file = str(wav_file) if wav_file else None

        self.events: "queue.Queue[Tuple[str, str, float]]" = queue.Queue()
        self.ready = threading.Event()
        self.failed_reason: Optional[str] = None
        self.active_backend: str = "off"
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._last_diag = 0.0

    def _resolve_backend(self) -> str:
        b = (self.requested_backend or "auto").lower()
        if b == "auto":
            return "sapi" if platform.system().lower().startswith("win") else "vosk"
        return b

    def start(self, wait_ready_s: float = 5.0) -> bool:
        b = self._resolve_backend()
        if b == "off":
            self.active_backend = "off"
            return False
        self.active_backend = b
        target = self._run_sapi if b == "sapi" else self._run_vosk
        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()
        self.ready.wait(timeout=wait_ready_s)
        if self.failed_reason:
            print(f"[voice] WARNING: {self.failed_reason} (keyboard controls stay active)", flush=True)
            return False
        return self.ready.is_set()

    def poll(self) -> Optional[Tuple[str, str, float]]:
        try:
            return self.events.get_nowait()
        except queue.Empty:
            return None

    def _muted(self) -> bool:
        return self.speaker is not None and time.monotonic() < self.speaker.mute_until

    def _diag(self, msg: str) -> None:
        now = time.monotonic()
        if now - self._last_diag >= 0.8:
            self._last_diag = now
            print(msg, flush=True)

    def _emit(self, raw_text: str, conf: float) -> None:
        if self._muted():
            self._diag(f"[voice] ignored '{raw_text}' (TTS muted)")
            return
        if conf < self.min_conf:
            self._diag(f"[voice] ignored '{raw_text}' (conf={conf:.2f} < {self.min_conf:.2f})")
            return
        cmd = normalize_voice_command(raw_text)
        if cmd is not None:
            self.events.put((cmd, raw_text, float(conf)))

    def _run_sapi(self) -> None:
        phrases_cs = ", ".join('"' + p.replace("\\", "\\\\").replace('"', '\\"') + '"' for p in ALL_PHRASES)
        wav_path_ps = ""
        if self.wav_file:
            wav_path_ps = self.wav_file.replace("'", "''")
        mode_str = "self_test" if self.self_test_mode else ("wav" if self.wav_file else "live")

        ps_template = r"""[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'
$src = @'
using System;
using System.Globalization;
using System.Linq;
using System.Speech.Recognition;
using System.Text;
using System.Threading;

public static class G1SapiRunner {
    private static string Esc(string s) {
        if (s == null) return "";
        return s.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\r", " ").Replace("\n", " ");
    }

    private static void Emit(string json) {
        Console.WriteLine(json);
        Console.Out.Flush();
    }

    public static int Run(string mode, string wavPath, string[] phrases) {
        Console.OutputEncoding = Encoding.UTF8;
        RecognizerInfo rec = SpeechRecognitionEngine.InstalledRecognizers()
            .FirstOrDefault(r => r.Culture != null && r.Culture.Name.StartsWith("zh", StringComparison.OrdinalIgnoreCase));
        if (rec == null) {
            Emit("{\"type\":\"error\",\"msg\":\"No zh-CN SAPI recognizer installed\"}");
            return 2;
        }
        using (var engine = new SpeechRecognitionEngine(rec.Id)) {
            var choices = new Choices(phrases);
            var gb = new GrammarBuilder();
            gb.Culture = rec.Culture;
            gb.Append(choices);
            engine.LoadGrammar(new Grammar(gb));
            engine.InitialSilenceTimeout = TimeSpan.Zero;
            engine.BabbleTimeout = TimeSpan.Zero;
            engine.EndSilenceTimeout = TimeSpan.FromMilliseconds(350);
            engine.EndSilenceTimeoutAmbiguous = TimeSpan.FromMilliseconds(450);

            string readyJson = "{\"type\":\"ready\",\"backend\":\"sapi\",\"culture\":\"" + Esc(rec.Culture.Name) + "\",\"name\":\"" + Esc(rec.Name) + "\"}";

            if (mode == "self_test") {
                Emit(readyJson);
                return 0;
            }

            var done = new ManualResetEventSlim(false);
            engine.SpeechRecognized += (s, e) => {
                if (e.Result != null) {
                    Emit("{\"type\":\"cmd\",\"text\":\"" + Esc(e.Result.Text) + "\",\"conf\":" + e.Result.Confidence.ToString("F3", CultureInfo.InvariantCulture) + "}");
                }
            };
            engine.SpeechRecognitionRejected += (s, e) => {
                if (e.Result != null && !String.IsNullOrEmpty(e.Result.Text)) {
                    Emit("{\"type\":\"rej\",\"text\":\"" + Esc(e.Result.Text) + "\",\"conf\":" + e.Result.Confidence.ToString("F3", CultureInfo.InvariantCulture) + "}");
                }
            };
            engine.RecognizeCompleted += (s, e) => {
                if (e.Error != null) {
                    Emit("{\"type\":\"error\",\"msg\":\"" + Esc(e.Error.Message) + "\"}");
                }
                done.Set();
            };

            try {
                if (mode == "wav") {
                    engine.SetInputToWaveFile(wavPath);
                } else {
                    engine.SetInputToDefaultAudioDevice();
                }
            } catch (Exception ex) {
                Emit("{\"type\":\"error\",\"msg\":\"" + Esc(ex.Message) + "\"}");
                return 3;
            }

            Emit(readyJson);
            engine.RecognizeAsync(RecognizeMode.Multiple);
            done.Wait();
            return 0;
        }
    }
}
'@
Add-Type -TypeDefinition $src -ReferencedAssemblies System.Speech
$phrases = [string[]]@(__PHRASES__)
$rc = [G1SapiRunner]::Run('__MODE__', '__WAV__', $phrases)
exit $rc
"""
        ps_code = (
            ps_template
            .replace("__PHRASES__", phrases_cs)
            .replace("__MODE__", mode_str)
            .replace("__WAV__", wav_path_ps)
        )
        ps_path: Optional[str] = None
        try:
            fd, ps_path = tempfile.mkstemp(prefix="g1_sapi_", suffix=".ps1")
            with os.fdopen(fd, "w", encoding="utf-8-sig") as f:
                f.write(ps_code)
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._stop.is_set():
                    break
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                typ = obj.get("type")
                if typ == "ready":
                    print(f"[voice] Ready: SAPI {obj.get('culture')} ({obj.get('name')}, async)", flush=True)
                    self.ready.set()
                    if self.self_test_mode:
                        return
                elif typ == "error":
                    self.failed_reason = str(obj.get("msg", "SAPI init error"))
                    self.ready.set()
                    return
                elif typ == "cmd":
                    self._emit(str(obj.get("text", "")), float(obj.get("conf", 0.0)))
                elif typ == "rej":
                    rej_txt = str(obj.get("text", ""))
                    rej_conf = float(obj.get("conf", 0.0))
                    if rej_txt and not self._muted():
                        self._diag(f"[voice] heard speech but low-conf/rejected: '{rej_txt}' (conf={rej_conf:.2f})")
            if not self.ready.is_set() and self._proc.stderr is not None:
                err_txt = (self._proc.stderr.read() or "").strip()
                if err_txt:
                    self.failed_reason = f"SAPI PowerShell error: {err_txt[:300]}"
        except Exception as e:
            self.failed_reason = f"SAPI backend exception: {e}"
            self.ready.set()
        finally:
            self._kill_proc()
            if ps_path and os.path.exists(ps_path):
                try:
                    os.remove(ps_path)
                except OSError:
                    pass
            if not self.ready.is_set():
                self.failed_reason = self.failed_reason or "SAPI exited before ready"
                self.ready.set()

    def _emit_vosk_result(self, result: dict) -> None:
        # The constrained decoder can combine words from unrelated commands.
        phrase = "".join(result.get("text", "").split())
        if phrase not in ALL_PHRASES:
            return
        words = result.get("result", [])
        confidence = min((word.get("conf", 0.0) for word in words), default=0.0)
        self._emit(phrase, confidence)

    def _run_vosk(self) -> None:
        try:
            import vosk
        except ImportError:
            self.failed_reason = "vosk not installed (run bash UBUNTU_SETUP_VOICE.sh)"
            self.ready.set()
            return
        model_dir = find_vosk_model(self.vosk_model_arg)
        if model_dir is None:
            self.failed_reason = "Chinese Vosk model not found (run bash UBUNTU_SETUP_VOICE.sh)"
            self.ready.set()
            return
        if not self.self_test_mode:
            try:
                import sounddevice as sd
            except ImportError:
                self.failed_reason = "sounddevice not installed (run bash UBUNTU_SETUP_VOICE.sh)"
                self.ready.set()
                return
        try:
            vosk.SetLogLevel(-1)
            model = vosk.Model(str(model_dir))
            grammar = vosk_grammar(model)
            rec = vosk.KaldiRecognizer(model, 16000, grammar)
            rec.SetWords(True)
            if self.self_test_mode:
                print(f"[voice] Ready: Vosk model {model_dir}", flush=True)
                self.ready.set()
                return
            audio_q: "queue.Queue[bytes]" = queue.Queue()

            def _cb(indata, frames, time_info, status):
                if not self._stop.is_set():
                    audio_q.put(bytes(indata))

            with sd.RawInputStream(samplerate=16000, blocksize=4000, dtype="int16", channels=1, callback=_cb):
                print(f"[voice] Ready: Vosk offline Chinese ({model_dir.name})", flush=True)
                self.ready.set()
                while not self._stop.is_set():
                    try:
                        chunk = audio_q.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    if rec.AcceptWaveform(chunk):
                        self._emit_vosk_result(json.loads(rec.Result() or "{}"))
        except Exception as e:
            self.failed_reason = f"Vosk backend exception: {e}"
            self.ready.set()

    def _kill_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

    def close(self) -> None:
        self._stop.set()
        self._kill_proc()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("auto", "sapi", "vosk", "off"), default="auto")
    p.add_argument("--vosk-model", default=None)
    p.add_argument("--self-test", action="store_true", help="Verify speech recognizer initializes cleanly and exit.")
    p.add_argument("--seconds", type=float, default=0.0, help="Listen duration for interactive voice test (0=Ctrl+C).")
    p.add_argument("--tts", action="store_true", help="Speak confirmation when a command is heard.")
    args = p.parse_args()

    speaker = VoiceSpeaker(enabled=args.tts and not args.self_test)
    listener = VoiceListener(
        backend=args.backend,
        vosk_model=args.vosk_model,
        speaker=speaker,
        self_test_mode=args.self_test,
    )
    try:
        ok = listener.start(wait_ready_s=8.0)
        if args.self_test:
            print(f"[voice] self-test result: ok={ok} backend={listener.active_backend} err={listener.failed_reason}")
            return 0 if ok else 1
        if not ok:
            return 1
        print("[voice] Listening for Chinese commands (Ctrl+C to stop): " + " / ".join(ALL_PHRASES[:8]) + " ...")
        t0 = time.perf_counter()
        while True:
            if args.seconds > 0 and (time.perf_counter() - t0) >= args.seconds:
                break
            ev = listener.poll()
            if ev is not None:
                cmd, raw, conf = ev
                print(f"[voice] CMD={cmd} raw='{raw}' conf={conf:.2f}", flush=True)
                if args.tts:
                    speaker.say(f"收到 {cmd}")
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        listener.close()
        speaker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
