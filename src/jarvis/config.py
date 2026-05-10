from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return [part.strip() for part in raw.split(",") if part.strip()]


def _resolve_path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return ROOT_DIR / candidate


@dataclass(slots=True)
class JarvisSettings:
    app_name: str = "Jarvis OS"
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8787
    log_level: str = "INFO"
    default_session_id: str = "boss"
    allow_desktop_automation: bool = False
    local_only_mode: bool = False
    default_provider: str = "mock"
    fallback_providers: list[str] = field(
        default_factory=lambda: ["groq", "openai", "gemini", "claude", "ollama", "mock"]
    )
    wake_words: list[str] = field(
        default_factory=lambda: ["hello jarvis", "hey jarvis", "jarvis", "time to work jarvis"]
    )
    voice_auto_start: bool = False
    voice_sample_rate: int = 16000
    voice_block_ms: int = 30
    voice_silence_ms: int = 900
    voice_energy_threshold: float = 0.015
    voice_max_phrase_seconds: float = 10.0
    voice_command_timeout_seconds: float = 8.0
    voice_followup_timeout_seconds: float = 10.0
    voice_max_followup_turns: int = 2
    voice_noise_calibration_seconds: float = 0.6
    whisper_model: str = "base"
    whisper_device: str = "auto"
    whisper_compute_type: str = "int8"
    preferred_voice_name: str | None = None
    speech_rate: int = 175
    speech_volume: float = 1.0
    workspace_root: Path = field(default_factory=lambda: ROOT_DIR.parent)
    storage_dir: Path = field(default_factory=lambda: ROOT_DIR / "data")
    memory_file: Path = field(default_factory=lambda: ROOT_DIR / "data" / "memory.json")
    plugin_dir: Path = field(default_factory=lambda: ROOT_DIR / "plugins")
    ui_dir: Path = field(default_factory=lambda: ROOT_DIR / "src" / "jarvis" / "ui" / "assets")
    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.1-8b-instant"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-3-5-sonnet-latest"
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    ollama_model: str = "llama3.1"

    def ensure_directories(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.plugin_dir.mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "models").mkdir(parents=True, exist_ok=True)

    def redacted_dict(self) -> dict[str, object]:
        data = asdict(self)
        for key in ("openai_api_key", "groq_api_key", "gemini_api_key", "anthropic_api_key"):
            if data.get(key):
                data[key] = "***REDACTED***"
        return data


def load_settings() -> JarvisSettings:
    settings = JarvisSettings(
        environment=os.getenv("JARVIS_ENV", "development"),
        host=os.getenv("JARVIS_HOST", "127.0.0.1"),
        port=int(os.getenv("JARVIS_PORT", "8787")),
        log_level=os.getenv("JARVIS_LOG_LEVEL", "INFO"),
        default_session_id=os.getenv("JARVIS_DEFAULT_SESSION_ID", "boss"),
        allow_desktop_automation=_env_bool("JARVIS_ALLOW_AUTOMATION", False),
        local_only_mode=_env_bool("JARVIS_LOCAL_ONLY_MODE", False),
        default_provider=os.getenv("JARVIS_DEFAULT_PROVIDER", "mock"),
        fallback_providers=_env_list(
            "JARVIS_FALLBACK_PROVIDERS",
            ["groq", "openai", "gemini", "claude", "ollama", "mock"],
        ),
        wake_words=_env_list("JARVIS_WAKE_WORDS", ["hello jarvis", "hey jarvis", "jarvis", "time to work jarvis"]),
        voice_auto_start=_env_bool("JARVIS_VOICE_AUTO_START", False),
        voice_sample_rate=int(os.getenv("JARVIS_VOICE_SAMPLE_RATE", "16000")),
        voice_block_ms=int(os.getenv("JARVIS_VOICE_BLOCK_MS", "30")),
        voice_silence_ms=int(os.getenv("JARVIS_VOICE_SILENCE_MS", "900")),
        voice_energy_threshold=float(os.getenv("JARVIS_VOICE_ENERGY_THRESHOLD", "0.015")),
        voice_max_phrase_seconds=float(os.getenv("JARVIS_VOICE_MAX_PHRASE_SECONDS", "10")),
        voice_command_timeout_seconds=float(os.getenv("JARVIS_VOICE_COMMAND_TIMEOUT_SECONDS", "8")),
        voice_followup_timeout_seconds=float(os.getenv("JARVIS_VOICE_FOLLOWUP_TIMEOUT_SECONDS", "10")),
        voice_max_followup_turns=int(os.getenv("JARVIS_VOICE_MAX_FOLLOWUP_TURNS", "2")),
        voice_noise_calibration_seconds=float(os.getenv("JARVIS_VOICE_NOISE_CALIBRATION_SECONDS", "0.6")),
        whisper_model=os.getenv("JARVIS_WHISPER_MODEL", "base"),
        whisper_device=os.getenv("JARVIS_WHISPER_DEVICE", "auto"),
        whisper_compute_type=os.getenv("JARVIS_WHISPER_COMPUTE_TYPE", "int8"),
        preferred_voice_name=os.getenv("JARVIS_PREFERRED_VOICE_NAME") or None,
        speech_rate=int(os.getenv("JARVIS_SPEECH_RATE", "175")),
        speech_volume=float(os.getenv("JARVIS_SPEECH_VOLUME", "1.0")),
        workspace_root=_resolve_path(os.getenv("JARVIS_WORKSPACE_ROOT"), ROOT_DIR.parent),
        storage_dir=_resolve_path(os.getenv("JARVIS_STORAGE_DIR"), ROOT_DIR / "data"),
        memory_file=_resolve_path(os.getenv("JARVIS_MEMORY_FILE"), ROOT_DIR / "data" / "memory.json"),
        plugin_dir=_resolve_path(os.getenv("JARVIS_PLUGIN_DIR"), ROOT_DIR / "plugins"),
        ui_dir=ROOT_DIR / "src" / "jarvis" / "ui" / "assets",
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1"),
    )
    settings.ensure_directories()
    return settings
