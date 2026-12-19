"""Central configuration loader for JARVIS."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


def _resolve_root_dir() -> Path:
    env_root = os.getenv("JARVIS_ROOT_DIR", "").strip()
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for anc in here.parents:
        if (anc / "hud").is_dir() and (anc / "chrome-extension").is_dir():
            return anc
    return here.parents[4]


ROOT_DIR = _resolve_root_dir()
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "jarvis.db"
PROFILE_PATH = DATA_DIR / "USER_PROFILE.md"
BROWSER_PROFILE_DIR = DATA_DIR / "browser-profile"
UPLOADS_DIR = DATA_DIR / "uploads"
CUSTOM_SKILLS_DIR = DATA_DIR / "custom_skills"
MCP_CONFIG_PATH = DATA_DIR / "mcp_servers.json"
MEETINGS_DIR = DATA_DIR / "transcripts"
VOICE_CACHE_DIR = DATA_DIR / "voice_cache"
GOOGLE_CREDS_PATH = ROOT_DIR / "credentials.json"
GOOGLE_TOKEN_PATH = DATA_DIR / "google_token.json"
STARTUP_VBS_PATH = (
    Path(os.environ.get("APPDATA", str(Path.home())))
    / r"Microsoft\Windows\Start Menu\Programs\Startup\JARVIS-AutoStart.vbs"
)

load_dotenv(ROOT_DIR / ".env", override=False)


def _safe_int(raw: str | None, default: int) -> int:
    try:
        return (
            int(str(raw).strip()) if raw is not None and str(raw).strip() else default
        )
    except (TypeError, ValueError):
        return default


def _safe_float(raw: str | None, default: float) -> float:
    try:
        return (
            float(str(raw).strip()) if raw is not None and str(raw).strip() else default
        )
    except (TypeError, ValueError):
        return default


class RuntimeSettings(BaseModel):
    """Mutable runtime settings controllable from HUD & Tray."""

    dnd_enabled: bool = False
    tts_enabled: bool = Field(
        default_factory=lambda: os.getenv("TTS_ENABLED", "true").lower() == "true"
    )
    wake_word_enabled: bool = Field(
        default_factory=lambda: os.getenv("WAKE_WORD_ENABLED", "true").lower() == "true"
    )
    wake_chime_enabled: bool = Field(
        default_factory=lambda: (
            os.getenv("WAKE_CHIME_ENABLED", "true").lower() == "true"
        )
    )
    auto_duck_audio: bool = Field(
        default_factory=lambda: os.getenv("AUTO_DUCK_AUDIO", "true").lower() == "true"
    )
    hud_opacity: int = Field(
        default_factory=lambda: max(
            70, min(100, _safe_int(os.getenv("HUD_OPACITY"), 94))
        )
    )
    edge_halo_enabled: bool = Field(
        default_factory=lambda: (
            os.getenv("EDGE_HALO_ENABLED", "false").lower() == "true"
        )
    )
    ui_sound_enabled: bool = Field(
        default_factory=lambda: os.getenv("UI_SOUND_ENABLED", "true").lower() == "true"
    )
    hud_theme: str = Field(
        default_factory=lambda: (
            os.getenv("HUD_THEME", "cyber").strip().lower() or "cyber"
        )
    )
    hold_key_enabled: bool = Field(
        default_factory=lambda: os.getenv("HOLD_KEY_ENABLED", "true").lower() == "true"
    )
    ambient_autohide: bool = Field(
        default_factory=lambda: os.getenv("AMBIENT_AUTOHIDE", "true").lower() == "true"
    )
    ambient_sleep_seconds: float = Field(
        default_factory=lambda: max(
            5.0, min(120.0, _safe_float(os.getenv("AMBIENT_SLEEP_SECONDS"), 13.5))
        )
    )
    obsidian_vault_path: str = Field(
        default_factory=lambda: os.getenv("OBSIDIAN_VAULT_PATH", "").strip()
    )
    keep_awake_enabled: bool = False
    offline_mode: bool = False
    live_copilot_active: bool = False
    eco_unlimited_mode: bool = Field(
        default_factory=lambda: (
            os.getenv("ECO_UNLIMITED_MODE", "false").lower() == "true"
        )
    )


class JarvisConfig(BaseModel):
    """Static + environment configuration."""

    gemini_api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip()
    )
    groq_api_key: str = Field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip()
    )
    openai_api_key: str = Field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip()
    )
    openrouter_api_key: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "").strip()
    )
    cerebras_api_key: str = Field(
        default_factory=lambda: os.getenv("CEREBRAS_API_KEY", "").strip()
    )
    nvidia_api_key: str = Field(
        default_factory=lambda: os.getenv("NVIDIA_API_KEY", "").strip()
    )
    free_llm_base_url: str = Field(
        default_factory=lambda: os.getenv("FREE_LLM_BASE_URL", "").strip()
    )

    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv(
            "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
        ).strip()
    )
    ollama_model: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()
    )
    local_llm_base_url: str = Field(
        default_factory=lambda: os.getenv("LOCAL_LLM_BASE_URL", "").strip()
    )
    local_llm_model: str = Field(
        default_factory=lambda: os.getenv("LOCAL_LLM_MODEL", "").strip()
    )
    local_llm_api_key: str = Field(
        default_factory=lambda: os.getenv("LOCAL_LLM_API_KEY", "").strip()
    )

    llm_provider: str = Field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").strip().lower()
    )
    agent_mode: str = Field(
        default_factory=lambda: (
            os.getenv("AGENT_MODE", "jarvis_desktop").strip() or "jarvis_desktop"
        )
    )
    gemini_model: str = Field(
        default_factory=lambda: os.getenv(
            "GEMINI_MODEL", "gemini-3.5-flash-lite"
        ).strip()
    )
    groq_model: str = Field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    )
    openai_model: str = Field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    )
    openrouter_model: str = Field(
        default_factory=lambda: os.getenv(
            "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
        ).strip()
    )
    cerebras_model: str = Field(
        default_factory=lambda: os.getenv("CEREBRAS_MODEL", "llama-3.3-70b").strip()
    )
    nvidia_model: str = Field(
        default_factory=lambda: os.getenv(
            "NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
        ).strip()
    )

    tts_provider: str = Field(
        default_factory=lambda: os.getenv("TTS_PROVIDER", "winrt").strip().lower()
    )
    tts_voice: str = Field(
        default_factory=lambda: os.getenv("TTS_VOICE", "en-GB-RyanNeural").strip()
    )
    tts_rate: str = Field(default_factory=lambda: os.getenv("TTS_RATE", "+15%").strip())
    default_browser: str = Field(
        default_factory=lambda: os.getenv("DEFAULT_BROWSER", "chrome").strip().lower()
    )
    chrome_profile_directory: str = Field(
        default_factory=lambda: os.getenv("CHROME_PROFILE_DIRECTORY", "").strip()
    )
    chrome_profile_name: str = Field(
        default_factory=lambda: os.getenv("CHROME_PROFILE_NAME", "").strip()
    )
    followup_window_seconds: float = Field(
        default_factory=lambda: _safe_float(os.getenv("FOLLOWUP_WINDOW_SECONDS"), 4.5)
    )

    wake_word_model: str = Field(
        default_factory=lambda: os.getenv("WAKE_WORD_MODEL", "hey_jarvis").strip()
    )
    wake_word_threshold: float = Field(
        default_factory=lambda: _safe_float(os.getenv("WAKE_WORD_THRESHOLD"), 0.38)
    )
    smart_trigger_key: str = Field(
        default_factory=lambda: (
            os.getenv("SMART_TRIGGER_KEY", "right_alt").strip().lower()
        )
    )
    cursor_pacing: str = Field(
        default_factory=lambda: (
            v
            if (v := os.getenv("CURSOR_PACING", "balanced").strip().lower())
            in ("deliberate", "balanced", "fast")
            else "balanced"
        )
    )
    early_stt_mode: str = Field(
        default_factory=lambda: (
            v
            if (v := os.getenv("EARLY_STT_MODE", "auto").strip().lower())
            in ("auto", "on", "off")
            else "auto"
        )
    )
    gemini_live_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_LIVE_MODEL", "").strip()
    )
    mic_device_index: int | None = Field(
        default_factory=lambda: (
            int(v)
            if (v := os.getenv("MIC_DEVICE_INDEX", "").strip()).lstrip("-").isdigit()
            else None
        )
    )
    hotkey_toggle: str = Field(
        default_factory=lambda: os.getenv("HOTKEY_TOGGLE", "Alt+Space").strip()
    )

    brave_executable: str = Field(
        default_factory=lambda: os.getenv(
            "BRAVE_EXECUTABLE",
            r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
        ).strip()
    )

    morning_briefing_hour: int = Field(
        default_factory=lambda: _safe_int(os.getenv("MORNING_BRIEFING_HOUR"), 9)
    )
    backend_host: str = Field(
        default_factory=lambda: os.getenv("BACKEND_HOST", "127.0.0.1").strip()
    )
    backend_port: int = Field(
        default_factory=lambda: _safe_int(os.getenv("BACKEND_PORT"), 8765)
    )
    ntfy_topic_url: str = Field(
        default_factory=lambda: os.getenv("NTFY_TOPIC_URL", "").strip()
    )
    telegram_bot_token: str = Field(
        default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    )
    telegram_allowed_user_id: str = Field(
        default_factory=lambda: os.getenv("TELEGRAM_ALLOWED_USER_ID", "").strip()
    )

    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)

    def model_post_init(self, __context: object) -> None:
        if self.llm_provider in ("ollama", "local"):
            self.runtime.offline_mode = True

    def ensure_dirs(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        BROWSER_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        CUSTOM_SKILLS_DIR.mkdir(parents=True, exist_ok=True)
        MEETINGS_DIR.mkdir(parents=True, exist_ok=True)
        VOICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def reload_env(self) -> None:
        load_dotenv(ROOT_DIR / ".env", override=True)
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.cerebras_api_key = os.getenv("CEREBRAS_API_KEY", "").strip()
        self.nvidia_api_key = os.getenv("NVIDIA_API_KEY", "").strip()
        self.free_llm_base_url = os.getenv("FREE_LLM_BASE_URL", "").strip()
        self.ollama_base_url = os.getenv(
            "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
        ).strip()
        self.llm_provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
        self.agent_mode = (
            os.getenv("AGENT_MODE", "jarvis_desktop").strip() or "jarvis_desktop"
        )
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        self.groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        self.openrouter_model = os.getenv(
            "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
        ).strip()
        self.cerebras_model = os.getenv("CEREBRAS_MODEL", "llama-3.3-70b").strip()
        self.nvidia_model = os.getenv(
            "NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
        ).strip()
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()
        self.local_llm_base_url = os.getenv("LOCAL_LLM_BASE_URL", "").strip()
        self.local_llm_model = os.getenv("LOCAL_LLM_MODEL", "").strip()
        self.local_llm_api_key = os.getenv("LOCAL_LLM_API_KEY", "").strip()
        self.ntfy_topic_url = os.getenv("NTFY_TOPIC_URL", "").strip()
        self.telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.telegram_allowed_user_id = os.getenv(
            "TELEGRAM_ALLOWED_USER_ID", ""
        ).strip()
        self.tts_provider = os.getenv("TTS_PROVIDER", "winrt").strip().lower()
        self.tts_voice = os.getenv("TTS_VOICE", "en-GB-RyanNeural").strip()
        self.tts_rate = os.getenv("TTS_RATE", "+15%").strip()
        cp = os.getenv("CURSOR_PACING", "balanced").strip().lower()
        self.cursor_pacing = (
            cp if cp in ("deliberate", "balanced", "fast") else "balanced"
        )
        esm = os.getenv("EARLY_STT_MODE", "auto").strip().lower()
        self.early_stt_mode = esm if esm in ("auto", "on", "off") else "auto"
        self.gemini_live_model = os.getenv("GEMINI_LIVE_MODEL", "").strip()
        self.followup_window_seconds = _safe_float(
            os.getenv("FOLLOWUP_WINDOW_SECONDS"), 4.5
        )
        self.wake_word_threshold = _safe_float(os.getenv("WAKE_WORD_THRESHOLD"), 0.38)
        self.morning_briefing_hour = _safe_int(os.getenv("MORNING_BRIEFING_HOUR"), 9)
        self.smart_trigger_key = (
            os.getenv("SMART_TRIGGER_KEY", "right_alt").strip().lower()
        )
        mic_raw = os.getenv("MIC_DEVICE_INDEX", "").strip()
        self.mic_device_index = int(mic_raw) if mic_raw.lstrip("-").isdigit() else None
        self.default_browser = os.getenv("DEFAULT_BROWSER", "chrome").strip().lower()
        self.chrome_profile_directory = os.getenv(
            "CHROME_PROFILE_DIRECTORY", ""
        ).strip()
        self.chrome_profile_name = os.getenv("CHROME_PROFILE_NAME", "").strip()
        self.runtime.auto_duck_audio = (
            os.getenv("AUTO_DUCK_AUDIO", "true").lower() == "true"
        )
        self.runtime.hud_opacity = max(
            70, min(100, _safe_int(os.getenv("HUD_OPACITY"), 94))
        )
        self.runtime.edge_halo_enabled = (
            os.getenv("EDGE_HALO_ENABLED", "false").lower() == "true"
        )
        self.runtime.ui_sound_enabled = (
            os.getenv("UI_SOUND_ENABLED", "true").lower() == "true"
        )
        self.runtime.wake_chime_enabled = (
            os.getenv("WAKE_CHIME_ENABLED", "true").lower() == "true"
        )
        self.runtime.tts_enabled = os.getenv("TTS_ENABLED", "true").lower() == "true"
        self.runtime.wake_word_enabled = (
            os.getenv("WAKE_WORD_ENABLED", "true").lower() == "true"
        )
        self.runtime.hud_theme = (
            os.getenv("HUD_THEME", "cyber").strip().lower() or "cyber"
        )
        self.runtime.hold_key_enabled = (
            os.getenv("HOLD_KEY_ENABLED", "true").lower() == "true"
        )
        self.runtime.ambient_autohide = (
            os.getenv("AMBIENT_AUTOHIDE", "true").lower() == "true"
        )
        self.runtime.ambient_sleep_seconds = max(
            5.0, min(120.0, _safe_float(os.getenv("AMBIENT_SLEEP_SECONDS"), 13.5))
        )
        self.runtime.obsidian_vault_path = os.getenv("OBSIDIAN_VAULT_PATH", "").strip()
        self.runtime.eco_unlimited_mode = (
            os.getenv("ECO_UNLIMITED_MODE", "false").lower() == "true"
        )
        self.runtime.offline_mode = self.llm_provider in ("ollama", "local")

    def save_env_updates(self, updates: dict[str, str]) -> None:
        from dotenv import set_key

        env_file = ROOT_DIR / ".env"
        if not env_file.exists():
            example = ROOT_DIR / ".env.example"
            env_file.write_text(
                example.read_text(encoding="utf-8") if example.exists() else "",
                encoding="utf-8",
            )
        allowed = {
            "GEMINI_API_KEY",
            "GEMINI_API_KEYS",
            "GROQ_API_KEY",
            "GROQ_API_KEYS",
            "OPENAI_API_KEY",
            "OPENAI_MODEL",
            "OPENROUTER_API_KEY",
            "OPENROUTER_API_KEYS",
            "OPENROUTER_MODEL",
            "CEREBRAS_API_KEY",
            "CEREBRAS_API_KEYS",
            "CEREBRAS_MODEL",
            "NVIDIA_API_KEY",
            "NVIDIA_API_KEYS",
            "NVIDIA_MODEL",
            "FREE_LLM_BASE_URL",
            "ECO_UNLIMITED_MODE",
            "OLLAMA_BASE_URL",
            "LOCAL_LLM_BASE_URL",
            "LOCAL_LLM_MODEL",
            "LOCAL_LLM_API_KEY",
            "LOCAL_LLM_GGUF_PATH",
            "LOCAL_LLM_CTX_SIZE",
            "LLM_PROVIDER",
            "GEMINI_MODEL",
            "GROQ_MODEL",
            "OLLAMA_MODEL",
            "TTS_PROVIDER",
            "TTS_VOICE",
            "TTS_RATE",
            "WAKE_WORD_THRESHOLD",
            "SMART_TRIGGER_KEY",
            "CURSOR_PACING",
            "EARLY_STT_MODE",
            "GEMINI_LIVE_MODEL",
            "MIC_DEVICE_INDEX",
            "HUD_OPACITY",
            "AUTO_DUCK_AUDIO",
            "EDGE_HALO_ENABLED",
            "UI_SOUND_ENABLED",
            "HUD_THEME",
            "HOLD_KEY_ENABLED",
            "AMBIENT_AUTOHIDE",
            "AMBIENT_SLEEP_SECONDS",
            "OBSIDIAN_VAULT_PATH",
            "DEFAULT_BROWSER",
            "CHROME_PROFILE_DIRECTORY",
            "CHROME_PROFILE_NAME",
            "WAKE_CHIME_ENABLED",
            "MORNING_BRIEFING_HOUR",
            "NTFY_TOPIC_URL",
            "TELEGRAM_BOT_TOKEN",
            "TELEGRAM_ALLOWED_USER_ID",
            "AGENT_MODE",
            "TTS_ENABLED",
            "WAKE_WORD_ENABLED",
        }
        for key, val in updates.items():
            upper = key.upper()
            if upper in allowed and val is not None:
                set_key(str(env_file), upper, str(val).strip())
        self.reload_env()

    @property
    def is_windows_startup_enabled(self) -> bool:
        return STARTUP_VBS_PATH.exists()

    def set_windows_startup(self, enabled: bool) -> bool:
        if not enabled:
            if STARTUP_VBS_PATH.exists():
                STARTUP_VBS_PATH.unlink(missing_ok=True)
            return False
        STARTUP_VBS_PATH.parent.mkdir(parents=True, exist_ok=True)
        start_bat = ROOT_DIR / "start-jarvis.bat"
        if start_bat.exists():
            vbs_body = (
                'Set WshShell = CreateObject("WScript.Shell")\n'
                f'WshShell.CurrentDirectory = "{ROOT_DIR}"\n'
                f'WshShell.Run """{start_bat}"" --hidden", 0, False\n'
            )
        else:
            electron_exe = (
                ROOT_DIR / "hud" / "node_modules" / "electron" / "dist" / "electron.exe"
            )
            launcher = (
                electron_exe
                if electron_exe.exists()
                else (ROOT_DIR / "hud" / "node_modules" / ".bin" / "electron.cmd")
            )
            hud_dir = ROOT_DIR / "hud"
            vbs_body = (
                'Set WshShell = CreateObject("WScript.Shell")\n'
                f'WshShell.CurrentDirectory = "{hud_dir}"\n'
                f'WshShell.Run """{launcher}"" . --hidden", 0, False\n'
            )
        STARTUP_VBS_PATH.write_text(vbs_body, encoding="utf-8")
        return True


def jarvis_stack_dirs() -> tuple[Path, ...]:
    """Return candidate stack root directories in portable lookup order."""
    candidates: list[Path] = []
    env_stack = os.getenv("JARVIS_STACK_DIR", "").strip()
    if env_stack:
        candidates.append(Path(env_stack))
    candidates.append(ROOT_DIR / "local-stack")
    candidates.append(Path(r"E:\jarvis-stack"))
    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return tuple(unique)


def find_stack_binary(*rel_paths: str, which_name: str | None = None) -> str | None:
    """Locate a binary via JARVIS_STACK_DIR -> <repo_root>/local-stack -> E:\\jarvis-stack -> PATH."""
    import shutil

    for root in jarvis_stack_dirs():
        for rel in rel_paths:
            cand = root / rel
            if cand.exists():
                return str(cand)
    if which_name:
        return shutil.which(which_name)
    return None


def load_config() -> JarvisConfig:
    cfg = JarvisConfig()
    cfg.ensure_dirs()
    return cfg
