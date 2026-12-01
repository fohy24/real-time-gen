"""Scope plugin entry point (pyproject: [project.entry-points.scope] rtg_character = "rtg_character.plugin")."""

import logging
import os

from scope.core.plugins.hookspecs import hookimpl

logger = logging.getLogger("rtg_character.plugin")
DEFAULT_STUN = "stun.l.google.com"


def _drop_unreachable_default_stun() -> None:
    """Scope gives aiortc Google's public STUN server when no TURN credentials are set. From WSL2 that query goes
    unanswered, and aiortc waits out its 5 s STUN timeout before answering every WebRTC offer: each stream's first
    frame arrives ~5 s late (measured 5.1-5.2 s, Phase 3). A browser on the same machine connects over host
    candidates either way. Only that default is dropped (TURN set-ups are left alone); RTG_KEEP_STUN=1 keeps it.
    Runs at plugin registration, before Scope builds its WebRTC manager (webrtc.create_rtc_config)."""
    if os.environ.get("RTG_KEEP_STUN") == "1":
        return
    try:
        import scope.server.webrtc as webrtc
        from aiortc import RTCConfiguration
    except Exception as e:  # Scope internals moved: leave WebRTC as it is
        logger.debug(f"rtg-character: STUN patch skipped ({e})")
        return
    original = webrtc.create_rtc_config
    if getattr(original, "_rtg_patched", False):
        return

    def create_rtc_config():
        config = original()
        servers = list(getattr(config, "iceServers", None) or [])

        def urls(server):
            return server.urls if isinstance(server.urls, list) else [server.urls]

        if servers and all(DEFAULT_STUN in u for s in servers for u in urls(s)):
            logger.info("rtg-character: dropping Scope's default STUN server (unanswered from WSL; it delays "
                        "every stream start by 5 s). Set RTG_KEEP_STUN=1 to keep it.")
            return RTCConfiguration(iceServers=[])
        return config

    create_rtc_config._rtg_patched = True
    webrtc.create_rtc_config = create_rtc_config


@hookimpl
def register_pipelines(register):
    from .ndi_out import install as install_unclocked_ndi
    from .pipeline import RTGCharacterPipeline

    _drop_unreachable_default_stun()
    install_unclocked_ndi()  # Scope's NDI sink at the stream's own rate (ndi_out.py)
    register(RTGCharacterPipeline)
