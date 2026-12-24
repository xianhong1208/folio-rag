"""Authentication system initialization.

Builds the token verifier and registers it via ``set_token_verifier``, where the REST
auth dependency and the MCP tool filter pick it up; the admin console reuses it. It
accepts the named API keys in ``FOLIO_API_KEYS`` (src/auth/api_keys.py) and, when
``auth.issuer`` is set, JWTs of that issuer checked offline against its JWKS (MCP Gate
or any OIDC provider). Either one alone is enough.

Also builds MCP Gate's revocation list (``auth.revocation``); app.py's lifespan runs
its poller via ``revocation_lifespan``.
"""

from src.log import get_api_logger
from src.auth.api_keys import ENV_VAR, load_api_keys, set_api_keys
from src.auth.console_session import build_console_auth, set_console_auth
from src.auth.dependencies import set_token_verifier
from src.auth.mcp_gate_auth import FolioTokenVerifier, McpGateTokenVerifier, settings_from_config
from src.auth.revocation import build_revocation_list, set_revocation_list

api_logger = get_api_logger()


def initialize_auth_system(config):
    """Initialize authentication: API keys and/or offline OAuth 2.1 / OIDC access tokens."""

    auth_config = getattr(config, "auth", None)
    auth_enabled = getattr(auth_config, "enabled", False) if auth_config else False

    if not auth_enabled:
        api_logger.info("Authentication system is disabled")
        if load_api_keys() is not None:
            api_logger.warning(f"{ENV_VAR} is set but auth.enabled is false: the keys are not used")
        set_api_keys(None)
        set_revocation_list(None)
        # Console runs in open (dev) mode; build_console_auth logs the warning.
        set_console_auth(build_console_auth(config))
        return

    api_keys = load_api_keys()
    set_api_keys(api_keys)
    # Resolve settings (issuer/audience/scopes); None with API keys only. Raises clearly
    # when there is neither an issuer nor a key.
    settings = settings_from_config(config)

    jwt_verifier = None
    if settings is not None:
        api_logger.info(
            f"Initializing token authentication "
            f"(issuer: {settings.issuer}, audience: {settings.audience}, "
            f"keys: {settings.discovery_url}, fallback {settings.jwks_uri})"
        )
        # The feed is polled at the address this server reaches MCP Gate by (auth.internal_url)
        _init_revocation(config, settings.fetch_base)
        jwt_verifier = McpGateTokenVerifier(settings)
    else:
        set_revocation_list(None)
    if api_keys is not None:
        api_logger.info(f"API keys: {len(api_keys)} ({', '.join(api_keys.names)}), each an admin")

    console = getattr(auth_config, "console", None)
    verifier = FolioTokenVerifier(
        jwt_verifier=jwt_verifier, api_keys=api_keys,
        admin_scope=getattr(console, "admin_scope", None) or "rag:admin",
        required_scopes=list(getattr(auth_config, "required_scopes", None) or []))
    set_token_verifier(verifier)
    # Admin console login reuses the same verifier for the pasted token or key.
    set_console_auth(build_console_auth(config, verifier=verifier))
    api_logger.success(
        "Authentication initialized: "
        + " + ".join(p for p in ("OIDC/OAuth tokens" if settings else "",
                                 "API keys" if api_keys else "") if p))


def _init_revocation(config, issuer: str) -> None:
    """Build (or clear) the revocation list and say once whether it is on."""
    from src.config.config_manager import Config

    rl = build_revocation_list(config, issuer=issuer, env_refs=Config.get_env_refs())
    set_revocation_list(rl)
    if rl is None:
        api_logger.warning(
            "MCP Gate revocation feed: DISABLED (auth.revocation.enabled: false) - a token "
            "revoked in MCP Gate stays valid here until it expires")
        return
    s = rl.settings
    api_logger.info(
        f"MCP Gate revocation feed: ENABLED (feed: {s.feed_url}, client: {s.client_id}, "
        f"poll every {s.poll_interval:g}s, fail_mode: {s.fail_mode})")
