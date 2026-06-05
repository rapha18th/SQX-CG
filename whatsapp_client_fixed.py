"""
whatsapp_client.py — SmartQx WhatsApp Cloud API client

All outbound calls to graph.facebook.com go through the Render relay
(WHATSAPP_PROXY_URL). This bypasses the Hugging Face outbound network
block on Meta IP ranges. Inbound webhooks still arrive directly from Meta.

Media retrieval (get_media_url, download_media) also goes through the relay
via /media/url and /media/download endpoints — the same block that kills
send_message would kill media fetches too.
"""

import requests
import os
import logging
import socket
import threading
import json
import certifi
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
WHATSAPP_API_VERSION = os.getenv("WHATSAPP_API_VERSION", "v22.0")
WHATSAPP_TOKEN       = os.environ["whatsapp_token"]
PHONE_NUMBER_ID      = os.environ["phone_number_id"]

# Render relay URL — all outbound WhatsApp API calls go here.
# HF cannot reach graph.facebook.com directly (Meta IPs are blocked).
_PROXY_URL = os.getenv("WHATSAPP_PROXY_URL", "").rstrip("/")

if _PROXY_URL:
    logger.info(f"WhatsApp relay: {_PROXY_URL}")
else:
    logger.warning("WHATSAPP_PROXY_URL not set — will attempt direct API calls (likely blocked on HF)")

BASE_URL = f"https://graph.facebook.com/{WHATSAPP_API_VERSION}/{PHONE_NUMBER_ID}"
HEADERS  = {
    "Authorization": f"Bearer {WHATSAPP_TOKEN}",
    "Content-Type":  "application/json",
}

# ── DNS patch — resolves external hostnames via 8.8.8.8 ──────────────────────
# HF container system DNS is broken for external hosts. We pre-resolve and
# inject via socket.getaddrinfo so urllib3 uses the correct IP.
_dns_overrides: Dict[str, str] = {}
_dns_lock = threading.Lock()
_orig_getaddrinfo = socket.getaddrinfo


def _patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    with _dns_lock:
        ip = _dns_overrides.get(host)
    if ip:
        logger.debug(f"DNS override: {host} -> {ip}")
        return _orig_getaddrinfo(ip, port, family, type, proto, flags)
    return _orig_getaddrinfo(host, port, family, type, proto, flags)


socket.getaddrinfo = _patched_getaddrinfo


def configure_session(overrides: Dict[str, str]) -> None:
    """Register socket-level DNS overrides. Called once from main.py setup_dns."""
    if not isinstance(overrides, dict):
        return
    with _dns_lock:
        _dns_overrides.update(overrides)
    logger.info(f"configure_session: DNS overrides registered: {overrides}")


def set_db(db_client) -> None:
    """No-op — kept for import compatibility with older main.py versions."""
    pass


# ── Shared requests session ───────────────────────────────────────────────────
_session = requests.Session()
_session.headers.update(HEADERS)
_session.verify = certifi.where()
_session.headers.update({"Connection": "close"})


# ── Core send — always via relay ──────────────────────────────────────────────

def send_message(recipient_id: str, message_data: Dict[str, Any]) -> bool:
    """
    Send a WhatsApp message.
    Routes through Render relay when WHATSAPP_PROXY_URL is set (always on HF).
    Falls back to direct API call in non-HF environments.
    """
    if _PROXY_URL:
        return _send_via_relay(recipient_id, message_data)
    return _send_direct(recipient_id, message_data)


def _send_via_relay(recipient_id: str, message_data: Dict[str, Any]) -> bool:
    """POST to relay /send — relay calls graph.facebook.com on our behalf."""
    url = f"{_PROXY_URL}/send"
    try:
        resp = _session.post(
            url,
            json={"recipient_id": recipient_id, "message_data": message_data},
            timeout=30,
        )
        resp.raise_for_status()
        logger.info(f"Message relayed via CF worker to {recipient_id}: {resp.json()}")
        return True
    except requests.exceptions.RequestException as e:
        logger.error(f"Relay /send failed for {recipient_id}: {e} — trying direct send")
        if hasattr(e, "response") and e.response is not None:
            logger.error(f"Status: {e.response.status_code} Body: {e.response.text}")
        return _send_direct(recipient_id, message_data)
    except Exception as e:
        logger.error(f"Unexpected relay error for {recipient_id}: {e}")
        return _send_direct(recipient_id, message_data)


def _send_direct(recipient_id: str, message_data: Dict[str, Any]) -> bool:
    """Direct WhatsApp Cloud API call — fallback / non-HF environments."""
    url = f"{BASE_URL}/messages"
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type":    "individual",
        "to":                recipient_id,
        **message_data,
    }
    try:
        resp = _session.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        logger.info(f"Message sent directly to {recipient_id}: {resp.json()}")
        return True
    except requests.exceptions.RequestException as e:
        logger.error(f"Direct send failed for {recipient_id}: {e}")
        if hasattr(e, "response") and e.response is not None:
            logger.error(f"Status: {e.response.status_code} Body: {e.response.text}")
        return False
    except Exception as e:
        logger.error(f"Unexpected direct send error: {e}")
        return False


# ── Media — always via relay ──────────────────────────────────────────────────

def get_media_url(media_id: str) -> Optional[str]:
    """
    Resolve a WhatsApp media ID to a temporary download URL.
    Goes through relay /media/url — never contacts graph.facebook.com directly.
    """
    if _PROXY_URL:
        return _get_media_url_via_relay(media_id)
    return _get_media_url_direct(media_id)


def _get_media_url_via_relay(media_id: str) -> Optional[str]:
    url = f"{_PROXY_URL}/media/url"
    try:
        resp = _session.post(url, json={"media_id": media_id}, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        media_url = data.get("url")
        logger.info(f"Media URL resolved via relay for {media_id}")
        return media_url
    except Exception as e:
        logger.error(f"Relay /media/url failed for {media_id}: {e}")
        return None


def _get_media_url_direct(media_id: str) -> Optional[str]:
    url = f"https://graph.facebook.com/{WHATSAPP_API_VERSION}/{media_id}"
    try:
        resp = _session.get(url, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        logger.info(f"Media URL resolved directly for {media_id}: {data.get('url')}")
        return data.get("url")
    except Exception as e:
        logger.error(f"Direct media URL fetch failed for {media_id}: {e}")
        return None


def download_media(media_url: str, save_path: str) -> Optional[str]:
    """
    Download media bytes from a WhatsApp temporary URL and save to disk.
    Goes through relay /media/download — never contacts graph.facebook.com directly.
    """
    if _PROXY_URL:
        return _download_via_relay(media_url, save_path)
    return _download_direct(media_url, save_path)


def _download_via_relay(media_url: str, save_path: str) -> Optional[str]:
    url = f"{_PROXY_URL}/media/download"
    try:
        resp = _session.post(url, json={"media_url": media_url}, timeout=60, stream=True)
        resp.raise_for_status()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info(f"Media downloaded via relay to {save_path}")
        return save_path
    except Exception as e:
        logger.error(f"Relay /media/download failed: {e}")
        return None


def _download_direct(media_url: str, save_path: str) -> Optional[str]:
    try:
        resp = _session.get(media_url, timeout=60, stream=True)
        resp.raise_for_status()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info(f"Media downloaded directly to {save_path}")
        return save_path
    except Exception as e:
        logger.error(f"Direct media download failed: {e}")
        return None


# ── Upload media (audio responses) ───────────────────────────────────────────

def upload_media(file_path: str, mime_type: str = "audio/mpeg") -> Optional[str]:
    """Upload local file to WhatsApp Cloud API, returns media_id."""
    url = f"{BASE_URL}/media"
    try:
        if not os.path.isfile(file_path):
            logger.error(f"upload_media: file not found: {file_path}")
            return None
        with open(file_path, "rb") as fh:
            files = {"file": (os.path.basename(file_path), fh, mime_type)}
            data  = {"messaging_product": "whatsapp", "type": mime_type}
            resp  = _session.post(url, files=files, data=data, timeout=60)
        resp.raise_for_status()
        media_id = resp.json().get("id")
        logger.info(f"upload_media: {file_path} -> media_id={media_id}")
        return media_id
    except Exception as e:
        logger.error(f"upload_media failed: {e}", exc_info=True)
        return None


# ── Convenience senders ───────────────────────────────────────────────────────

def send_text_message(recipient_id: str, text: str) -> bool:
    return send_message(recipient_id, {
        "type": "text",
        "text": {"preview_url": False, "body": text},
    })


def send_image_message(recipient_id: str,
                       image_url: Optional[str] = None,
                       image_id:  Optional[str] = None) -> bool:
    if not (image_url or image_id):
        logger.error("send_image_message: need image_url or image_id")
        return False
    img = {"id": image_id} if image_id else {"link": image_url}
    return send_message(recipient_id, {"type": "image", "image": img})


def send_reply_buttons(recipient_id: str, body_text: str, button_data: list) -> bool:
    valid = []
    for btn in button_data[:3]:
        r     = btn.get("reply", {})
        btn_id    = str(r.get("id",    "")).strip()[:256]
        btn_title = str(r.get("title", "")).strip()[:20]
        if btn_id and btn_title:
            valid.append({"type": "reply", "reply": {"id": btn_id, "title": btn_title}})
        else:
            logger.warning(f"Skipping invalid button: {btn}")
    if not valid:
        logger.error("No valid buttons for interactive message.")
        return False
    return send_message(recipient_id, {
        "type": "interactive",
        "interactive": {
            "type":   "button",
            "body":   {"text": str(body_text)[:1024]},
            "action": {"buttons": valid},
        },
    })


def send_audio_message(recipient_id: str,
                       audio_path: Optional[str] = None,
                       audio_url:  Optional[str] = None,
                       audio_id:   Optional[str] = None) -> bool:
    final_id = audio_id
    if not final_id and audio_path:
        final_id = upload_media(audio_path, mime_type="audio/mpeg")
    if final_id:
        return send_message(recipient_id, {"type": "audio", "audio": {"id": final_id}})
    if audio_url:
        return send_message(recipient_id, {"type": "audio", "audio": {"link": audio_url}})
    logger.error("send_audio_message: need audio_id, audio_url, or audio_path")
    return False


# ── Webhook payload parser ────────────────────────────────────────────────────

def get_message_details(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse incoming Meta webhook payload into a flat dict."""
    try:
        if "entry" not in data or not data["entry"]:
            return None
        change = data["entry"][0].get("changes", [{}])[0]
        if change.get("field") != "messages":
            return None
        msg = change.get("value", {}).get("messages", [{}])[0]
        if not msg:
            return None

        details: Dict[str, Any] = {
            "type":      msg.get("type"),
            "from":      msg.get("from"),
            "id":        msg.get("id"),
            "timestamp": msg.get("timestamp"),
        }

        t = details["type"]
        if t == "text":
            details["text"] = msg.get("text", {}).get("body")
        elif t == "audio":
            details["audio_id"] = msg.get("audio", {}).get("id")
        elif t == "image":
            img = msg.get("image", {})
            details["image_id"] = img.get("id")
            details["caption"]  = img.get("caption")
        elif t == "interactive":
            itype = msg.get("interactive", {}).get("type")
            details["interactive_type"] = itype
            if itype == "button_reply":
                br = msg["interactive"]["button_reply"]
                details["button_reply_id"]    = br.get("id")
                details["button_reply_title"] = br.get("title")

        if not all([details.get("type"), details.get("from"), details.get("id")]):
            logger.warning(f"Incomplete message details: {details}")
            return None

        return details

    except Exception as e:
        logger.error(f"Error parsing webhook: {e}\nPayload: {json.dumps(data)}")
        return None