"""
Notification Service.

Handles in-memory queuing of notifications for the bell icon in the dashboard,
and manages persistence in the database for history.
"""
import threading
from app.database import db
from app.config import settings

_lock = threading.Lock()
_listeners = set()


class NotificationService:
    def add_notification(self, type_str: str, message: str, link: str = None) -> int:
        """Add a notification and notify any connected websockets."""
        notif_id = db.add_notification(type_str, message, link)
        self._notify_listeners()
        return notif_id
        
    def get_unread_count(self) -> int:
        return len(db.get_unread_notifications())
        
    def get_unread(self) -> list[dict]:
        return db.get_unread_notifications()
        
    def get_recent(self, limit: int = 50) -> list[dict]:
        return db.get_recent_notifications(limit)
        
    def mark_read(self, notif_id: int) -> bool:
        success = db.mark_notification_read(notif_id)
        if success:
            self._notify_listeners()
        return success
        
    def register_listener(self, ws):
        """Register a websocket to receive ping when new notifications arrive."""
        with _lock:
            _listeners.add(ws)
            
    def unregister_listener(self, ws):
        with _lock:
            _listeners.discard(ws)
            
    def _notify_listeners(self):
        """Send a simple ping to all connected websockets so they know to fetch latest."""
        with _lock:
            dead = set()
            for ws in _listeners:
                try:
                    ws.send('{"type": "notification_update"}')
                except Exception:
                    dead.add(ws)
            for ws in dead:
                _listeners.discard(ws)


# Singleton
notification_service = NotificationService()
