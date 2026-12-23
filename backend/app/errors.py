"""可向客户端公开的稳定错误；内部异常只写服务日志。"""

from __future__ import annotations


class ApiError(Exception):
    """携带 HTTP 状态和中文提示的预期失败。"""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def payload(self, request_id: str) -> dict:
        """返回 HTTP 和 WebSocket 共用的错误结构。"""
        return {
            "error": {"code": self.code, "message": self.message},
            "request_id": request_id,
        }
