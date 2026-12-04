"""Minimal OpenAI-compatible HTTP transport; no SDK or GPU dependencies."""

import json
import math
import os
import re
import time
from email.utils import parsedate_to_datetime
import urllib.error
import urllib.parse
import urllib.request


class APIError(RuntimeError):
    def __init__(self, message, *, retryable=False, details=None):
        super().__init__(message)
        self.retryable = retryable
        self.details = dict(details or {})


HTTP_REASONS = {
    "content_filter": "网关／服务端内容安全检测拒绝",
    "quota_exhausted": "额度、余额或用量上限不足；重试不能恢复额度",
    "rate_limit": "请求速率限制，可退避重试",
    "service_unavailable": "上游服务暂时不可用，可退避重试",
    "authentication": "鉴权或访问权限错误",
    "model_not_found": "模型或路由不存在",
    "invalid_request": "请求参数或上下文长度不合法",
    "unknown": "服务端未提供可识别的错误类别",
}


def retry_after_seconds(headers):
    """Accept Retry-After delay-seconds or HTTP-date without retaining headers."""
    value = headers.get('Retry-After') if headers is not None else None
    if not isinstance(value, str):
        return None
    value = value.strip()
    try:
        seconds = float(value) if re.fullmatch(r'\d+', value) else parsedate_to_datetime(value).timestamp() - time.time()
        return max(0, math.ceil(seconds)) if math.isfinite(seconds) else None
    except (ValueError, TypeError, OverflowError):
        return None


def http_error_details(error, key):
    """Classify returned error fields, retaining no free-form body or credentials."""
    try:
        raw = error.read(16384)
        body = json.loads(raw)
    except (OSError, ValueError, UnicodeError):
        body = {}
    codes, types, messages = [], [], []

    def collect(value, depth=0):
        if not isinstance(value, dict) or depth > 3:
            return
        for name, item in value.items():
            field = name.lower()
            if field in ("error", "innererror", "inner_error", "data", "details") and isinstance(item, dict):
                collect(item, depth + 1)
            elif field in ("code", "error_code", "errorcode") and isinstance(item, (str, int)):
                codes.append(str(item))
            elif field in ("type", "error_type") and isinstance(item, str):
                types.append(item)
            elif field in ("error", "message", "msg", "error_message", "errormessage") and isinstance(item, str):
                messages.append(item)

    collect(body)
    text = " ".join(codes + types + messages).lower()
    status = error.code
    if re.search(r"content[_ -]?(?:filter|policy)|responsible.?ai|内容安全检测不通过|"
                 r"内容.{0,8}(?:审核|检测|过滤).{0,8}(?:不通过|拒绝|拦截)", text):
        category = "content_filter"
    elif status in (401, 403) or re.search(r"invalid_api_key|authentication_error|unauthorized|鉴权失败", text):
        category = "authentication"
    elif re.search(r"model_not_found|unknown_model|模型不存在", text):
        category = "model_not_found"
    elif re.search(r"insufficient_quota|credit_balance_exhausted|(?:spend|usage)_limit_exceeded|"
                   r"insufficient.funds|billing_hard_limit|余额不足|配额耗尽|额度.{0,4}(?:用尽|不足)", text):
        category = "quota_exhausted"
    elif re.search(r"rate[_ -]?limit|too.many.requests|throttl|tokens.per.minute|requests.per.minute|"
                   r"\b(?:tpm|rpm)\b|限流|每分钟", text):
        category = "rate_limit"
    elif re.search(r"overload|temporarily.unavailable|service_unavailable|server_is_overloaded|"
                   r"upstream_timeout|上游.{0,6}(?:超时|不可用)|服务繁忙", text):
        category = "service_unavailable"
    elif re.search(r"quota.{0,20}(?:exceed|exhaust)|(?:exceed|exhaust).{0,20}quota|预算.{0,6}(?:超出|耗尽)", text):
        category = "quota_exhausted"
    elif re.search(r"invalid_request|invalid_parameter|unsupported_parameter|context_length_exceeded", text):
        category = "invalid_request"
    else:
        category = ("rate_limit" if status == 429 else "service_unavailable" if status in (408, 409, 500, 502, 503, 504)
                    else "model_not_found" if status == 404 else "unknown")
    details = {"http_status": status, "category": category}
    retry_after = retry_after_seconds(error.headers)
    if retry_after is not None:
        details['retry_after_s'] = retry_after

    def identifier(value):
        # Only compact identifiers are retained, never arbitrary provider prose.
        if (isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", value)
                and not (key and key in value) and not re.search(r"(?i)\b(?:sk-|bearer)", value)):
            return value
        return None

    public_codes = [clean for value in codes if (clean := identifier(value))]
    if public_codes:
        details["provider_code"] = public_codes[0]
    public_types = [clean for value in types if (clean := identifier(value))]
    if public_types:
        details["provider_type"] = public_types[0]
    for field in ("x-request-id", "request-id", "x-ms-request-id"):
        request_id = identifier(error.headers.get(field)) if error.headers is not None else None
        if request_id:
            details["request_id"] = request_id
            break
    return details


def settings(role="generator"):
    """Never forward a generator credential to a different judge endpoint."""
    if role not in ("generator", "judge"):
        raise ValueError(f"未知 API 角色：{role}")
    base = (os.getenv("GENERATOR_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "").rstrip("/")
    key = os.getenv("GENERATOR_API_KEY") or os.getenv("OPENAI_API_KEY")
    header = os.getenv("GENERATOR_AUTH_HEADER") or os.getenv("OPENAI_AUTH_HEADER", "Authorization")
    if role == "judge":
        judge_base = (os.getenv("JUDGE_BASE_URL") or base).rstrip("/")
        shared = judge_base == base
        key = os.getenv("JUDGE_API_KEY") or (key if shared else None)
        header = os.getenv("JUDGE_AUTH_HEADER") or (header if shared else "Authorization")
        base = judge_base
    return {"base": base, "key": key, "header": header}


class Client:
    def __init__(self, model, style="chat_completions", mode="object", timeout=180,
                 max_tokens=3500, retries=2, *, role="generator", config=None, rate_limiter=None):
        config = settings(role) if config is None else config
        self.key, self.base, self.header = config["key"], config["base"], config["header"]
        self.role = role
        self.model, self.style, self.mode = model, style, mode
        self.timeout, self.max_tokens, self.retries = timeout, max_tokens, retries
        self.rate_limiter = rate_limiter
        self.last_response = None
        if style not in ("chat_completions", "responses") or mode not in ("object", "schema", "none"):
            raise ValueError("不支持的 API 协议或 JSON 模式，请检查相关环境变量。")
        if not self.key:
            raise ValueError("请设置 JUDGE_API_KEY；不同的 judge 服务不能复用生成器密钥。" if role == "judge"
                             else "请先设置 OPENAI_API_KEY（或 GENERATOR_API_KEY），不要写入数据文件。")
        parsed = urllib.parse.urlsplit(self.base)
        if parsed.scheme not in ("https", "http") or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("OPENAI_BASE_URL 必须是无凭据、无 query 的 API 根地址，如 https://host/v1")
        if not self.model:
            raise ValueError(f"请设置 {role.upper()}_MODEL 或对应的模型参数")
        if self.base.endswith(("/responses", "/chat/completions")):
            raise ValueError("BASE_URL 应为 API 根地址，不能包含 /responses 或 /chat/completions")

    def ask(self, system, payload, schema):
        # Retain model output and allowlisted error metadata, never raw error
        # bodies, authorization headers, or credentials.
        self.last_response = None
        fmt = {"type": "json_object"}
        if self.mode == "schema":
            fmt = {"type": "json_schema", "json_schema": {
                "name": "benchmark_pair", "strict": True, "schema": schema}}
        user = json.dumps(payload, ensure_ascii=False)
        if self.style == "chat_completions":
            body = {"model": self.model, "messages": [
                {"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_completion_tokens": self.max_tokens}
            if self.mode != "none":
                body["response_format"] = fmt
            endpoint = "/chat/completions"
        else:
            body = {"model": self.model, "instructions": system, "input": user,
                    "max_output_tokens": self.max_tokens}
            if self.mode != "none":
                body["text"] = {"format": ({"type": "json_schema", **fmt["json_schema"]}
                                         if self.mode == "schema" else fmt)}
            endpoint = "/responses"
        headers = {"Content-Type": "application/json", self.header: f"Bearer {self.key}"}
        for attempt in range(self.retries + 1):
            self.last_response = None
            if self.rate_limiter is not None:
                self.rate_limiter.wait()
            request = urllib.request.Request(self.base + endpoint,
                                             data=json.dumps(body).encode(), headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read())
                break
            except urllib.error.HTTPError as exc:
                details = http_error_details(exc, self.key)
                exc.close()
                category = details["category"]
                retryable = category in ("rate_limit", "service_unavailable")
                self.last_response = {"http_error": details}
                delay = min(2 ** attempt, 8)
                if category == 'rate_limit':
                    # A 1/2-second retry burst cannot clear a one-minute quota.
                    # Apply this even on the final attempt so other workers and
                    # the outer semantic retry loop share the same cooldown.
                    delay = max(1, details.get('retry_after_s', 60))
                    if self.rate_limiter is not None:
                        self.rate_limiter.defer(delay)
                    print(f'{self.role} HTTP 429: waiting {delay}s before further requests', flush=True)
                if retryable and attempt < self.retries:
                    if category != 'rate_limit' or self.rate_limiter is None:
                        time.sleep(delay)
                    continue
                identifiers = "".join(f"；{name}={details[name]}" for name in ("provider_code", "provider_type", "request_id") if name in details)
                raise APIError(f"API HTTP {details['http_status']}；{category}：{HTTP_REASONS[category]}"
                               f"{identifiers}。原始响应正文未记录。", retryable=retryable, details=details) from None
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise APIError("API 网络连接失败或超时；已保留之前完成的 pairs。", retryable=True) from None
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise APIError("API 响应不是有效 JSON；检查服务和 API 协议。", retryable=True) from None
        try:
            if self.style == "chat_completions":
                choice = data["choices"][0]
                raw = choice["message"].get("content")
                self.last_response = {"text": raw, "finish_reason": choice.get("finish_reason"),
                                      "refusal": choice["message"].get("refusal")}
                if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
                    raise ValueError(f"模型未完整返回内容（finish_reason={choice['finish_reason']}）；可增大 --max-tokens，或检查服务拒绝原因")
            else:
                parts = [part for item in data.get("output", []) if item.get("type") == "message"
                         for part in item.get("content", [])]
                raw = "".join(p["text"] for p in parts if p.get("type") == "output_text")
                self.last_response = {"text": raw, "status": data.get("status"),
                                      "incomplete_details": data.get("incomplete_details")}
                if data.get("status") != "completed" or data.get("error") or data.get("incomplete_details"):
                    raise ValueError("Responses 输出未完成；可增大 --max-tokens")
                if any(p.get("type") == "refusal" for p in parts):
                    raise ValueError("模型拒绝了请求")
            # Some compatible services wrap JSON despite json_object being requested.
            if isinstance(raw, str) and raw.strip().startswith("```"):
                lines = raw.strip().splitlines()
                if lines[-1].strip() == "```":
                    raw = "\n".join(lines[1:-1])
            return json.loads(raw)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            raise ValueError("模型输出不是完整的 JSON pair；未写入样本。") from None
