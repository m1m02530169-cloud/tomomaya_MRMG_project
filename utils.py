#utils.py UI関係
import json
import requests

# ===================== Slack通知ユーティリティ =====================
def slack_message(webhook_url, text):
    try:
        requests.post(
            url=webhook_url,
            data=json.dumps({"text": text}),
            timeout=(10.0, 10.0)
        )
    except requests.exceptions.RequestException:
        pass

