"""ASGI wrapper for every request: small bodies only, no endless uploads, and safe response headers."""
import asyncio

MAX_BODY = 4096  # bytes; the longest move is a few hundred
BODY_SECONDS = 10

HEADERS = [(k.encode(), v.encode()) for k, v in {
    'content-security-policy': "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    'x-content-type-options': 'nosniff',
    'referrer-policy': 'no-referrer',
    'cache-control': 'no-cache',
}.items()]


class Limits:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message['type'] == 'http.response.start':
                message = {**message, 'headers': [*message.get('headers', []), *HEADERS]}
            await send(message)

        async def refuse(status, text):
            await send_with_headers({'type': 'http.response.start', 'status': status, 'headers': [
                (b'content-type', b'application/json'), (b'connection', b'close')]})
            await send({'type': 'http.response.body', 'body': b'{"detail": "%s"}' % text})

        body = b''
        try:
            async with asyncio.timeout(BODY_SECONDS):
                more = True
                while more:
                    message = await receive()
                    if message['type'] == 'http.disconnect':
                        return
                    body += message.get('body', b'')
                    more = message.get('more_body', False)
                    if len(body) > MAX_BODY:
                        return await refuse(413, b'Request too large')
        except TimeoutError:
            return await refuse(408, b'Request took too long')

        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {'type': 'http.request', 'body': body, 'more_body': False}

        await self.app(scope, replay, send_with_headers)
