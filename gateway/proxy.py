"""OpenAI uyumlu gateway: vLLM önünde kimlik doğrulama, limit ve reasoning filtresi.

launcher.py tarafından GW_* ortam değişkenleriyle tek uvicorn worker olarak başlatılır.
"""
import os, json, asyncio, time, secrets, logging, uuid, re
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import httpx
import anyio
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, Response
from starlette.background import BackgroundTask

UPSTREAM = os.environ['GW_UPSTREAM']
UPSTREAM_KEY = os.environ['GW_INTERNAL_KEY']
KEYS = json.loads(os.environ['GW_CLIENT_KEYS'])
MODEL = os.environ['GW_MODEL']
LIMIT = int(os.environ['GW_INFLIGHT'])
RPM = int(os.environ['GW_RPM'])
BODY_LIMIT = int(os.environ['GW_BODY_BYTES'])
OUTPUT_DEFAULT = int(os.environ['GW_OUTPUT_DEFAULT'])
OUTPUT_LIMIT = int(os.environ['GW_OUTPUT_LIMIT'])
READ_TIMEOUT = float(os.environ['GW_READ_TIMEOUT'])
HEARTBEAT = float(os.environ['GW_HEARTBEAT'])
REMOTE_MEDIA = os.environ['GW_REMOTE_MEDIA'] == '1'
HEADERS = {'Authorization': 'Bearer ' + UPSTREAM_KEY, 'Content-Type': 'application/json'}
REMOVE_FIELDS = {'reasoning', 'reasoning_content'}
logger = logging.getLogger('uvicorn.error')
# Tek uvicorn worker: sayaclar ve admission kontrolü aynı event loop'ta.
active = 0
recent = defaultdict(deque)
stats = defaultdict(lambda: {'requests': 0, 'failed': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'usage_missing': 0})

@asynccontextmanager
async def lifespan(app):
    async with httpx.AsyncClient(timeout=httpx.Timeout(READ_TIMEOUT, connect=15.0, pool=15.0),
          limits=httpx.Limits(max_connections=LIMIT+8, max_keepalive_connections=LIMIT+4),
          trust_env=False, follow_redirects=False) as client:
        app.state.client = client
        yield

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

@app.exception_handler(HTTPException)
async def api_error(request, exc):
    return JSONResponse({'error': {'message': str(exc.detail), 'type': 'gateway_error', 'code': exc.status_code}}, status_code=exc.status_code, headers=exc.headers)

def authorize(request):
    token = request.headers.get('authorization', '')
    for name, key in KEYS.items():
        if secrets.compare_digest(token.encode(), ('Bearer ' + key).encode()):
            return name
    raise HTTPException(401, 'Unauthorized', headers={'WWW-Authenticate':'Bearer'})

def admit(name):
    global active
    now = time.monotonic()
    q = recent[name]
    while q and now-q[0] >= 60:
        q.popleft()
    if len(q) >= RPM:
        raise HTTPException(429, 'Rate limit exceeded', headers={'Retry-After': str(max(1, int(60-now+q[0])+1))})
    if active >= LIMIT:
        raise HTTPException(429, 'GPU busy; retry later', headers={'Retry-After':'5'})
    q.append(now)
    active += 1
    stats[name]['requests'] += 1

class Lease:
    def __init__(self, name):
        self.name, self.id, self.started = name, uuid.uuid4().hex, time.monotonic()
        self.closed, self.usage = False, False
    def count(self, obj):
        usage = obj.get('usage') if isinstance(obj, dict) else None
        if isinstance(usage, dict) and not self.usage:
            for key in ('prompt_tokens','completion_tokens'):
                value = usage.get(key)
                if isinstance(value, int) and value >= 0:
                    stats[self.name][key] += value
            self.usage = True
    def close(self, success=False):
        global active
        if self.closed: return
        self.closed = True
        active -= 1
        if not success: stats[self.name]['failed'] += 1
        if not self.usage: stats[self.name]['usage_missing'] += 1
        logger.info('request_id=%s user=%s success=%s elapsed=%.2fs', self.id, self.name, success, time.monotonic()-self.started)

# OpenAI Chat Completions için bilinçli allowlist; tehlikeli vLLM uzantılarını aktarma.
# logprobs/top_logprobs bilinçli olarak yok: düşünme tokenlarını da içerir, reasoning filtresini deler.
ALLOWED = set('model messages temperature top_p top_k min_p max_tokens max_completion_tokens stream stream_options tools tool_choice parallel_tool_calls stop seed presence_penalty frequency_penalty repetition_penalty response_format user n chat_template_kwargs reasoning_effort'.split())

def bad(message):
    raise HTTPException(400, message)

def upstream_message(data, default):
    # vLLM sürümüne göre {"error":{"message":..}} veya {"message":..} döner.
    if isinstance(data, dict):
        err = data.get('error')
        msg = err.get('message') if isinstance(err, dict) else data.get('message')
        if isinstance(msg, str) and msg: return msg[:1000]
    return default

async def payload_for(request):
    chunks = bytearray()
    async for chunk in request.stream():
        if len(chunks)+len(chunk) > BODY_LIMIT:
            raise HTTPException(413, 'Request body too large')
        chunks.extend(chunk)
    # Büyük gövdeleri ayrı thread'de çöz; event loop ve diğer stream'lerin heartbeat'i bloke olmasın.
    try: p = await anyio.to_thread.run_sync(json.loads, bytes(chunks))
    except (ValueError, UnicodeError): bad('Invalid JSON')
    if not isinstance(p, dict): bad('Expected JSON object')
    if set(p)-ALLOWED: bad('Unsupported request fields: '+', '.join(sorted(set(p)-ALLOWED)))
    if p.get('model') != MODEL: bad('Unknown model')
    if not isinstance(p.get('messages'), list) or not p['messages']: bad('messages required')
    if p.get('n', 1) != 1: bad('Only n=1 is supported')
    if not isinstance(p.get('stream', False), bool): bad('stream must be boolean')
    for msg in p['messages']:
        if not isinstance(msg, dict): bad('Invalid message')
        if set(msg)-{'role','content','name','tool_calls','tool_call_id','reasoning','reasoning_content','refusal'}: bad('Unsupported message fields')
        if msg.get('role') not in ('system','developer','user','assistant','tool'): bad('Unsupported message role')
        # Geri beslenen reasoning alanlarını da temizle.
        for field in REMOVE_FIELDS: msg.pop(field, None)
        content = msg.get('content')
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict): bad('Invalid content part')
                kind = part.get('type')
                if kind == 'text':
                    if set(part)-{'type','text'} or not isinstance(part.get('text'), str): bad('Invalid text part')
                elif kind == 'image_url':
                    image = part.get('image_url')
                    if set(part)-{'type','image_url'} or not isinstance(image, dict) or set(image)-{'url','detail'}: bad('Invalid image_url part')
                    url = image.get('url')
                    if not isinstance(url,str): bad('Invalid image URL')
                    if not re.match(r'^data:image/(png|jpeg|webp|gif);base64,', url, re.I):
                        if not REMOTE_MEDIA or not url.startswith('https://'): bad('Use base64 image data URLs; remote media disabled')
                else: bad('Only text and image_url content parts are supported')
        elif content is not None and not isinstance(content,str): bad('Invalid message content')
    limits = [p[k] for k in ('max_tokens','max_completion_tokens') if p.get(k) is not None]
    if len(limits)>1: bad('Use only one output token field')
    if limits and (type(limits[0]) is not int or not 1<=limits[0]<=OUTPUT_LIMIT): bad(f'Output token limit is {OUTPUT_LIMIT}')
    if not limits: p['max_tokens'] = OUTPUT_DEFAULT
    options = p.get('chat_template_kwargs')
    if options is None: options = {}
    if not isinstance(options,dict) or set(options)-{'enable_thinking','reasoning_effort'}: bad('Unsupported chat_template_kwargs')
    if 'enable_thinking' in options and type(options['enable_thinking']) is not bool: bad('enable_thinking must be boolean')
    if p.get('stream'):
        stream_options = p.get('stream_options') or {}
        if not isinstance(stream_options,dict): bad('Invalid stream_options')
        # Ölçüm için usage paketini upstream'den iste; istemci tercihine saygı göster.
        expose_usage = bool(stream_options.get('include_usage',False))
        p['stream_options'] = {'include_usage':True}
    else:
        expose_usage = True
        p.pop('stream_options',None)
    return p, expose_usage

def clean(obj):
    if isinstance(obj,dict):
        for c in obj.get('choices',[]):
            c.pop('logprobs',None)
            for field in ('message','delta'):
                item = c.get(field)
                if isinstance(item,dict):
                    for key in REMOVE_FIELDS: item.pop(key,None)
    return obj

def guard_truncated_thinking(obj, thinking):
    # Düşünme bitmeden max_tokens dolarsa bazı parser sürümleri düşünmeyi content'e koyar.
    if not isinstance(obj,dict): return obj
    for c in obj.get('choices',[]):
        m = c.get('message')
        if not isinstance(m,dict): continue
        content = m.get('content')
        if isinstance(content,str) and '</think>' in content:
            m['content'] = content.rsplit('</think>',1)[1].lstrip()
        elif isinstance(content,str) and '<think>' in content:
            m['content'] = None
        elif thinking and c.get('finish_reason') == 'length' and not (m.get('reasoning_content') or m.get('reasoning')):
            m['content'] = None
    return obj

def meaningful(obj):
    if obj.get('error') is not None or obj.get('usage') is not None: return True
    choices = obj.get('choices',[])
    if not choices: return True
    return any(c.get('finish_reason') is not None or any(v not in (None,'',[],{}) for v in (c.get('delta') or {}).values()) for c in choices)

def sse(obj):
    return 'data: '+json.dumps(obj,ensure_ascii=False)+'\n\n'

@app.get('/health')
async def health(request: Request):
    try:
        r = await request.app.state.client.get(UPSTREAM+'/health',headers=HEADERS,timeout=5)
        ok = r.status_code == 200
    except httpx.HTTPError: ok = False
    return JSONResponse({'status':'ok' if ok else 'unavailable'},status_code=200 if ok else 503)

@app.get('/v1/models')
async def models(request: Request):
    authorize(request)
    try:
        r = await request.app.state.client.get(UPSTREAM+'/v1/models',headers=HEADERS,timeout=15)
        if r.status_code >= 400: raise HTTPException(502,'Model service unavailable')
        return JSONResponse(r.json())
    except (httpx.HTTPError,ValueError): raise HTTPException(502,'Model service unavailable')

@app.get('/v1/gateway/usage')
async def usage(request: Request):
    name = authorize(request)
    return {'user':name, **stats[name], 'active_global':active,'persistent':False}

@app.post('/v1/chat/completions')
async def chat(request: Request):
    name = authorize(request)
    # Admission before body read, so concurrent uploads are also bounded.
    admit(name)
    lease = Lease(name)
    client = request.app.state.client
    r = None
    streaming_handoff = False
    success = False
    try:
        p, expose_usage = await payload_for(request)
        if not p.get('stream'):
            thinking = (p.get('chat_template_kwargs') or {}).get('enable_thinking', True)
            # İstemci koparsa upstream isteğini iptal et; GPU slotu READ_TIMEOUT boyunca dolu kalmasın.
            task = asyncio.create_task(client.post(UPSTREAM+'/v1/chat/completions',json=p,headers=HEADERS))
            try:
                while not task.done():
                    await asyncio.wait({task},timeout=1.0)
                    if not task.done() and await request.is_disconnected():
                        raise HTTPException(499,'Client disconnected')
            finally:
                if not task.done():
                    task.cancel()
                    with anyio.CancelScope(shield=True):
                        await asyncio.gather(task,return_exceptions=True)
            r = task.result()
            if r.status_code >= 400:
                if r.status_code >= 500: raise HTTPException(502,'Model service error')
                try: detail = upstream_message(r.json(),'Model rejected request')
                except ValueError: detail = 'Model rejected request'
                raise HTTPException(r.status_code,detail)
            obj = r.json(); guard_truncated_thinking(obj,thinking)
            obj = clean(obj); lease.count(obj); success = 'error' not in obj
            return JSONResponse(obj,headers={'X-Request-ID':lease.id})
        # Açılış da generator içinde: upstream henüz header üretmediyse heartbeat devam eder.
        async def generate():
            upstream = None
            pending = None
            ok = False
            try:
                req = client.build_request('POST',UPSTREAM+'/v1/chat/completions',json=p,headers=HEADERS)
                pending = asyncio.create_task(client.send(req,stream=True))
                while not pending.done():
                    done,_ = await asyncio.wait({pending},timeout=HEARTBEAT)
                    if not done: yield ': heartbeat\n\n'
                upstream = pending.result(); pending = None
                if upstream.status_code >= 400:
                    msg = 'Model rejected request' if upstream.status_code < 500 else 'Model service error'
                    if upstream.status_code < 500:
                        try: msg = upstream_message(json.loads(await upstream.aread()),msg)
                        except (ValueError,httpx.HTTPError): pass
                    yield sse({'error':{'message':msg,'type':'upstream_error','code':upstream.status_code}})
                    yield 'data: [DONE]\n\n'; return
                iterator = upstream.aiter_lines()
                last_emit = time.monotonic()
                while True:
                    if pending is None: pending = asyncio.create_task(anext(iterator))
                    done,_ = await asyncio.wait({pending},timeout=max(0.01,HEARTBEAT-(time.monotonic()-last_emit)))
                    if not done:
                        yield ': heartbeat\n\n'; last_emit=time.monotonic(); continue
                    try: line = pending.result()
                    except StopAsyncIteration: pending=None; break
                    finally: pending=None
                    if line.startswith('data:'):
                        raw=line[5:].strip()
                        if raw=='[DONE]':
                            ok=True; yield 'data: [DONE]\n\n'; return
                        obj=clean(json.loads(raw)); lease.count(obj)
                        if obj.get('error') is not None:
                            yield sse({'error':{'message':'Model stream error','type':'upstream_error'}})
                            yield 'data: [DONE]\n\n'; return
                        if not expose_usage and 'usage' in obj:
                            obj.pop('usage',None)
                            if not obj.get('choices'): continue
                        if meaningful(obj): yield sse(obj); last_emit=time.monotonic()
                    # Sürekli gelen fakat filtrelenen reasoning paketlerinde de heartbeat.
                    if time.monotonic()-last_emit >= HEARTBEAT:
                        yield ': heartbeat\n\n'; last_emit=time.monotonic()
                yield sse({'error':{'message':'Incomplete upstream stream','type':'upstream_error'}})
                yield 'data: [DONE]\n\n'
            except (httpx.HTTPError,ValueError,RuntimeError):
                yield sse({'error':{'message':'Upstream stream interrupted','type':'upstream_error'}})
                yield 'data: [DONE]\n\n'
            finally:
                # İstemci bağlantıyı kapatsa da upstream bağlantısı ve slot serbest bırakılır.
                try:
                    with anyio.CancelScope(shield=True):
                        if pending is not None:
                            pending.cancel()
                            result = (await asyncio.gather(pending,return_exceptions=True))[0]
                            if isinstance(result,httpx.Response): await result.aclose()
                        if upstream is not None: await upstream.aclose()
                finally:
                    lease.close(ok)
        response = StreamingResponse(generate(),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no','X-Request-ID':lease.id},background=BackgroundTask(lease.close))
        streaming_handoff = True
        return response
    except httpx.TimeoutException: raise HTTPException(504,'Model service timeout')
    except (httpx.HTTPError,ValueError): raise HTTPException(502,'Model service connection failed')
    finally:
        if not streaming_handoff: lease.close(success)
