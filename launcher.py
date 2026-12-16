# Google Colab | Qwen3.8-27B | vLLM + gateway + ngrok başlatıcı
# Colab'da çalıştırma: colab_cell.py içeriğini bir hücreye yapıştırın (README.md).
# Secrets: VLLM_API_KEY, NGROK_TOKEN
# İsteğe bağlı: EXTRA_API_KEYS_JSON = {"kullanici_adi":"uzun-rastgele-anahtar"}
import os, sys, json, time, subprocess, importlib.util, socket, secrets, base64, io, re
from pathlib import Path

# ========================= AYARLAR =========================
MODEL_ID = 'Qwen/Qwen3.8-27B'
MODEL_NAME = 'qwen3.8-27b'
MAX_MODEL_LEN = 131072  # 128K, giriş + çıkış toplamı
MAX_NUM_SEQS = 4
GPU_MEMORY_UTILIZATION = 0.90
DTYPE = 'bfloat16'
TOOL_CALL_PARSER = 'qwen3_coder'
REASONING_PARSER = 'qwen3'
DEFAULT_OUTPUT_TOKENS = 16384  # düşünme tokenları dahil; düşük tutulursa cevap boş kalabilir
MAX_OUTPUT_TOKENS = 32768  # düşünme tokenları dahil
MAX_INFLIGHT = 4
MAX_REQUESTS_PER_MINUTE = 120  # her API anahtarı için chat istekleri
MAX_BODY_MB = 20
STARTUP_TIMEOUT = 3600
READ_TIMEOUT = 1800
HEARTBEAT_SECONDS = 10
RUN_TOOL_TEST = True
RUN_VISION_TEST = True
# False: uzak medya URL'leri yasak; base64 data:image/... kullanılır.
# True: yalnızca güvenilen kullanıcılar için; SSRF riskini değerlendir.
ALLOW_REMOTE_MEDIA = False
# Önceki hücrelerden kalan vLLM/ngrok servislerini kapat (ayrılmış Colab VM).
CLEAN_LEGACY_PROCESSES = True
# ===========================================================
HOST = '127.0.0.1'
VLLM_PORT, PROXY_PORT = 8000, 8001
LOCAL_URL = f'http://{HOST}:{VLLM_PORT}'
PROXY_URL = f'http://{HOST}:{PROXY_PORT}'
ROOT = Path('/content')  # loglar ve model cache
REPO_DIR = Path(__file__).resolve().parent
PROXY_APP = 'gateway.proxy:app'
VLLM_LOG = ROOT / 'vllm.log'
PROXY_LOG = ROOT / 'reasoning_proxy.log'


# ======================== BAŞLATMA =========================
def main():
    global PUBLIC_URL, BASE_URL, vllm_server, proxy_server, server
    packages = {'vllm':'vllm','pyngrok':'pyngrok','fastapi':'fastapi','uvicorn':'uvicorn','httpx':'httpx','requests':'requests','psutil':'psutil','PIL':'pillow'}
    missing = [pkg for mod,pkg in packages.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print('Eksik paketler:', missing)
        subprocess.check_call([sys.executable,'-m','pip','install','-q',*missing])
    import requests, psutil
    from google.colab import userdata
    from pyngrok import ngrok
    from pyngrok.conf import PyngrokConfig
    from importlib.metadata import version
    from PIL import Image

    try:
        api_key = userdata.get('VLLM_API_KEY')
        ngrok_token = userdata.get('NGROK_TOKEN')
    except userdata.SecretNotFoundError: api_key = ngrok_token = None
    if not api_key or not ngrok_token: raise RuntimeError('Colab Secrets eksik: VLLM_API_KEY ve NGROK_TOKEN gerekli')
    if len(api_key)<16: raise RuntimeError('VLLM_API_KEY en az 16 karakter olmalı; rastgele güçlü anahtar kullanın.')
    client_keys = {'default':api_key}
    try: extra = userdata.get('EXTRA_API_KEYS_JSON')
    except userdata.SecretNotFoundError: extra = None
    if extra:
        parsed = json.loads(extra)
        if not isinstance(parsed,dict) or 'default' in parsed: raise ValueError('EXTRA_API_KEYS_JSON geçersiz')
        for name,key in parsed.items():
            if not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}',name) or not isinstance(key,str) or len(key)<16: raise ValueError('Ek API anahtarı geçersiz')
        client_keys.update(parsed)
    if len(set(client_keys.values())) != len(client_keys): raise ValueError('Her kullanıcı farklı API anahtarı kullanmalı')
    internal_key = secrets.token_urlsafe(48)
    config = PyngrokConfig(auth_token=ngrok_token,startup_timeout=60)
    headers = {'Authorization':'Bearer '+api_key,'Content-Type':'application/json','ngrok-skip-browser-warning':'true'}
    upstream_headers = {'Authorization':'Bearer '+internal_key}
    def stop_tree(pid):
        try: parent = psutil.Process(pid)
        except psutil.NoSuchProcess: return
        if pid == os.getpid(): return
        procs = parent.children(recursive=True)+[parent]
        for p in procs:
            try: p.terminate()
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
        _,alive = psutil.wait_procs(procs,timeout=15)
        for p in alive:
            try: p.kill()
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
        psutil.wait_procs(alive,timeout=10)
    def wait_ready(proc,url,log,auth,timeout):
        deadline = time.monotonic()+timeout
        start = time.monotonic()
        while time.monotonic()<deadline:
            if proc.poll() is not None: raise RuntimeError(f'Servis kapandı: {log}\n'+log.read_text(errors='replace')[-14000:])
            try:
                if requests.get(url,headers=auth,timeout=5).status_code==200: print('\nHazır:',url); return
            except requests.RequestException: pass
            print(f'\rHazırlanıyor: {int(time.monotonic()-start)} sn',end='',flush=True); time.sleep(5)
        raise TimeoutError(f'Servis hazır olmadı: {log}')
    print('[1/6] Eski servisler temizleniyor')
    ngrok.kill(pyngrok_config=config)
    for key in ('server','vllm_server','proxy_server'):
        proc = globals().get(key)
        if isinstance(proc,subprocess.Popen) and proc.poll() is None: stop_tree(proc.pid)
    if CLEAN_LEGACY_PROCESSES:
        protected = {os.getpid(),*[p.pid for p in psutil.Process().parents()]}
        for proc in psutil.process_iter(['pid','name','cmdline']):
            try:
                if proc.pid in protected: continue
                args = proc.info['cmdline'] or []; name=proc.info['name'] or ''; cmd=' '.join(args)
                if (name.lower()=='ngrok' or name.lower().startswith('vllm::') or cmd.startswith('VLLM::') or 'vllm.entrypoints.openai.api_server' in cmd or (any(Path(a).name=='vllm' for a in args) and 'serve' in args) or PROXY_APP in args or 'reasoning_proxy:app' in args): stop_tree(proc.pid)
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
    for port in (VLLM_PORT,PROXY_PORT):
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex((HOST,port))==0: raise RuntimeError(f'Port {port} kullanımda')
    print('[2/6] GPU ve vLLM sürümü kontrol ediliyor')
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    if not rows: raise RuntimeError('GPU bulunamadı')
    gpu,total,free = [x.strip() for x in rows[0].split(',')]
    print(f'{gpu} | toplam {int(total)/1024:.1f} GiB | boş {int(free)/1024:.1f} GiB | vLLM {version("vllm")}')
    # Yalnızca ön kontrol. Gerçek 128K KV kapasitesi vLLM açılışında doğrulanır.
    if int(free)<60*1024 or int(free)<int(total)*GPU_MEMORY_UTILIZATION:
        raise RuntimeError('BF16 için boş VRAM veya %90 bellek bütçesi yetersiz. nvidia-smi kontrol edin.')
    cmd=['vllm','serve',MODEL_ID,'--served-model-name',MODEL_NAME,'--host',HOST,'--port',str(VLLM_PORT),'--dtype',DTYPE,'--tensor-parallel-size','1','--gpu-memory-utilization',str(GPU_MEMORY_UTILIZATION),'--max-model-len',str(MAX_MODEL_LEN),'--max-num-seqs',str(MAX_NUM_SEQS),'--enable-prefix-caching','--enable-auto-tool-choice','--tool-call-parser',TOOL_CALL_PARSER,'--reasoning-parser',REASONING_PARSER,'--default-chat-template-kwargs','{"enable_thinking":true}']
    # Anahtarlar komut satırında değil; ilgili subprocess ortamında.
    env=os.environ.copy()
    for k in ('VLLM_API_KEY','NGROK_AUTHTOKEN','NGROK_TOKEN','GW_CLIENT_KEYS','GW_INTERNAL_KEY'): env.pop(k,None)
    env.update(HF_HOME=str(ROOT/'hf_cache'),TOKENIZERS_PARALLELISM='false',VLLM_API_KEY=internal_key)
    env.pop('VLLM_SERVER_DEV_MODE',None)
    Path(env['HF_HOME']).mkdir(exist_ok=True)
    vllm_server=proxy_server=None
    try:
        print('[3/6] Model GPU üzerinde başlatılıyor')
        with VLLM_LOG.open('w') as log:
            vllm_server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        server=vllm_server
        wait_ready(vllm_server,LOCAL_URL+'/v1/models',VLLM_LOG,upstream_headers,STARTUP_TIMEOUT)
        if requests.get(LOCAL_URL+'/v1/models',timeout=10).status_code not in (401,403): raise RuntimeError('vLLM auth testi başarısız')
        info=requests.get(LOCAL_URL+'/v1/models',headers=upstream_headers,timeout=10).json()
        entry=next((x for x in info.get('data',[]) if x.get('id')==MODEL_NAME),None)
        if not entry: raise RuntimeError('Model API listesinde yok')
        actual_context=entry.get('max_model_len')
        if actual_context is not None and actual_context!=MAX_MODEL_LEN: raise RuntimeError(f'Context uyuşmuyor: {actual_context}')
        print('Context:',actual_context if actual_context is not None else f'{MAX_MODEL_LEN} (yapılandırma)')
        for line in VLLM_LOG.read_text(errors='replace').splitlines():
            if re.search(r'GPU KV cache size|Maximum concurrency|Available KV cache memory',line,re.I): print(line)
        print('[4/6] Gateway başlatılıyor')
        proxy_env=env.copy(); proxy_env.pop('VLLM_API_KEY',None)
        proxy_env.update(GW_UPSTREAM=LOCAL_URL,GW_INTERNAL_KEY=internal_key,GW_CLIENT_KEYS=json.dumps(client_keys),GW_MODEL=MODEL_NAME,GW_INFLIGHT=str(MAX_INFLIGHT),GW_RPM=str(MAX_REQUESTS_PER_MINUTE),GW_BODY_BYTES=str(MAX_BODY_MB*1024*1024),GW_OUTPUT_DEFAULT=str(DEFAULT_OUTPUT_TOKENS),GW_OUTPUT_LIMIT=str(MAX_OUTPUT_TOKENS),GW_READ_TIMEOUT=str(READ_TIMEOUT),GW_HEARTBEAT=str(HEARTBEAT_SECONDS),GW_REMOTE_MEDIA=str(int(ALLOW_REMOTE_MEDIA)))
        with PROXY_LOG.open('w') as log:
            proxy_server=subprocess.Popen([sys.executable,'-m','uvicorn',PROXY_APP,'--host',HOST,'--port',str(PROXY_PORT),'--workers','1','--no-access-log'],cwd=str(REPO_DIR),stdout=log,stderr=subprocess.STDOUT,env=proxy_env,start_new_session=True)
        wait_ready(proxy_server,PROXY_URL+'/health',PROXY_LOG,None,60)
        print('[5/6] Yerel uçtan uca testler')
        def chat(base,p):
            r=requests.post(base+'/v1/chat/completions',json=p,headers=headers,timeout=(15,600)); r.raise_for_status(); data=r.json()
            if 'error' in data: raise RuntimeError('Chat error')
            m=data['choices'][0]['message']
            if set(m)&{'reasoning','reasoning_content'}: raise RuntimeError('Reasoning filter failed')
            if '<think>' in (m.get('content') or ''): raise RuntimeError('Raw thinking markup in content')
            return m
        def auth_test(base):
            for h in ({'ngrok-skip-browser-warning':'true'},{'Authorization':'Bearer invalid','ngrok-skip-browser-warning':'true'}):
                if requests.get(base+'/v1/models',headers=h,timeout=30).status_code not in (401,403): raise RuntimeError('Gateway auth testi başarısız')
            r=requests.get(base+'/v1/models',headers=headers,timeout=30); r.raise_for_status()
            if not any(m.get('id')==MODEL_NAME for m in r.json().get('data',[])): raise RuntimeError('Gateway model listesi yanlış')
        auth_test(PROXY_URL)
        base_payload={'model':MODEL_NAME,'messages':[{'role':'user','content':'17 ile 23 sayısını çarp. Sadece sonucu yaz.'}],'max_tokens':4096,'temperature':0.2}
        m=chat(PROXY_URL,base_payload)
        if not re.search(r'(?<!\d)391(?!\d)',m.get('content') or ''): raise RuntimeError('Normal cevap testi başarısız')
        print('PASS: normal cevap + reasoning filter')
        def stream_test(base,p,expect_tool=False):
            text=[]; args={}; names={}; done=False
            with requests.post(base+'/v1/chat/completions',headers=headers,json={**p,'stream':True},stream=True,timeout=(15,600)) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line.startswith(b'data:'): continue
                    raw=line[5:].strip()
                    if raw==b'[DONE]': done=True; break
                    obj=json.loads(raw)
                    if 'error' in obj: raise RuntimeError(str(obj['error']))
                    for c in obj.get('choices',[]):
                        d=c.get('delta') or {}
                        if set(d)&{'reasoning','reasoning_content'}: raise RuntimeError('SSE reasoning leak')
                        text.append(d.get('content') or '')
                        for t in d.get('tool_calls') or []:
                            idx=t.get('index',0); f=t.get('function') or {}; names[idx]=names.get(idx,'')+(f.get('name') or ''); args[idx]=args.get(idx,'')+(f.get('arguments') or '')
            if not done or '<think>' in ''.join(text): raise RuntimeError('SSE testi başarısız')
            if expect_tool:
                if not any(name=='add_numbers' and json.loads(args[i])=={'a':17,'b':23} for i,name in names.items()): raise RuntimeError('Streaming tool call yanlış')
            elif not re.search(r'(?<!\d)391(?!\d)',''.join(text)): raise RuntimeError('Streaming cevap yanlış')
        stream_test(PROXY_URL,base_payload); print('PASS: streaming + reasoning filter')
        if RUN_TOOL_TEST:
            tool={'type':'function','function':{'name':'add_numbers','description':'Add two integers','parameters':{'type':'object','properties':{'a':{'type':'integer'},'b':{'type':'integer'}},'required':['a','b']}}}
            p={**base_payload,'messages':[{'role':'user','content':'Use add_numbers exactly once with a=17 and b=23. Do not calculate yourself; after the tool result, report the sum.'}],'tools':[tool],'tool_choice':'auto'}
            m=chat(PROXY_URL,p); calls=m.get('tool_calls') or []
            call=next((c for c in calls if c.get('function',{}).get('name')=='add_numbers' and json.loads(c['function']['arguments'])=={'a':17,'b':23}),None)
            if not call: raise RuntimeError('Tool Calling testi başarısız')
            stream_test(PROXY_URL,p,expect_tool=True)
            # Örnek aracı yalnızca test kodu çalıştırır; gateway rastgele araç çalıştırmaz.
            result=17+23
            follow={**p,'messages':p['messages']+[{'role':'assistant','content':m.get('content'),'tool_calls':[call]},{'role':'tool','tool_call_id':call['id'],'content':str(result)}]}
            follow['tool_choice']='none'
            if not re.search(r'(?<!\d)40(?!\d)',chat(PROXY_URL,follow).get('content') or ''): raise RuntimeError('Tool result round-trip başarısız')
            print('PASS: automatic tool calling + streaming + tool result')
        else: print('SKIPPED: tool test')
        if RUN_VISION_TEST:
            img=Image.new('RGB',(224,224),'red'); buf=io.BytesIO(); img.save(buf,format='PNG')
            uri='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
            p={**base_payload,'messages':[{'role':'user','content':[{'type':'text','text':'What is the dominant color? Answer in one English word.'},{'type':'image_url','image_url':{'url':uri}}]}]}
            if not re.search(r'\bred\b',chat(PROXY_URL,p).get('content') or '',re.I): raise RuntimeError('Vision testi başarısız')
            print('PASS: vision (base64 PNG)')
        else: print('SKIPPED: vision test')
        print('[6/6] ngrok dış erişim açılıyor')
        tunnel=ngrok.connect(addr=PROXY_PORT,proto='http',pyngrok_config=config)
        PUBLIC_URL=tunnel.public_url.rstrip('/')
        if not PUBLIC_URL.startswith('https://'): raise RuntimeError('HTTPS tüneli gerekli')
        BASE_URL=PUBLIC_URL+'/v1'
        auth_test(PUBLIC_URL)
        stream_test(PUBLIC_URL,base_payload)
        if len(ngrok.get_tunnels(pyngrok_config=config))!=1: raise RuntimeError('Tek ngrok tüneli bekleniyor')
        print('\n'+'='*65+'\nQWEN GATEWAY V2 READY\n'+'='*65)
        print('Provider: OpenAI Compatible\nBase URL:',BASE_URL,'\nModel ID:',MODEL_NAME,'\nAPI Key: Colab VLLM_API_KEY secret\nContext:',MAX_MODEL_LEN,'\nMax Output Tokens:',DEFAULT_OUTPUT_TOKENS,'\nMax Inflight:',MAX_INFLIGHT,'\nUsage:',BASE_URL+'/gateway/usage')
        print('GPU/Proxy logs:',VLLM_LOG,PROXY_LOG)
        subprocess.run(['nvidia-smi'],check=False)
    except BaseException:
        print('Başlatma/test başarısız. Dış erişim kapatılıyor ve yeni servisler durduruluyor.')
        try: ngrok.kill(pyngrok_config=config)
        except Exception: pass
        for proc in (proxy_server,vllm_server):
            if proc is not None and proc.poll() is None: stop_tree(proc.pid)
        raise

if __name__ == '__main__':
    main()
