# Bu dosyanın içeriğini Colab'da tek bir hücreye yapıştırıp çalıştırın.
# Kod her çalıştırmada GitHub'dan REF ile verilen sürüme güncellenir.
import os, subprocess
from IPython import get_ipython

REPO_URL = 'https://github.com/Kelebek16/agentic-ai.git'
REF = 'main'  # sabit sürüm için bir etiket kullanın, örn. 'v1.0.0'
REPO_DIR = '/content/agentic-ai'

if not os.path.isdir(os.path.join(REPO_DIR, '.git')):
    subprocess.run(['git', 'clone', '--quiet', REPO_URL, REPO_DIR], check=True)
subprocess.run(['git', '-C', REPO_DIR, 'fetch', '--quiet', '--tags', 'origin', REF], check=True)
subprocess.run(['git', '-C', REPO_DIR, 'checkout', '--quiet', '--detach', 'FETCH_HEAD'], check=True)
print('Sürüm:', subprocess.check_output(['git', '-C', REPO_DIR, 'log', '-1', '--format=%h %s'], text=True).strip())

# -i: Colab Secrets (google.colab.userdata) yalnızca notebook çekirdeği içinde okunabilir;
# ayrıca önceki çalıştırmanın süreç değişkenleri temizlik için görünür kalır.
get_ipython().run_line_magic('run', f'-i {REPO_DIR}/launcher.py')
