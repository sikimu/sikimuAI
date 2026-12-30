"""Extract only the main text from Aozora Bunko card 43754."""
from pathlib import Path
import sys, re, unicodedata, html
from urllib.request import urlopen

URL='https://www.aozora.gr.jp/cards/000081/files/43754_17659.html'
raw=Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else urlopen(URL,timeout=30).read()
body=raw.decode('cp932').split('<div class="main_text">',1)[1].split('<div class="bibliographical_information">',1)[0]
body=re.sub(r'<(rt|rp)>.*?</\1>', '', body, flags=re.S)
text=html.unescape(re.sub(r'<[^>]+>', '', body))
text=unicodedata.normalize('NFC','\n'.join(line.strip() for line in text.splitlines() if line.strip()))
assert text.startswith('二人の若い紳士') and '底本：' not in text and text.endswith("なおりませんでした。")
dest=Path(__file__).resolve().parents[1]/'data'/'book.txt'
dest.write_text(text,encoding='utf8')
print(len(text),len(set(text)),text[:45],text[-45:])
